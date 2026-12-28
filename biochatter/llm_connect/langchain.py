import json
from collections.abc import Callable
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from biochatter._misc import pydantic_manual_validator
from biochatter.llm_connect.available_models import (
    get_temperature_for_model,
    supports_structured_output,
    supports_temperature,
    supports_tool_calling,
)
from biochatter.llm_connect.conversation import Conversation
from biochatter.llm_connect.exceptions import LLMConnectionError, LLMInitializationError


class LangChainConversation(Conversation):
    """Conversation class for a generic LangChain model."""

    def __init__(
        self,
        model_name: str,
        model_provider: str,
        prompts: dict,
        correct: bool = False,
        split_correction: bool = False,
        tools: list[Callable] = None,
        tool_call_mode: Literal["auto", "text"] = "auto",
        async_mode: bool = False,
        mcp: bool = False,
        force_tool: bool = False,
    ) -> None:
        """Initialise the LangChainConversation class.

        Connect to a generic LangChain model and set up a conversation with the
        user. Also initialise a second conversational agent to provide
        corrections to the model output, if necessary.

        Args:
        ----
            model_name (str): The name of the model to use.
            model_provider (str): The provider of the model to use.
            prompts (dict): A dictionary of prompts to use for the conversation.
            correct (bool): Whether to correct the model output.
            split_correction (bool): Whether to correct the model output by
                splitting the output into sentences and correcting each
                sentence individually.
            tools (list[Callable]): List of tool functions to use with the
                model.
            tool_call_mode (str): The mode to use for tool calls.
                "auto": Automatically call tools.
                "text": Only return text output of the tool call.
            async_mode (bool): Whether to run in async mode. Defaults to False.
            mcp (bool): If you want to use MCP mode, this should be set to True.
            force_tool (bool): If you want to force the model to use tools, this should be set to True.

        """
        super().__init__(
            model_name=model_name,
            prompts=prompts,
            correct=correct,
            split_correction=split_correction,
            tools=tools,
            tool_call_mode=tool_call_mode,
            mcp=mcp,
            force_tool=force_tool,
        )

        self.model_name = model_name
        self.model_provider = model_provider
        self.async_mode = async_mode

    # TODO: the name of this method is overloaded, since the api key is loaded
    # from the environment variables and not as an argument
    def set_api_key(self, api_key: str | None = None, user: str | None = None) -> None:
        """Set the API key for the model provider.

        If the key is valid, initialise the conversational agent. Optionally set
        the user for usage statistics.

        Args:
        ----
            api_key (str): The API key for the model provider.

            user (str, optional): The user for usage statistics. If provided and
                equals "community", will track usage stats.

        Raises:
        ------
            LLMInitializationError: If chat client setup fails.

        """
        self.user = user

        try:
            temperature_kwargs = {}
            if supports_temperature(self.model_name):
                temperature_kwargs["temperature"] = get_temperature_for_model(self.model_name)

            self.chat = init_chat_model(
                model=self.model_name,
                model_provider=self.model_provider,
                **temperature_kwargs,
            )
            self.ca_chat = init_chat_model(
                model=self.model_name,
                model_provider=self.model_provider,
                **temperature_kwargs,
            )

            # if binding happens here, tools will be available for all messages
            if self.tools:
                self.bind_tools(self.tools)

        except Exception as e:
            self._chat = None
            self._ca_chat = None
            raise LLMInitializationError(
                f"Failed to initialize LangChain chat client: {e}",
                provider=self.model_provider or "langchain",
                model=self.model_name,
            ) from e

    def _primary_query(
        self,
        tools: list[Callable] | None = None,
        explain_tool_result: bool = False,
        return_tool_calls_as_ai_message: bool = False,
        structured_model: BaseModel | None = None,
        wrap_structured_output: bool = False,
        track_tool_calls: bool = False,
    ) -> tuple:
        """Run the primary query.

        Args:
        ----
            tools (list[Callable], optional): Additional tools to use for this specific query.
            explain_tool_result (bool, optional): Whether to explain the tool result.
            return_tool_calls_as_ai_message (bool, optional): Whether to return tool calls as an AI message.
            structured_model (BaseModel, optional): The structured output model to use.
            wrap_structured_output (bool, optional): Whether to wrap the structured output in JSON quotes.
            track_tool_calls (bool, optional): Whether to track the tool calls.

        Returns:
        -------
            tuple: A tuple containing the response message and token usage information.

        """
        token_usage = None  # Initialize token_usage
        msg = None  # Initialize msg

        starting_tools = self.tools if self.tools else []
        in_chat_tools = tools if tools else []
        available_tools = starting_tools + in_chat_tools

        if structured_model and len(available_tools) > 0:
            raise ValueError("Structured output and tools cannot be used together at the moment.")

        if supports_structured_output(self.model_name) and structured_model:
            chat = self.chat.with_structured_output(structured_model)
        elif structured_model and not supports_structured_output(self.model_name):
            # add to the end of the prompt an instruction to return a structured output
            chat = self.chat
            self.messages[-1].content = (
                self.messages[-1].content
                + "\n\nPlease return a structured output following this schema: "
                + str(structured_model.model_json_schema())
                + (
                    " Just return the JSON object wrapped in ```json tags and nothing else."
                    if wrap_structured_output
                    else " Just return the JSON object and nothing else."
                )
            )

        if (supports_tool_calling(self.model_name) and not structured_model) or self.force_tool:
            chat = self.chat.bind_tools(available_tools)
        elif not supports_tool_calling(self.model_name) and len(available_tools) > 0:
            self.tools_prompt = self._create_tool_prompt(
                tools=available_tools,
                additional_tools_instructions=self.additional_tools_instructions,
                mcp=self.mcp,
            )
            if not self.messages:
                msg = "No messages available in the conversation"
                raise ValueError(msg)
            self.messages[-1] = self.tools_prompt
            chat = self.chat
        elif len(available_tools) == 0 and not structured_model:
            chat = self.chat

        try:
            response = chat.invoke(self.messages)
        except Exception as e:
            raise LLMConnectionError(str(e), provider="langchain", model=self.model_name) from e

        # Structured output don't have tool calls attribute
        if hasattr(response, "tool_calls"):
            content = self._content_to_str(response.content)
            token_usage_raw = response.usage_metadata if response.usage_metadata else None
            token_usage = self._extract_total_tokens(token_usage_raw)
            # case in which the model called tools
            if len(response.tool_calls) > 0:
                self.append_ai_message(response)
                msg = self._process_tool_calls(
                    tool_calls=response.tool_calls,
                    available_tools=available_tools,
                    response_content=content,
                    explain_tool_result=explain_tool_result,
                    return_tool_calls_as_ai_message=return_tool_calls_as_ai_message,
                    track_tool_calls=track_tool_calls,
                )
            # case where the model does not support tool calling natively, called a tool and we need manual processing
            elif not supports_tool_calling(self.model_name) and self.tools_prompt:
                cleaned_content = (
                    content.replace('"""', "").replace("json", "").replace("`", "").replace("\n", "").strip()
                )
                try:
                    tool_call_data = json.loads(cleaned_content)
                    msg = self._process_manual_tool_call(
                        tool_call=tool_call_data,
                        available_tools=available_tools,
                        explain_tool_result=explain_tool_result,
                    )
                    # token_usage remains None (from line 176) as per successful tool call path logic
                except json.JSONDecodeError:
                    # If JSON parsing fails, the model didn't return a valid tool call.
                    # Treat as a regular message from the LLM.
                    msg = content  # Use original content
                    # Update token_usage, similar to 'no tool calls' or 'manual structured output' paths
            # case where the model does not support structured output but the user has provided a structured model
            elif not supports_structured_output(self.model_name) and structured_model:
                # check that the output conforms to the structured model
                pydantic_manual_validator(content, structured_model)
                msg = content

            # no tool calls
            else:
                msg = content
                self.append_ai_message(response)

        # even if there are no tool calls, the standard langchain output has a tool_calls attribute
        # therefore, this case only happens when the returned ouput from the invoke is a structured output
        else:
            msg = response.model_dump_json()
            if wrap_structured_output:
                msg = "```json\n" + msg + "\n```"
            # we don't return None because is used to signal an error, instead here we just can't count the tokens
            token_usage = -1
            self.append_ai_message(msg)

        return msg, token_usage

    def _correct_response(self, msg: str) -> str:
        """Correct the response from the Gemini API.

        Send the response to a secondary language model. Optionally split the
        response into single sentences and correct each sentence individually.
        Update usage stats.

        Args:
        ----
            msg (str): The response from the Gemini API.

        Returns:
        -------
            str: The corrected response (or OK if no correction necessary).

        """
        ca_messages = self.ca_messages.copy()
        ca_messages.append(
            HumanMessage(
                content=msg,
            ),
        )
        ca_messages.append(
            SystemMessage(
                content="If there is nothing to correct, please respond with just 'OK', and nothing else!",
            ),
        )

        response = self.ca_chat.invoke(ca_messages)

        correction = self._content_to_str(response.content)
        # token_usage_raw = response.usage_metadata
        # token_usage = self._extract_total_tokens(token_usage_raw)

        return correction
