"""Test temperature selection for both LangChain chat clients."""

from unittest.mock import call, patch

import pytest

from biochatter.llm_connect import LangChainConversation


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("anthropic", "claude-sonnet-5", {}),
        ("anthropic", "claude-opus-4-7", {}),
        ("anthropic", "claude-opus-4-8", {}),
        ("anthropic", "claude-opus-5-5", {}),
        ("anthropic", "claude-fable-5", {}),
        ("anthropic", "claude-haiku-5-5", {}),
        ("anthropic", "claude-mythos-preview", {}),
        ("anthropic", "claude-sonnet-4-6", {"temperature": 0.0}),
        ("openai", "gpt-4o", {"temperature": 0.0}),
        ("openai", "gpt-5-mini", {"temperature": 1.0}),
    ],
)
def test_chat_temperature(provider: str, model: str, expected: dict[str, float]) -> None:
    """Pass only supported temperature settings to both clients."""
    conversation = LangChainConversation(model_provider=provider, model_name=model, prompts={})

    with patch("biochatter.llm_connect.langchain.init_chat_model") as init_chat:
        conversation.set_api_key()

    expected_call = call(model=model, model_provider=provider, **expected)
    assert init_chat.call_args_list == [expected_call, expected_call]
