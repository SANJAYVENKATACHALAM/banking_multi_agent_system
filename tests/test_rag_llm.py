from collections.abc import Iterator

import groq
import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage

from app.core import config
from app.rag import llm
from app.rag.llm import (
    LLMConfigurationError,
    LLMProviderError,
    get_policy_llm,
    invoke_policy_llm,
)


@pytest.fixture(autouse=True)
def clear_policy_llm_cache() -> Iterator[None]:
    get_policy_llm.cache_clear()
    yield
    get_policy_llm.cache_clear()


def _configure_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.settings, "llm_provider", "groq")
    monkeypatch.setattr(
        config.settings,
        "llm_api_key",
        config.SecretStr("test-key-not-a-real-credential"),
    )
    monkeypatch.setattr(config.settings, "llm_model", "test-model")


def test_initializes_and_reuses_groq_chat_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_llm(monkeypatch)
    constructed: list[dict[str, object]] = []

    class FakeChatGroq:
        def __init__(self, **kwargs: object) -> None:
            constructed.append(kwargs)

        def invoke(self, prompt: str | list[BaseMessage]) -> AIMessage:
            assert prompt == "policy question"
            return AIMessage(content="Policy answer")

    monkeypatch.setattr(llm, "ChatGroq", FakeChatGroq)

    response = invoke_policy_llm("policy question")

    assert response.content == "Policy answer"
    assert len(constructed) == 1
    assert constructed[0]["model"] == "test-model"
    assert constructed[0]["api_key"] == config.SecretStr(
        "test-key-not-a-real-credential"
    )
    assert get_policy_llm() is get_policy_llm()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("llm_provider", "other", "provider is unsupported"),
        ("llm_api_key", None, "API key is not configured"),
        ("llm_model", "", "model is not configured"),
    ],
)
def test_missing_or_unsupported_configuration_raises_safe_error(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
    message: str,
) -> None:
    _configure_llm(monkeypatch)
    monkeypatch.setattr(config.settings, field, value)

    with pytest.raises(LLMConfigurationError, match=message):
        get_policy_llm()


def test_groq_initialization_failure_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_llm(monkeypatch)

    def fail_initialization(**kwargs: object) -> None:
        assert kwargs["model"] == "test-model"
        raise RuntimeError("sensitive provider detail")

    monkeypatch.setattr(llm, "ChatGroq", fail_initialization)

    with pytest.raises(LLMProviderError) as error:
        get_policy_llm()

    assert str(error.value) == "Unable to initialize the policy LLM provider."
    assert "sensitive provider detail" not in str(error.value)


def test_authentication_error_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = httpx.Request("POST", "https://api.groq.com")
    response = httpx.Response(401, request=request)
    provider_error = groq.AuthenticationError(
        "credential details",
        response=response,
        body=None,
    )

    class FailingChatGroq:
        def invoke(self, prompt: str | list[BaseMessage]) -> BaseMessage:
            assert prompt == "policy question"
            raise provider_error

    monkeypatch.setattr(llm, "get_policy_llm", lambda: FailingChatGroq())

    with pytest.raises(LLMProviderError, match="rejected its credentials") as error:
        invoke_policy_llm("policy question")

    assert "credential details" not in str(error.value)


def test_rate_limit_error_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = httpx.Request("POST", "https://api.groq.com")
    response = httpx.Response(429, request=request)
    provider_error = groq.RateLimitError(
        "provider quota details",
        response=response,
        body=None,
    )

    class FailingChatGroq:
        def invoke(self, prompt: str | list[BaseMessage]) -> BaseMessage:
            assert prompt == "policy question"
            raise provider_error

    monkeypatch.setattr(llm, "get_policy_llm", lambda: FailingChatGroq())

    with pytest.raises(LLMProviderError, match="rate limited") as error:
        invoke_policy_llm("policy question")

    assert "provider quota details" not in str(error.value)
