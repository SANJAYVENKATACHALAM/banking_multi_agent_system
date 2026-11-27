from functools import lru_cache

import groq
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq

from app.core.config import settings


class LLMConfigurationError(RuntimeError):
    """Raised when the configured policy LLM cannot be initialized."""


class LLMProviderError(RuntimeError):
    """Raised when the policy LLM provider rejects or fails a request."""


@lru_cache(maxsize=1)
def get_policy_llm() -> ChatGroq:
    if settings.llm_provider.strip().casefold() != "groq":
        raise LLMConfigurationError("The configured policy LLM provider is unsupported.")
    if settings.llm_api_key is None or not settings.llm_api_key.get_secret_value().strip():
        raise LLMConfigurationError("The policy LLM API key is not configured.")
    if not settings.llm_model.strip():
        raise LLMConfigurationError("The policy LLM model is not configured.")

    try:
        return ChatGroq(
            api_key=settings.llm_api_key,
            model=settings.llm_model.strip(),
        )
    except Exception as exc:
        raise LLMProviderError("Unable to initialize the policy LLM provider.") from exc


def invoke_policy_llm(prompt: str | list[BaseMessage]) -> BaseMessage:
    try:
        return get_policy_llm().invoke(prompt)
    except (LLMConfigurationError, LLMProviderError):
        raise
    except groq.AuthenticationError as exc:
        raise LLMProviderError("The policy LLM provider rejected its credentials.") from exc
    except groq.RateLimitError as exc:
        raise LLMProviderError("The policy LLM provider is rate limited.") from exc
    except groq.APIError as exc:
        raise LLMProviderError("The policy LLM provider request failed.") from exc
