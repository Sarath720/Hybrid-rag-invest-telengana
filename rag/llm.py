"""LLM factory. Returns None when no provider is configured (retrieval-only mode)."""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from .config import Settings
from .exceptions import LLMError


def get_llm(settings: Settings) -> BaseChatModel | None:
    try:
        if settings.llm_provider == "openai":
            from langchain_openai import ChatOpenAI
            from pydantic import SecretStr

            return ChatOpenAI(
                model=settings.llm_model,
                api_key=SecretStr(settings.openai_api_key),
                temperature=0,
                timeout=60,
                max_retries=2,
            )
        if settings.llm_provider == "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=settings.llm_model, base_url=settings.ollama_base_url, temperature=0
            )
    except Exception as exc:
        raise LLMError(f"Could not initialise LLM: {exc}") from exc
    return None
