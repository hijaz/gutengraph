from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from gutengraph.config import get_settings


def get_llm(temperature: float = 0) -> BaseChatModel:
    """
    Return a chat model based on what's configured.

    Priority:
      1. OpenAI  — if OPENAI_API_KEY looks like a real key (not the placeholder)
      2. Ollama  — using EXTRACTION_LLM_MODEL (already running for Pass 2)
    """
    settings = get_settings()
    key = settings.openai_api_key

    if key and not key.startswith("sk-...") and key != "sk-":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.query_llm_model,
            temperature=temperature,
            api_key=key,
        )

    # Fall back to local Ollama
    from langchain_ollama import ChatOllama
    return ChatOllama(
        model=settings.extraction_llm_model,
        base_url=settings.extraction_ollama_url,
        temperature=temperature,
    )
