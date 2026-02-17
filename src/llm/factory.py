"""LLM provider factory."""

from __future__ import annotations

from src.config import AppConfig, get_config
from src.llm.base import LLMProvider
from src.llm.fake_provider import FakeLLMProvider
from src.llm.openai_provider import OpenAILLMProvider


def get_llm_provider(config: AppConfig | None = None) -> LLMProvider:
    """Create an LLM provider based on configuration."""
    if config is None:
        config = get_config()

    if config.llm_provider == "fake":
        return FakeLLMProvider()
    elif config.llm_provider == "openai":
        if not config.openai_api_key:
            raise ValueError("TRAVEL_OPENAI_API_KEY must be set for openai provider")
        return OpenAILLMProvider(
            api_key=config.openai_api_key,
            model=config.openai_model,
        )
    else:
        raise ValueError(f"Unknown LLM provider: {config.llm_provider}")
