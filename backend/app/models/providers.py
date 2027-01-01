"""One factory for the chat model, so the provider is a setting, not a code change.

- ollama (default): local qwen3:8b. Reasoning is off: the tool-selection probe showed thinking
  gained 1/10 questions at ~4.5x latency (eval/results/probe_tool_selection_*).
- gemini: hosted model for the public demo. Imported lazily, so the local setup does not need
  the package or a key. The key is read from the backend's settings and never sent to the
  frontend.
"""

from __future__ import annotations

from typing import Any

from app.config import Settings

LLM_TIMEOUT_S = 120


def make_chat_model(settings: Settings) -> Any:
    provider = settings.llm_provider.lower()
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            num_ctx=settings.llm_num_ctx,
            temperature=settings.llm_temperature,
            reasoning=False,
            client_kwargs={"timeout": LLM_TIMEOUT_S},
        )
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise RuntimeError("LLM_PROVIDER=gemini needs GEMINI_API_KEY in the backend .env")
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:  # optional dependency, installed for the demo deployment
            raise RuntimeError("Install langchain-google-genai to use LLM_PROVIDER=gemini") from exc
        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=settings.gemini_api_key,
            temperature=settings.llm_temperature,
            timeout=LLM_TIMEOUT_S,
        )
    raise RuntimeError(f"Unknown LLM_PROVIDER {settings.llm_provider!r} (use ollama or gemini)")
