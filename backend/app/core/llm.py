"""
Shared Google GenAI client and model-cascade helpers for NexusRAG.
Centralizes client lifecycle and resilient multi-model fallback.
"""

from typing import Any, Generator, List, Optional

from backend.app.core.config import settings
from backend.app.core.logging import logger

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

_cached_client: Optional[Any] = None
_cached_key: Optional[str] = None

_RETRIABLE_TOKENS = (
    "429",
    "resource_exhausted",
    "404",
    "not_found",
    "500",
    "502",
    "503",
    "504",
    "unavailable",
    "deadline_exceeded",
    "timeout",
    "overloaded",
)


def get_genai_client() -> Optional[Any]:
    """Returns a cached GenAI client, refreshing automatically if the API key changes."""
    global _cached_client, _cached_key
    api_key = settings.active_gemini_key
    if genai is None or not api_key:
        return None
    if _cached_client is None or _cached_key != api_key:
        _cached_client = genai.Client(api_key=api_key)
        _cached_key = api_key
    return _cached_client


def _is_retriable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in _RETRIABLE_TOKENS)


def _model_sequence(models: Optional[List[str]] = None) -> List[str]:
    seq = list(models or settings.CASCADE_MODELS)
    if settings.PRIMARY_LLM and settings.PRIMARY_LLM not in seq:
        seq.insert(0, settings.PRIMARY_LLM)
    return seq


def generate_content_with_cascade(
    contents: Any,
    config: Optional[Any] = None,
    models: Optional[List[str]] = None,
    context_label: str = "LLM",
) -> Optional[str]:
    """Calls Gemini generate_content across CASCADE_MODELS on retriable/model errors."""
    client = get_genai_client()
    if not client:
        return None

    for model_name in _model_sequence(models):
        try:
            kwargs = {"model": model_name, "contents": contents}
            if config is not None:
                kwargs["config"] = config
            res = client.models.generate_content(**kwargs)
            if res and res.text:
                return res.text.strip()
        except Exception as e:
            logger.warning(f"{context_label} call failed on {model_name}: {e}")
            if _is_retriable_error(e):
                continue
            break

    return None


def stream_content_with_cascade(
    contents: Any,
    config: Optional[Any] = None,
    models: Optional[List[str]] = None,
    context_label: str = "LLM stream",
) -> Generator[str, None, None]:
    """Streams Gemini generate_content_stream across CASCADE_MODELS before any token is emitted."""
    client = get_genai_client()
    if not client:
        return

    for model_name in _model_sequence(models):
        emitted = False
        try:
            kwargs = {"model": model_name, "contents": contents}
            if config is not None:
                kwargs["config"] = config
            stream = client.models.generate_content_stream(**kwargs)
            for chunk in stream:
                if chunk and chunk.text:
                    emitted = True
                    yield chunk.text
            return
        except Exception as e:
            logger.warning(f"{context_label} failed on {model_name}: {e}")
            if emitted or not _is_retriable_error(e):
                return
            continue


def strip_json_fences(raw_text: str) -> str:
    """Strips Markdown code fences around JSON payloads returned by LLMs."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[len("```json"):]
    elif cleaned.startswith("```"):
        cleaned = cleaned[len("```"):]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()
