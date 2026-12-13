"""Tiered Gemini LLM factory, structured output invocation, and token/cost telemetry."""

from __future__ import annotations

import asyncio
from typing import Any, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from src.agent.state import merge_token_usage
from src.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)

# Models whose SDK drops custom sampling params and emits a UserWarning if passed.
_FIXED_SAMPLING_SUBSTRINGS: tuple[str, ...] = (
    "2.5-flash",
    "3.5-flash",
    "3.6-flash",
    "3.7-flash",
    "3.8-flash",
    "gemini-4-",
)


def _supports_custom_temperature(model_name: str) -> bool:
    low = model_name.strip().lower()
    return not any(tok in low for tok in _FIXED_SAMPLING_SUBSTRINGS)


def _extract_token_usage(raw_message: Any) -> dict[str, int]:
    """Safely pull token counts (including cache_read_tokens) from usage_metadata."""
    meta = getattr(raw_message, "usage_metadata", None)
    if not isinstance(meta, dict):
        return {}
    in_tok = int(meta.get("input_tokens") or 0)
    out_tok = int(meta.get("output_tokens") or 0)
    total = int(meta.get("total_tokens") or (in_tok + out_tok))
    details = meta.get("input_token_details")
    cache_read = int(details.get("cache_read") or 0) if isinstance(details, dict) else 0

    if in_tok == 0 and out_tok == 0 and total == 0 and cache_read == 0:
        return {}

    usage: dict[str, int] = {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": total,
    }
    if cache_read > 0:
        usage["cache_read_tokens"] = cache_read
    return usage


def estimate_cost_usd(usage: dict[str, int], model: str = "") -> float:
    """Estimate LLM call cost in USD using Gemini Flash-Lite / Flash / Pro pricing."""
    in_tok = max(0, int(usage.get("input_tokens") or 0))
    cached_tok = max(0, min(int(usage.get("cache_read_tokens") or 0), in_tok))
    uncached_in = in_tok - cached_tok
    out_tok = max(0, int(usage.get("output_tokens") or 0))

    low = model.lower()
    if "pro" in low:
        in_rate, cache_rate, out_rate = 1.25, 0.3125, 10.00
    elif "lite" in low:
        in_rate, cache_rate, out_rate = 0.075, 0.01875, 0.30
    else:
        in_rate, cache_rate, out_rate = 0.15, 0.0375, 0.60

    cost = (
        (uncached_in / 1_000_000.0) * in_rate
        + (cached_tok / 1_000_000.0) * cache_rate
        + (out_tok / 1_000_000.0) * out_rate
    )
    return round(cost, 6)


def _build_chat_model(
    model_name: str,
    temperature: float,
    base_kwargs: dict[str, Any],
) -> ChatGoogleGenerativeAI:
    kwargs = dict(base_kwargs)
    if _supports_custom_temperature(model_name):
        kwargs["temperature"] = temperature
    return ChatGoogleGenerativeAI(model=model_name, max_retries=1, **kwargs)


def create_default_llms(
    settings: Settings | None = None,
) -> tuple[
    ChatGoogleGenerativeAI,
    ChatGoogleGenerativeAI,
    ChatGoogleGenerativeAI,
    ChatGoogleGenerativeAI,
]:
    """Create 3-tier Gemini chat models (with safe temperature & fast 503 failover).

    Returns (extraction_primary, fallback, narrative, web_fallback).
    """
    cfg = settings or get_settings()
    base_kwargs: dict[str, Any] = {}
    if cfg.google_api_key:
        base_kwargs["google_api_key"] = cfg.google_api_key

    primary = _build_chat_model(cfg.primary_model, cfg.analytical_temperature, base_kwargs)
    fallback = _build_chat_model(cfg.fallback_model, cfg.analytical_temperature, base_kwargs)
    narrative = _build_chat_model(cfg.narrative_model, cfg.narrative_temperature, base_kwargs)
    # Keep web summarization on reliable fallback model to avoid transient 3.6-flash spikes.
    web_fallback = _build_chat_model(cfg.fallback_model, cfg.fallback_temperature, base_kwargs)
    return primary, fallback, narrative, web_fallback


async def invoke_structured(
    llm_primary: Any,
    llm_fallback: Any | None,
    schema: type[T],
    messages: list[BaseMessage],
    *,
    max_retries: int = 2,
) -> tuple[T, dict[str, int]]:
    """Invoke structured output with transient/parsing retries before fallback LLM escalation."""
    usage: dict[str, int] = {}
    last_error: Exception | None = None
    candidates = [llm_primary] + ([llm_fallback] if llm_fallback is not None else [])

    for model in candidates:
        if model is None:
            continue
        runnable = model.with_structured_output(schema, include_raw=True)
        attempt_messages = list(messages)

        for attempt in range(max_retries + 1):
            try:
                result = await runnable.ainvoke(attempt_messages)
            except Exception as exc:  # noqa: BLE001 — retry transient errors before fallback
                last_error = exc
                if attempt < max_retries:
                    await asyncio.sleep(0.25 * (2**attempt))
                    continue
                break

            if isinstance(result, dict):
                raw = result.get("raw")
                parsed = result.get("parsed")
                parsing_error = result.get("parsing_error")
                usage = merge_token_usage(usage, _extract_token_usage(raw))
                if parsing_error is None and isinstance(parsed, schema):
                    return parsed, usage
                last_error = (
                    parsing_error
                    if isinstance(parsing_error, Exception)
                    else ValueError(f"Failed to parse {schema.__name__}: {parsing_error}")
                )
                attempt_messages = [
                    *attempt_messages,
                    HumanMessage(
                        content=(
                            f"Your previous output could not be parsed as valid {schema.__name__} "
                            f"({last_error}). Return strictly matching structured output."
                        )
                    ),
                ]
            elif isinstance(result, schema):
                return result, usage
            else:
                last_error = ValueError(f"Unexpected structured output type: {type(result)!r}")
                break

    raise RuntimeError(f"Structured output failed for {schema.__name__}: {last_error}")
