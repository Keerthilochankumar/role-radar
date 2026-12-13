"""LangGraph state schema and runtime context for Talent Market Scout."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from src.schemas import (
    BatchExtraction,
    JobPosting,
    MarketBrief,
    MarketMetrics,
    SearchFilters,
    SearchPlan,
)


def merge_token_usage(
    left: dict[str, int] | None,
    right: dict[str, int] | None,
) -> dict[str, int]:
    """Sum token usage counters across sequential nodes and parallel Send branches."""
    merged: dict[str, int] = {}
    if left:
        for k, v in left.items():
            merged[k] = merged.get(k, 0) + int(v)
    if right:
        for k, v in right.items():
            merged[k] = merged.get(k, 0) + int(v)
    return merged


def merge_latencies(
    left: dict[str, float] | None,
    right: dict[str, float] | None,
) -> dict[str, float]:
    """Sum per-node latency durations (ms) across nodes and parallel Send branches."""
    merged: dict[str, float] = {}
    if left:
        for k, v in left.items():
            merged[k] = round(merged.get(k, 0.0) + float(v), 2)
    if right:
        for k, v in right.items():
            merged[k] = round(merged.get(k, 0.0) + float(v), 2)
    return merged


@dataclass
class Context:
    """Immutable per-run configuration injected via LangGraph runtime context."""

    user_id: str = "default"
    require_plan_approval: bool = False
    max_postings_cap: int = 250


class ScoutState(TypedDict, total=False):
    """Shared graph state flowing from intake through brief generation."""

    # Raw user request string as originally submitted.
    raw_request: str
    # Validated user-selected targeting filters (experience, employment, company type, salary, etc.).
    filters: SearchFilters
    # Extracted or clarified target job title / role.
    role: str | None
    # Extracted or clarified target city, region, or country.
    location: str | None
    # Lowercase ISO two-letter country code (e.g. "us", "gb", "in").
    country_code: str
    # Optional seniority qualifier (e.g. "senior", "mid", "junior").
    seniority: str | None
    # Optional work mode preference (e.g. "remote", "hybrid", "onsite").
    work_mode: str | None
    # Target reporting currency code (e.g. "USD", "INR", "GBP").
    currency: str
    # Whether the intake request is sufficiently clear to skip clarification.
    is_clear: bool
    # 1–3 concise clarifying questions generated when is_clear is False.
    clarifying_questions: list[str]
    # Answers supplied by the user during clarification HITL pause.
    clarifying_answers: dict[str, str]
    # Planned Google Jobs search strategy produced by plan_search.
    search_plan: SearchPlan | None
    # Number of broaden-and-retry rounds already executed.
    retry_count: int
    # Maximum total matching count reported by Google Jobs across queries.
    indexed_market_count: int
    # Deduplicated pool of fetched JobPosting records.
    raw_postings: list[JobPosting]
    # Directional web-search fallback text populated ONLY when 0 postings are fetched.
    web_fallback_context: str
    # Source URLs returned by Gemini Google Search grounding fallback.
    web_fallback_sources: list[str]
    # Guard preventing web_search_fallback from ever running more than once per run.
    web_fallback_ran: bool
    # Parallel batch extraction outputs aggregated across Send branches.
    batch_analyses: Annotated[list[BatchExtraction], operator.add]
    # Deterministic market metrics computed from postings + batch_analyses.
    merged_metrics: MarketMetrics | None
    # Grounding-verified MarketBrief ready for display or export.
    brief: MarketBrief | None
    # Client-ready Markdown rendering of the verified brief.
    brief_markdown: str | None
    # Append-only audit notes, broadening logs, and tool warnings.
    run_notes: Annotated[list[str], operator.add]
    # Cumulative token usage counters merged across all LLM calls.
    token_usage: Annotated[dict[str, int], merge_token_usage]
    # Per-node execution durations in milliseconds merged across all nodes.
    node_latencies_ms: Annotated[dict[str, float], merge_latencies]
