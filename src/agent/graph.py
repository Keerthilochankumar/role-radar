"""LangGraph StateGraph assembly for Talent Market Scout."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from src.agent.llm import create_default_llms
from src.agent.nodes import (
    make_nodes,
    route_after_fetch,
    route_after_intake,
    route_after_merge,
    route_after_web_fallback,
)
from src.agent.state import Context, ScoutState

__all__ = ["create_default_llms", "create_graph"]


def create_graph(
    checkpointer: Any = None,
    store: Any = None,
    llm_primary: Any = None,
    llm_fallback: Any = None,
    llm_narrative: Any = None,
    llm_web_fallback: Any = None,
) -> Any:
    """Compile and return the Talent Market Scout StateGraph."""
    if llm_primary is None:
        llm_primary, default_fallback, default_narrative, default_web = create_default_llms()
        if llm_fallback is None:
            llm_fallback = default_fallback
        if llm_narrative is None:
            llm_narrative = default_narrative
        if llm_web_fallback is None:
            llm_web_fallback = default_web

    nodes = make_nodes(
        llm_primary=llm_primary,
        llm_fallback=llm_fallback,
        llm_narrative=llm_narrative,
        llm_web_fallback=llm_web_fallback,
    )
    retry_policy = RetryPolicy(max_attempts=3, backoff_factor=2.0, jitter=True)

    builder: StateGraph[ScoutState, Context] = StateGraph(ScoutState, context_schema=Context)

    # LLM / API nodes use RetryPolicy; pure interrupt() nodes MUST NOT.
    builder.add_node("intake_request", nodes["intake_request"], retry_policy=retry_policy)
    builder.add_node("clarify_with_user", nodes["clarify_with_user"])
    builder.add_node("plan_search", nodes["plan_search"], retry_policy=retry_policy)
    builder.add_node("approve_plan", nodes["approve_plan"])
    # fetch_postings already retries each HTTP request via tenacity in src/tools/serpapi.py
    builder.add_node("fetch_postings", nodes["fetch_postings"])
    builder.add_node("broaden_search", nodes["broaden_search"])
    builder.add_node("web_search_fallback", nodes["web_search_fallback"])
    builder.add_node("analyze_batch", nodes["analyze_batch"], retry_policy=retry_policy)
    builder.add_node("merge_analysis", nodes["merge_analysis"])
    builder.add_node("write_brief", nodes["write_brief"], retry_policy=retry_policy)

    builder.add_edge(START, "intake_request")
    builder.add_conditional_edges(
        "intake_request",
        route_after_intake,
        {"plan_search": "plan_search", "clarify_with_user": "clarify_with_user"},
    )
    builder.add_edge("clarify_with_user", "plan_search")
    builder.add_edge("plan_search", "approve_plan")
    builder.add_edge("approve_plan", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        ["broaden_search", "web_search_fallback", "analyze_batch"],
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_conditional_edges(
        "web_search_fallback",
        route_after_web_fallback,
        {"merge_analysis": "merge_analysis", "write_brief": "write_brief"},
    )
    builder.add_edge("analyze_batch", "merge_analysis")
    builder.add_conditional_edges(
        "merge_analysis",
        route_after_merge,
        {
            "broaden_search": "broaden_search",
            "web_search_fallback": "web_search_fallback",
            "write_brief": "write_brief",
        },
    )
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=checkpointer, store=store)
