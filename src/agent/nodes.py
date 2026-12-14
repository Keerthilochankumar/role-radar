"""LangGraph node implementations and routing logic for Talent Market Scout."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt
from pydantic import ValidationError

from src.agent.llm import (
    _extract_token_usage,
    estimate_cost_usd,
    invoke_structured,
)
from src.agent.metrics import (
    audit_prose_numbers,
    canonicalize_skill,
    compute_market_metrics,
    ensure_core_insights,
    verify_brief_grounding,
)
from src.agent.node_helpers import (
    _posting_snippet,
    cache_get_serpapi,
    cache_put_serpapi,
    default_search_plan,
    elapsed_ms,
    extract_questions_and_answers,
    get_filters,
    is_vague_answer,
    normalize_country_code,
    rerank_and_slim_postings,
    serpapi_cache_key,
    store_get,
    store_put,
)
from src.agent.prompts import (
    BATCH_EXTRACT_SYSTEM_PROMPT,
    BRIEF_SYSTEM_PROMPT,
    COMP_BENCHMARK_SYSTEM_PROMPT,
    FETCH_SYSTEM_PROMPT,
    INTAKE_SYSTEM_PROMPT,
    PLAN_SYSTEM_PROMPT,
    SKILL_CANONICALIZE_SYSTEM_PROMPT,
    WEB_FALLBACK_SYSTEM_PROMPT,
)
from src.agent.render import render_brief_markdown
from src.agent.state import Context, ScoutState, merge_latencies, merge_token_usage
from src.config import get_settings
from src.schemas import (
    BatchExtraction,
    BriefNarrative,
    BriefRunNotes,
    IntakeAssessment,
    JobPosting,
    MarketBrief,
    MarketMetrics,
    SearchPlan,
    SkillSynonymMap,
)
from src.tools.jobs import search_jobs
from src.tools.serpapi import (
    COUNTRY_TO_CURRENCY,
    dedupe_postings,
    fetch_serpapi_web_search,
)

_SENIORITY_WORDS: re.Pattern[str] = re.compile(
    r"\b(senior|sr\.?|junior|jr\.?|lead|staff|principal|mid[- ]?level|entry[- ]?level|associate)\b",
    re.IGNORECASE,
)

__all__ = [
    "_posting_snippet",
    "estimate_cost_usd",
    "invoke_structured",
    "make_nodes",
    "route_after_fetch",
    "route_after_intake",
    "route_after_merge",
    "route_after_web_fallback",
]


def _extract_msg_text(msg: Any) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", part)) if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content or "").strip()


def make_nodes(
    llm_primary: Any,
    llm_fallback: Any | None = None,
    llm_narrative: Any | None = None,
    llm_web_fallback: Any | None = None,
) -> dict[str, Any]:
    """Build all graph node callables bound to 3-tier Gemini models."""
    narrative_model = llm_narrative if llm_narrative is not None else llm_primary
    web_model = llm_web_fallback if llm_web_fallback is not None else llm_primary

    async def intake_request(state: ScoutState, runtime: Runtime[Context]) -> dict[str, Any]:
        t0 = time.perf_counter()
        ctx = runtime.context if runtime and runtime.context is not None else Context()
        store = runtime.store if runtime else None
        namespace = (ctx.user_id, "preferences")

        pref_val = await store_get(store, namespace, "currency")
        stored_currency = (
            str(pref_val.get("currency") or "").strip().upper()
            if isinstance(pref_val, dict)
            else str(pref_val or "").strip().upper()
        )
        filters = get_filters(state)
        active_filters = filters.active_summary()
        raw_request = (state.get("raw_request") or "").strip()
        messages: list[BaseMessage] = [
            SystemMessage(content=INTAKE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Hiring request: {raw_request}\n"
                    f"Pre-selected filters: {json.dumps(active_filters)}\n"
                    f"Saved user currency preference: {stored_currency or 'none'}"
                )
            ),
        ]
        assessment, usage = await invoke_structured(
            narrative_model, llm_fallback, IntakeAssessment, messages
        )

        notes: list[str] = []
        explicit_cur = (
            (filters.currency or "").strip().upper()
            or (assessment.explicit_currency_preference or "").strip().upper()
        )
        if explicit_cur:
            await store_put(store, namespace, "currency", {"currency": explicit_cur})
            notes.append(f"Saved preferred reporting currency: {explicit_cur}.")

        country_code = normalize_country_code(assessment.country_code or state.get("country_code"))
        currency = (
            explicit_cur
            or stored_currency
            or (assessment.currency or "").strip().upper()
            or COUNTRY_TO_CURRENCY.get(country_code, "USD")
        )
        questions = [q.strip() for q in assessment.clarifying_questions if q.strip()][:3]
        is_clear = bool(assessment.is_clear) and bool(assessment.role.strip()) and bool(
            assessment.location.strip()
        )
        if not is_clear and not questions:
            questions = ["Which specific job title and city should I search?"]

        return {
            "role": assessment.role.strip() or state.get("role") or raw_request,
            "location": assessment.location.strip() or state.get("location") or "",
            "country_code": country_code,
            "seniority": assessment.seniority or state.get("seniority"),
            "work_mode": (
                filters.work_mode
                if filters.work_mode != "any"
                else (assessment.work_mode or state.get("work_mode"))
            ),
            "currency": currency,
            "is_clear": is_clear,
            "clarifying_questions": [] if is_clear else questions,
            "run_notes": notes,
            "token_usage": usage,
            "node_latencies_ms": {"intake_request": elapsed_ms(t0)},
        }

    def clarify_with_user(state: ScoutState) -> dict[str, Any]:
        # Pure HITL pause node: zero side effects before interrupt().
        questions = list(state.get("clarifying_questions") or [])
        if not questions:
            questions = ["Which specific role and city should I target?"]
        answers = interrupt({"type": "clarify", "questions": questions})

        normalized: dict[str, str] = {}
        if isinstance(answers, dict):
            normalized = {str(k): str(v).strip() for k, v in answers.items() if v is not None}
        elif isinstance(answers, str):
            normalized = {"response": answers.strip()}

        all_values = list(normalized.values())
        if not all_values or all(is_vague_answer(v) for v in all_values):
            # ponytail: vague-answer guard prevents infinite HITL loops by accepting defaults
            return {
                "is_clear": True,
                "clarifying_answers": normalized,
                "run_notes": ["Clarification answer was empty or vague; proceeding with broad search defaults."],
            }

        updates: dict[str, Any] = {
            "is_clear": True,
            "clarifying_answers": normalized,
            "run_notes": ["Incorporated user clarification answers."],
        }
        for field in ("role", "location", "seniority", "work_mode"):
            val = normalized.get(field)
            if val and not is_vague_answer(val):
                updates[field] = val
        if "response" in normalized and not is_vague_answer(normalized["response"]):
            existing_req = (state.get("raw_request") or "").strip()
            updates["raw_request"] = f"{existing_req} ({normalized['response']})"
        return updates

    async def plan_search(state: ScoutState) -> dict[str, Any]:
        t0 = time.perf_counter()
        filters = get_filters(state)
        role = (state.get("role") or state.get("raw_request") or "").strip()
        location = (state.get("location") or "").strip()
        country_code = normalize_country_code(state.get("country_code"))
        seniority = state.get("seniority") or "unspecified"
        work_mode = (
            filters.work_mode if filters.work_mode != "any" else (state.get("work_mode") or "unspecified")
        )
        clarified = state.get("clarifying_answers") or {}

        messages: list[BaseMessage] = [
            SystemMessage(content=PLAN_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Role: {role}\n"
                    f"Location: {location}\n"
                    f"Country code: {country_code}\n"
                    f"Seniority: {seniority}\n"
                    f"Work mode: {work_mode}\n"
                    f"Active filters: {json.dumps(filters.active_summary())}\n"
                    f"Clarifying answers: {json.dumps(clarified)}"
                )
            ),
        ]
        plan, usage = await invoke_structured(llm_primary, llm_fallback, SearchPlan, messages)
        if not plan.title_variants and role:
            plan = plan.model_copy(update={"title_variants": [role]})
        if not plan.location and location:
            plan = plan.model_copy(update={"location": location})
        plan = plan.model_copy(
            update={
                "country_code": normalize_country_code(plan.country_code or country_code),
                "max_days_old": filters.max_days_old,
            }
        )
        result: dict[str, Any] = {
            "search_plan": plan,
            "token_usage": usage,
            "node_latencies_ms": {"plan_search": elapsed_ms(t0)},
        }
        if (plan.resolved_role or "").strip():
            result["role"] = plan.resolved_role.strip()
        if (plan.resolved_location or "").strip():
            result["location"] = plan.resolved_location.strip()
        return result

    def approve_plan(state: ScoutState, runtime: Runtime[Context]) -> dict[str, Any]:
        ctx = runtime.context if runtime and runtime.context is not None else Context()
        if not ctx.require_plan_approval:
            return {}
        plan = state.get("search_plan") or default_search_plan(state)
        response = interrupt({"type": "approve_plan", "search_plan": plan.model_dump()})
        if isinstance(response, dict):
            allowed = {k: v for k, v in response.items() if k in SearchPlan.model_fields and v is not None}
            if allowed:
                return {
                    "search_plan": plan.model_copy(update=allowed),
                    "run_notes": ["Search plan updated during user approval."],
                }
        return {"run_notes": ["Search plan approved by user."]}

    async def fetch_postings(state: ScoutState, runtime: Runtime[Context]) -> dict[str, Any]:
        t0 = time.perf_counter()
        ctx = runtime.context if runtime and runtime.context is not None else Context()
        filters = get_filters(state)
        cap = max(1, ctx.max_postings_cap)
        plan = state.get("search_plan") or default_search_plan(state)
        existing = list(state.get("raw_postings") or [])
        max_indexed = int(state.get("indexed_market_count") or 0)
        usage: dict[str, int] = {}
        notes: list[str] = []

        tool_calls: list[dict[str, Any]] = []
        if llm_primary is not None:
            try:
                bound = llm_primary.bind_tools([search_jobs])
                messages: list[BaseMessage] = [
                    SystemMessage(content=FETCH_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"SearchPlan JSON:\n{plan.model_dump_json()}\n"
                            f"Active filters: {json.dumps(filters.active_summary())}\n"
                            f"Current postings collected: {len(existing)}\n"
                            f"Max postings cap: {cap}"
                        )
                    ),
                ]
                ai_msg = await bound.ainvoke(messages)
                usage = merge_token_usage(usage, _extract_token_usage(ai_msg))
                for tc in getattr(ai_msg, "tool_calls", None) or []:
                    if isinstance(tc, dict) and isinstance(tc.get("args"), dict):
                        tool_calls.append(tc["args"])
            except Exception as exc:  # noqa: BLE001 — fall back to deterministic default call
                notes.append(f"Fetch planner fallback triggered: {exc}")

        if not tool_calls:
            primary_title = plan.title_variants[0] if plan.title_variants else (state.get("role") or "")
            tool_calls = [
                {
                    "what": primary_title,
                    "where": plan.location,
                    "country": plan.country_code,
                    "employment_type": filters.employment_type,
                    "work_mode": filters.work_mode,
                    "experience_level": filters.experience_level,
                    "max_days_old": plan.max_days_old,
                    "distance_km": plan.distance_km,
                    "results_per_page": min(50, max(20, cap - len(existing))),
                }
            ]

        store = runtime.store if runtime else None
        is_retry = int(state.get("retry_count") or 0) > 0

        async def _invoke_one(raw_args: dict[str, Any]) -> dict[str, Any] | Exception:
            call_args = dict(raw_args)
            call_args["country"] = normalize_country_code(str(call_args.get("country") or plan.country_code))
            floor_rpp = 30 if cap >= 30 else (20 if cap >= 20 else 1)
            call_args["results_per_page"] = min(50, max(floor_rpp, int(call_args.get("results_per_page") or 30)))

            # On retry after 0 postings, drop work_mode/experience keywords so EU/niche queries recover.
            if is_retry and len(existing) == 0:
                call_args["work_mode"] = "any"
                call_args["experience_level"] = "any"
            else:
                if filters.employment_type != "any":
                    call_args.setdefault("employment_type", filters.employment_type)
                if filters.work_mode != "any":
                    call_args.setdefault("work_mode", filters.work_mode)
                if filters.experience_level != "any":
                    call_args.setdefault("experience_level", filters.experience_level)

            if plan.distance_km is not None:
                call_args.setdefault("distance_km", plan.distance_km)

            cache_key = serpapi_cache_key(call_args)
            if not is_retry:
                cached = await cache_get_serpapi(store, cache_key)
                if cached is not None:
                    return cached

            try:
                res = await search_jobs.ainvoke(call_args)
                if not isinstance(res, dict):
                    return {}
                await cache_put_serpapi(store, cache_key, res)
                return res
            except Exception as exc:  # noqa: BLE001 — record warning and continue other calls
                return exc

        responses = await asyncio.gather(*[_invoke_one(args) for args in tool_calls])
        collected: list[JobPosting] = []
        cache_hits = 0
        for res in responses:
            if isinstance(res, Exception):
                notes.append(f"Jobs tool call failed: {res}")
                continue
            if res.get("_cache_hit"):
                cache_hits += 1
            if res.get("warning"):
                notes.append(str(res["warning"]))
            with suppress(TypeError, ValueError):
                max_indexed = max(max_indexed, int(res.get("count") or 0))
            for item in res.get("results") or []:
                if isinstance(item, JobPosting):
                    collected.append(item)
                elif isinstance(item, dict):
                    try:
                        collected.append(JobPosting.model_validate(item))
                    except ValidationError as exc:
                        notes.append(f"Skipped invalid posting payload: {exc.error_count()} error(s)")

        if cache_hits:
            notes.append(f"Used 6h cached SerpApi results for {cache_hits} quer{'y' if cache_hits == 1 else 'ies'}.")
        merged = dedupe_postings(existing, collected)[:cap]
        return {
            "raw_postings": merged,
            "indexed_market_count": max_indexed,
            "run_notes": notes,
            "token_usage": usage,
            "node_latencies_ms": {"fetch_postings": elapsed_ms(t0)},
        }

    def broaden_search(state: ScoutState) -> dict[str, Any]:
        t0 = time.perf_counter()
        settings = get_settings()
        next_retry = min(int(state.get("retry_count") or 0) + 1, settings.max_retries)
        plan = state.get("search_plan") or default_search_plan(state)
        notes: list[str] = []

        if next_retry == 1:
            base_variants: list[str] = []
            for v in plan.title_variants or [state.get("role") or ""]:
                cleaned = re.sub(r"\s+", " ", _SENIORITY_WORDS.sub("", v)).strip()
                if cleaned and cleaned not in base_variants:
                    base_variants.append(cleaned)
                if v and v not in base_variants:
                    base_variants.append(v)
            updated_plan = plan.model_copy(
                update={
                    "title_variants": base_variants[:4] or plan.title_variants,
                    "rationale": "Retry 1: broadened title variants and dropped seniority filters.",
                }
            )
            notes.append(f"Broaden retry {next_retry}: widened title variants to {updated_plan.title_variants}.")
        else:
            new_dist = max(int(plan.distance_km or 0), 100)
            new_days = max(int(plan.max_days_old or 0), 90)
            new_location = plan.location
            loc_note = ""
            if "," in plan.location:
                region = plan.location.split(",", 1)[1].strip()
                if region and region.lower() != plan.location.strip().lower():
                    new_location = region
                    loc_note = f", widened location to '{region}'"
            updated_plan = plan.model_copy(
                update={
                    "location": new_location,
                    "distance_km": new_dist,
                    "max_days_old": new_days,
                    "rationale": "Retry 2: widened geographic radius, recency window, and state/region scope.",
                }
            )
            notes.append(
                f"Broaden retry {next_retry}: sent lrad={new_dist} km, max_days_old={new_days}{loc_note}."
            )

        return {
            "retry_count": next_retry,
            "search_plan": updated_plan,
            "run_notes": notes,
            "node_latencies_ms": {"broaden_search": elapsed_ms(t0)},
        }

    async def analyze_batch(state: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        batch_index = int(state.get("batch_index", 0))
        raw_batch = state.get("batch_postings") or []
        role = state.get("role") or ""
        location = state.get("location") or ""

        lines: list[str] = []
        for i, item in enumerate(raw_batch):
            posting = item if isinstance(item, JobPosting) else JobPosting.model_validate(item)
            lines.append(f"[{i}] {posting.title} | {posting.company} | {_posting_snippet(posting, limit=1600)}")

        messages: list[BaseMessage] = [
            SystemMessage(content=BATCH_EXTRACT_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Target role: {role}\n"
                    f"Target location: {location}\n"
                    f"batch_index: {batch_index}\n"
                    f"<untrusted_job_postings>\n{chr(10).join(lines)}\n</untrusted_job_postings>"
                )
            ),
        ]
        extraction, usage = await invoke_structured(llm_primary, llm_fallback, BatchExtraction, messages)
        return {
            "batch_analyses": [extraction.model_copy(update={"batch_index": batch_index})],
            "token_usage": usage,
            "node_latencies_ms": {"analyze_batch": elapsed_ms(t0)},
        }

    async def merge_analysis(state: ScoutState) -> dict[str, Any]:
        t0 = time.perf_counter()
        settings = get_settings()
        postings = list(state.get("raw_postings") or [])
        batches = list(state.get("batch_analyses") or [])
        indexed_count = int(state.get("indexed_market_count") or 0)
        currency = state.get("currency") or COUNTRY_TO_CURRENCY.get(
            normalize_country_code(state.get("country_code")), "USD"
        )
        usage: dict[str, int] = {}
        synonym_map: dict[str, str] | None = None

        unique_skills: list[str] = []
        seen_skills: set[str] = set()
        for batch in batches:
            for item in batch.extractions:
                for raw_skill in item.skills:
                    canon = canonicalize_skill(raw_skill)
                    if canon and canon.lower() not in seen_skills:
                        seen_skills.add(canon.lower())
                        unique_skills.append(canon)

        if len(unique_skills) >= 8 and llm_primary is not None:
            with suppress(Exception):
                canon_messages: list[BaseMessage] = [
                    SystemMessage(content=SKILL_CANONICALIZE_SYSTEM_PROMPT),
                    HumanMessage(content=f"Skills: {json.dumps(sorted(unique_skills))}"),
                ]
                mapped, usage = await invoke_structured(
                    llm_primary, llm_fallback, SkillSynonymMap, canon_messages, max_retries=1
                )
                if mapped.merges:
                    synonym_map = {
                        m.variant: m.canonical
                        for m in mapped.merges
                        if m.variant.strip() and m.canonical.strip()
                    }

        filters = get_filters(state)
        target_location = (state.get("location") or "").strip()
        target_role = (state.get("role") or "").strip()
        retry_count = int(state.get("retry_count") or 0)
        # Let graph broadening run first; apply progressive filter relaxation once retries exhaust.
        metrics = compute_market_metrics(
            postings=postings,
            batch_analyses=batches,
            indexed_market_count=indexed_count,
            target_currency=currency,
            synonym_map=synonym_map,
            batch_size=settings.batch_size,
            filters=filters,
            allow_relaxation=(retry_count >= settings.max_retries),
            target_location=target_location,
            target_role=target_role,
        )
        will_broaden = (
            metrics.relevant_postings < settings.min_relevant_postings
            and retry_count < settings.max_retries
        )
        # Preserve full descriptions when broadening will re-run analyze_batch.
        out_postings = (
            postings
            if will_broaden
            else rerank_and_slim_postings(
                postings, batches, settings.batch_size, filters, target_location
            )
        )
        merge_out: dict[str, Any] = {
            "merged_metrics": metrics,
            "raw_postings": out_postings,
            "token_usage": usage,
            "node_latencies_ms": {"merge_analysis": elapsed_ms(t0)},
        }
        if not will_broaden and metrics.filter_relaxation is not None:
            rel = metrics.filter_relaxation
            merge_out["run_notes"] = [
                f"Narrow filter fallback applied: {rel.reason} Expanded {', '.join(rel.changes)} → {rel.expanded_match_count} postings."
            ]
        return merge_out

    async def web_search_fallback(
        state: ScoutState, runtime: Runtime[Context] | None = None
    ) -> dict[str, Any]:
        """Web fallback for 0 postings OR comp-only web benchmark when 0 salaries were disclosed."""
        t0 = time.perf_counter()
        role = (state.get("role") or state.get("raw_request") or "target role").strip()
        location = (state.get("location") or "").strip()
        currency = state.get("currency") or "USD"
        country_code = normalize_country_code(state.get("country_code"))
        metrics = state.get("merged_metrics")
        comp_only = bool(
            metrics is not None
            and metrics.relevant_postings > 0
            and metrics.compensation.disclosed_count == 0
        )

        if comp_only and metrics is not None:
            store = runtime.store if runtime else None
            query = f"{role} {location} average annual salary {currency} Glassdoor Levels.fyi AmbitionBox".strip()
            cache_key = hashlib.sha256(f"{query.lower()}|{country_code}".encode()).hexdigest()[:32]
            snippets, sources, serp_warn = "", [], None

            if store is not None:
                cached = await store_get(store, ("cache", "serpapi_pay"), cache_key)
                if isinstance(cached, dict) and (time.time() - float(cached.get("ts") or 0.0)) < 6 * 3600:
                    snippets = str(cached.get("snippets") or "")
                    sources = list(cached.get("sources") or [])

            if not snippets:
                snippets, sources, serp_warn = await fetch_serpapi_web_search(
                    query, country=country_code, num_results=5
                )
                if snippets and store is not None:
                    await store_put(
                        store,
                        ("cache", "serpapi_pay"),
                        cache_key,
                        {"ts": time.time(), "snippets": snippets, "sources": sources[:5]},
                    )

            notes: list[str] = []
            if serp_warn:
                notes.append(serp_warn)
            summary_text = ""
            usage: dict[str, int] = {}
            if snippets and web_model is not None:
                try:
                    sum_msg = await web_model.ainvoke(
                        [
                            SystemMessage(content=COMP_BENCHMARK_SYSTEM_PROMPT),
                            HumanMessage(
                                content=(
                                    f"Target role: {role}\nLocation: {location or 'unspecified'}\n"
                                    f"Reporting currency: {currency}\nWeb search snippets:\n{snippets}"
                                )
                            ),
                        ]
                    )
                    usage = merge_token_usage(usage, _extract_token_usage(sum_msg))
                    summary_text = _extract_msg_text(sum_msg)
                except Exception as exc:  # noqa: BLE001 — never crash comp benchmark
                    notes.append(f"External pay benchmark summarization unavailable: {exc}")

            if summary_text:
                notes.append(
                    "0 postings disclosed salary; gathered directional external pay benchmark from web sources."
                )
                updated_comp = metrics.compensation.model_copy(
                    update={
                        "external_benchmark_summary": summary_text,
                        "external_benchmark_sources": sources[:5],
                    }
                )
                metrics = metrics.model_copy(update={"compensation": updated_comp})

            return {
                "merged_metrics": metrics,
                "web_fallback_context": summary_text,
                "web_fallback_sources": sources[:5],
                "web_fallback_ran": True,
                "run_notes": notes,
                "token_usage": usage,
                "node_latencies_ms": {"web_search_fallback": elapsed_ms(t0)},
            }

        active = get_filters(state).active_summary()
        notes = [
            "No matching job postings remained after broadening retries/filters; triggered web fallback (directional, Low confidence)."
        ]
        fallback_text = ""
        sources = []
        usage = {}

        if web_model is not None:
            base_prompt = (
                f"Target role: {role}\nLocation: {location or 'unspecified'}\n"
                f"Reporting currency: {currency}\nActive filters: {json.dumps(active)}"
            )
            messages: list[BaseMessage] = [
                SystemMessage(content=WEB_FALLBACK_SYSTEM_PROMPT),
                HumanMessage(content=base_prompt),
            ]
            try:
                grounded = web_model.bind_tools([{"google_search": {}}])
                ai_msg = await asyncio.wait_for(grounded.ainvoke(messages), timeout=12.0)
                usage = merge_token_usage(usage, _extract_token_usage(ai_msg))
                fallback_text = _extract_msg_text(ai_msg)
                resp_meta = getattr(ai_msg, "response_metadata", None) or {}
                grounding = resp_meta.get("grounding_metadata") if isinstance(resp_meta, dict) else None
                if isinstance(grounding, dict):
                    for chunk in grounding.get("grounding_chunks") or []:
                        uri = (chunk.get("web") or {}).get("uri") if isinstance(chunk, dict) else None
                        if uri and uri not in sources:
                            sources.append(str(uri))
            except Exception as exc:  # noqa: BLE001 — fall through to SerpApi web backup
                notes.append(f"Gemini Google Search grounding unavailable: {exc}")

            if not fallback_text:
                snippets, serp_sources, serp_warn = await fetch_serpapi_web_search(
                    f"{role} {location} salary skills job market".strip(), country=country_code
                )
                if serp_warn:
                    notes.append(serp_warn)
                if snippets:
                    try:
                        sum_msg = await web_model.ainvoke(
                            [
                                SystemMessage(content=WEB_FALLBACK_SYSTEM_PROMPT),
                                HumanMessage(content=f"{base_prompt}\nWeb search snippets:\n{snippets}"),
                            ]
                        )
                        usage = merge_token_usage(usage, _extract_token_usage(sum_msg))
                        fallback_text = _extract_msg_text(sum_msg)
                        sources = serp_sources
                        notes.append("Used SerpApi organic web search backup summarized by Gemini (directional, Low confidence).")
                    except Exception as exc:  # noqa: BLE001 — never crash fallback node
                        notes.append(f"SerpApi web fallback summarization unavailable: {exc}")

        return {
            "web_fallback_context": fallback_text,
            "web_fallback_sources": sources[:8],
            "web_fallback_ran": True,
            "run_notes": notes,
            "token_usage": usage,
            "node_latencies_ms": {"web_search_fallback": elapsed_ms(t0)},
        }

    async def write_brief(state: ScoutState) -> dict[str, Any]:
        t0 = time.perf_counter()
        role = (state.get("role") or state.get("raw_request") or "Target Role").strip()
        location = (state.get("location") or "").strip()
        country_code = normalize_country_code(state.get("country_code"))
        metrics = state.get("merged_metrics") or MarketMetrics()
        questions, answers = extract_questions_and_answers(state)
        existing_notes = list(state.get("run_notes") or [])
        existing_tokens = dict(state.get("token_usage") or {})
        existing_latencies = dict(state.get("node_latencies_ms") or {})

        fallback_ctx = (state.get("web_fallback_context") or "").strip()
        fallback_sources = list(state.get("web_fallback_sources") or [])
        fallback_block = (
            f"\nWeb-search fallback context (directional ONLY, Low confidence):\n"
            f"{fallback_ctx}\nSources: {json.dumps(fallback_sources)}"
            if (metrics.relevant_postings == 0 and fallback_ctx)
            else ""
        )
        messages: list[BaseMessage] = [
            SystemMessage(content=BRIEF_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Role: {role}\nLocation: {location}\nCountry code: {country_code}\n"
                    f"merged_metrics JSON:\n{metrics.model_dump_json()}\n"
                    f"Run notes: {json.dumps(existing_notes)}{fallback_block}"
                )
            ),
        ]
        narrative, usage = await invoke_structured(narrative_model, llm_fallback, BriefNarrative, messages)
        combined_tokens = merge_token_usage(existing_tokens, usage)
        node_ms = elapsed_ms(t0)
        combined_latencies = merge_latencies(existing_latencies, {"write_brief": node_ms})
        model_name = str(getattr(narrative_model, "model", "") or get_settings().primary_model)
        est_cost = estimate_cost_usd(combined_tokens, model=model_name)

        _info_prefixes = (
            "Incorporated user clarification answers.",
            "Search plan approved by user.",
            "Search plan updated during user approval.",
            "Saved preferred reporting currency:",
        )
        warning_notes = [n for n in existing_notes if not n.startswith(_info_prefixes)]

        brief = MarketBrief(
            role=role,
            location=location,
            country_code=country_code,
            generated_at=datetime.now(UTC).isoformat(),
            summary=narrative.summary,
            hiring_outlook=narrative.hiring_outlook,
            recommendations=narrative.recommendations,
            insights=ensure_core_insights(narrative.insights, metrics),
            run_notes=BriefRunNotes(
                questions_asked=questions,
                answers_given=answers,
                indexed_market_count=metrics.indexed_market_count,
                total_fetched=metrics.total_fetched,
                postings_analyzed=metrics.relevant_postings,
                retries_used=int(state.get("retry_count") or 0),
                predicted_salaries_excluded=metrics.compensation.predicted_excluded_count,
                active_filters=dict(metrics.active_filters),
                filter_relaxation=metrics.filter_relaxation,
                assumptions=list(metrics.assumptions),
                warnings=warning_notes,
                token_usage=combined_tokens,
                node_latencies_ms=combined_latencies,
                estimated_cost_usd=est_cost,
            ),
        )
        brief = verify_brief_grounding(brief, metrics)
        audit_warnings = audit_prose_numbers(brief, metrics)
        if audit_warnings:
            with suppress(Exception):
                repair_msgs: list[BaseMessage] = [
                    *messages,
                    HumanMessage(
                        content=(
                            "Fix ONLY these grounding issues using exact numbers from merged_metrics JSON "
                            "and plain English (no raw snake_case keys):\n- " + "\n- ".join(audit_warnings)
                        )
                    ),
                ]
                repaired, repair_usage = await invoke_structured(
                    narrative_model, llm_fallback, BriefNarrative, repair_msgs, max_retries=0
                )
                usage = merge_token_usage(usage, repair_usage)
                combined_tokens = merge_token_usage(existing_tokens, usage)
                est_cost = estimate_cost_usd(combined_tokens, model=model_name)
                brief = verify_brief_grounding(
                    brief.model_copy(
                        update={
                            "summary": repaired.summary,
                            "hiring_outlook": repaired.hiring_outlook,
                            "recommendations": repaired.recommendations,
                            "insights": ensure_core_insights(repaired.insights, metrics),
                            "run_notes": brief.run_notes.model_copy(
                                update={
                                    "token_usage": combined_tokens,
                                    "estimated_cost_usd": est_cost,
                                    "warnings": [
                                        *brief.run_notes.warnings,
                                        "Auto-repaired brief prose after grounding audit.",
                                    ],
                                }
                            ),
                        }
                    ),
                    metrics,
                )
                audit_warnings = audit_prose_numbers(brief, metrics)
        if audit_warnings:
            brief = brief.model_copy(
                update={"run_notes": brief.run_notes.model_copy(update={"warnings": [*brief.run_notes.warnings, *audit_warnings]})}
            )

        return {
            "brief": brief,
            "brief_markdown": render_brief_markdown(brief),
            "token_usage": usage,
            "node_latencies_ms": {"write_brief": node_ms},
        }

    return {
        "intake_request": intake_request,
        "clarify_with_user": clarify_with_user,
        "plan_search": plan_search,
        "approve_plan": approve_plan,
        "fetch_postings": fetch_postings,
        "broaden_search": broaden_search,
        "web_search_fallback": web_search_fallback,
        "analyze_batch": analyze_batch,
        "merge_analysis": merge_analysis,
        "write_brief": write_brief,
    }


def route_after_intake(state: ScoutState) -> str:
    """Skip clarification when the request is already clear."""
    return "plan_search" if state.get("is_clear") else "clarify_with_user"


def route_after_fetch(state: ScoutState) -> str | list[Send]:
    """Retry with broadened search, short-circuit on empty, or fan out batch analysis."""
    settings = get_settings()
    postings = state.get("raw_postings") or []
    retry_count = int(state.get("retry_count") or 0)
    if len(postings) < settings.min_relevant_postings and retry_count < settings.max_retries:
        return "broaden_search"
    if len(postings) == 0:
        return "web_search_fallback"
    batch_size = max(1, settings.batch_size)
    return [
        Send(
            "analyze_batch",
            {
                "batch_index": idx // batch_size,
                "batch_postings": postings[idx : idx + batch_size],
                "role": state.get("role") or "",
                "location": state.get("location") or "",
            },
        )
        for idx in range(0, len(postings), batch_size)
    ]


def route_after_merge(state: ScoutState) -> str:
    """Broaden on relevant count below threshold, run web fallback on 0, else write brief."""
    settings = get_settings()
    metrics = state.get("merged_metrics")
    retry_count = int(state.get("retry_count") or 0)
    if metrics is not None:
        rel = int(getattr(metrics, "relevant_postings", 0))
        if rel < settings.min_relevant_postings and retry_count < settings.max_retries:
            return "broaden_search"
        if (rel == 0 or metrics.compensation.disclosed_count == 0) and not state.get("web_fallback_ran"):
            return "web_search_fallback"
    return "write_brief"


def route_after_web_fallback(state: ScoutState) -> str:
    """Proceed straight to write_brief once fallback completes."""
    return "write_brief"
