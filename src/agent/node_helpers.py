"""Pure helper utilities supporting LangGraph nodes in `src/agent/nodes.py`."""

from __future__ import annotations

import hashlib
import re
import time
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any

from src.agent.filters import apply_post_filters_with_relaxation, compute_match_score
from src.agent.state import ScoutState
from src.schemas import BatchExtraction, JobPosting, SearchFilters, SearchPlan

_VAGUE_TOKENS: frozenset[str] = frozenset(
    {"", "any", "anything", "not sure", "unsure", "idk", "whatever", "skip", "n/a", "na", "none"}
)
_SKILLS_SECTION_RE: re.Pattern[str] = re.compile(
    r"(?i)\b("
    r"qualifications|requirements|required skills|technical skills|key skills|"
    r"skills you['\u2019]?ll build|tech stack|what you['\u2019]?ll bring|"
    r"what we['\u2019]?re looking for|must[- ]have|experience\s*&\s*skills|about you"
    r")\b"
)
_SERPAPI_CACHE_TTL_SECONDS = 6 * 3600


async def store_get(store: Any, namespace: tuple[str, ...], key: str) -> Any:
    if store is None:
        return None
    try:
        item = await store.aget(namespace, key)
    except AttributeError:
        item = store.get(namespace, key)
    except Exception:  # noqa: BLE001 — store failures must not break intake
        return None
    if item is None:
        return None
    return getattr(item, "value", item)


async def store_put(store: Any, namespace: tuple[str, ...], key: str, value: Any) -> None:
    if store is None:
        return
    try:
        await store.aput(namespace, key, value)
    except AttributeError:
        store.put(namespace, key, value)
    except Exception:  # noqa: BLE001 — preference persistence is best-effort
        return


def is_vague_answer(value: str) -> bool:
    normalized = re.sub(r"\s+", " ", value.strip().lower()).rstrip(".!?")
    return normalized in _VAGUE_TOKENS


def normalize_country_code(code: str | None) -> str:
    cleaned = (code or "").strip().lower()
    if len(cleaned) == 2 and cleaned.isalpha():
        return cleaned
    return "us"


def default_search_plan(state: ScoutState) -> SearchPlan:
    role = (state.get("role") or state.get("raw_request") or "software engineer").strip()
    location = (state.get("location") or "").strip()
    country_code = normalize_country_code(state.get("country_code"))
    return SearchPlan(
        resolved_role=role,
        resolved_location=location,
        title_variants=[role],
        location=location,
        country_code=country_code,
        max_days_old=30,
        distance_km=50 if location else None,
        target_postings=100,
        rationale="Default search plan generated from intake fields.",
    )


def _posting_snippet(posting: JobPosting, limit: int = 1600) -> str:
    """Extract intro + first Qualifications/Skills section so boilerplate never hides skills."""
    text = re.sub(r"\s+", " ", posting.description or "").strip()
    if len(text) <= limit:
        return text
    match = _SKILLS_SECTION_RE.search(text)
    if match and match.start() > 350:
        intro = text[:380].rstrip()
        tail_budget = max(200, limit - len(intro) - 5)
        tail = text[match.start() : match.start() + tail_budget].strip()
        return f"{intro} ... {tail}"
    return text[:limit]


def serpapi_cache_key(call_args: dict[str, Any]) -> str:
    parts = [
        str(call_args.get("what") or "").strip().lower(),
        str(call_args.get("where") or "").strip().lower(),
        str(call_args.get("country") or "").strip().lower(),
        str(call_args.get("employment_type") or "any").strip().lower(),
        str(call_args.get("work_mode") or "any").strip().lower(),
        str(call_args.get("experience_level") or "any").strip().lower(),
        str(call_args.get("max_days_old") or ""),
        str(call_args.get("distance_km") or ""),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]


async def cache_get_serpapi(store: Any, cache_key: str) -> dict[str, Any] | None:
    if store is None:
        return None
    with suppress(Exception):
        cached = await store.aget(("cache", "serpapi"), cache_key)
        if cached is not None and isinstance(cached.value, dict):
            ts = float(cached.value.get("ts") or 0.0)
            if (time.time() - ts) < _SERPAPI_CACHE_TTL_SECONDS and "results" in cached.value:
                return {
                    "count": cached.value.get("count", 0),
                    "results": cached.value.get("results", []),
                    "warning": None,
                    "_cache_hit": True,
                }
    return None


async def cache_put_serpapi(store: Any, cache_key: str, res: dict[str, Any]) -> None:
    if store is None or res.get("warning") or not res.get("results"):
        return
    with suppress(Exception):
        serializable = [
            p.model_dump() if isinstance(p, JobPosting) else p for p in res["results"]
        ]
        await store.aput(
            ("cache", "serpapi"),
            cache_key,
            {
                "ts": time.time(),
                "count": int(res.get("count") or len(serializable)),
                "results": serializable,
            },
        )


def extract_questions_and_answers(state: ScoutState) -> tuple[list[str], list[str]]:
    questions = list(state.get("clarifying_questions") or [])
    answers_map = state.get("clarifying_answers") or {}
    answers = [f"{k}: {v}" for k, v in answers_map.items() if str(v).strip()]
    return questions, answers


def elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 2)


def get_filters(state: ScoutState) -> SearchFilters:
    raw = state.get("filters")
    if isinstance(raw, SearchFilters):
        return raw
    if isinstance(raw, dict):
        return SearchFilters.model_validate(raw)
    return SearchFilters()


def rerank_and_slim_postings(
    postings: list[JobPosting],
    batches: list[BatchExtraction],
    batch_size: int,
    filters: SearchFilters,
    target_location: str,
) -> list[JobPosting]:
    """Attach match_status, composite match_score (0–100), and filter_reason; drop description."""
    extracted_meta: dict[int, tuple[str, int | None, int | None, bool, int]] = {}
    for batch in batches:
        offset = batch.batch_index * batch_size
        for item in batch.extractions:
            gidx = offset + item.i
            if 0 <= gidx < len(postings):
                extracted_meta[gidx] = (
                    item.company_type,
                    item.exp_min_years,
                    item.exp_max_years,
                    bool(item.rel),
                    int(item.relevance_score),
                )

    now = datetime.now(UTC)
    enriched_all: list[JobPosting] = []
    rel_indices: list[int] = []
    for idx, p in enumerate(postings):
        updates: dict[str, Any] = {}
        rel_score = 2
        is_rel = True
        if idx in extracted_meta:
            ctype, emin, emax, is_rel, rel_score = extracted_meta[idx]
            if ctype and ctype != "unknown" and p.company_type == "unknown":
                updates["company_type"] = ctype
            if p.exp_min_years is None and p.exp_max_years is None:
                if emin is not None:
                    updates["exp_min_years"] = emin
                if emax is not None:
                    updates["exp_max_years"] = emax
        ep = p.model_copy(update=updates) if updates else p
        enriched_all.append(ep)
        if not batches or (is_rel and rel_score >= 2):
            rel_indices.append(idx)

    rel_pool = [enriched_all[i] for i in rel_indices]
    _, _, _, _, excl_reasons_local = apply_post_filters_with_relaxation(
        rel_pool, {}, filters, now, target_location=target_location
    )
    excl_by_global = {rel_indices[pos]: reason for pos, reason in excl_reasons_local.items()}
    rel_set = set(rel_indices)

    slim: list[JobPosting] = []
    for idx, ep in enumerate(enriched_all):
        rel_score = extracted_meta[idx][4] if idx in extracted_meta else 2
        score = compute_match_score(ep, rel_score, target_location, filters, now)
        if idx not in rel_set:
            status, reason = "irrelevant", "low role relevance"
        elif idx in excl_by_global:
            status, reason = "filtered", excl_by_global[idx]
        else:
            status, reason = "matched", ""
        slim.append(
            ep.model_copy(
                update={
                    "description": "",
                    "match_status": status,
                    "match_score": score,
                    "filter_reason": reason,
                }
            )
        )
    status_rank = {"matched": 0, "filtered": 1, "irrelevant": 2}
    slim.sort(key=lambda p: (status_rank.get(p.match_status, 2), -p.match_score))
    return slim
