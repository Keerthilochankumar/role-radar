"""FastAPI server exposing Talent Market Scout over Server-Sent Events (SSE)."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.agent.graph import create_graph
from src.agent.node_helpers import store_get, store_put
from src.agent.state import Context
from src.config import get_settings
from src.persistence import configure_windows_event_loop_for_postgres, open_persistence
from src.schemas import SearchFilters

configure_windows_event_loop_for_postgres()

logger = logging.getLogger(__name__)

FRONTEND_PATH = Path(__file__).resolve().parent.parent.parent / "frontend" / "index.html"

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


class RunRequest(BaseModel):
    """Request payload for starting a new market-brief run."""

    query: str = Field(..., min_length=2, max_length=500)
    user_id: str = Field(default="default", min_length=1, max_length=64)
    require_plan_approval: bool = False
    filters: SearchFilters = Field(default_factory=SearchFilters)


class ResumeRequest(BaseModel):
    """Request payload for resuming a paused HITL run."""

    resume_value: Any
    user_id: str = Field(default="default", min_length=1, max_length=64)
    require_plan_approval: bool = False


class PreferencesUpdate(BaseModel):
    """Request payload for updating or clearing a CSM profile's remembered currency."""

    user_id: str = Field(default="default", min_length=1, max_length=64)
    currency: str | None = Field(default=None, max_length=8)


_CURRENCY_CODE_RE = re.compile(r"^[A-Za-z]{3}$")


async def _store_delete(store: Any, namespace: tuple[str, ...], key: str) -> None:
    if store is None:
        return
    try:
        await store.adelete(namespace, key)
    except AttributeError:
        store.delete(namespace, key)
    except Exception:  # noqa: BLE001 — best-effort store cleanup
        return


async def _store_list_namespace(store: Any, namespace: tuple[str, ...], limit: int = 50) -> list[Any]:
    if store is None:
        return []
    try:
        items = await store.asearch(namespace, limit=limit)
    except AttributeError:
        items = store.search(namespace, limit=limit)
    except Exception:  # noqa: BLE001 — history listing must not break API
        return []
    return list(items or [])


async def _read_user_currency(store: Any, user_id: str) -> str | None:
    raw = await store_get(store, (user_id, "preferences"), "currency")
    val = (
        str(raw.get("currency") or "").strip().upper()
        if isinstance(raw, dict)
        else str(raw or "").strip().upper()
    )
    return val if _CURRENCY_CODE_RE.match(val) else None


async def _save_run_history(
    store: Any,
    user_id: str,
    thread_id: str,
    record: dict[str, Any],
) -> None:
    if store is None or record.get("brief") is None:
        return
    payload = {**record, "saved_at": datetime.now(UTC).isoformat()}
    await store_put(store, (user_id, "history"), thread_id, payload)


def _summarize_history_entry(key: str, value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    brief = value.get("brief")
    if not isinstance(brief, dict):
        return None
    metrics = brief.get("metrics") or {}
    comp = metrics.get("compensation") or {}
    outlook = brief.get("hiring_outlook") or {}
    return {
        "thread_id": str(value.get("thread_id") or key),
        "role": str(brief.get("role") or "Untitled Role"),
        "location": str(brief.get("location") or ""),
        "country_code": str(brief.get("country_code") or ""),
        "outlook": str(outlook.get("label") or "Competitive"),
        "relevant_postings": int(metrics.get("relevant_postings") or 0),
        "currency": str(comp.get("currency") or "USD"),
        "median_salary": comp.get("median"),
        "generated_at": str(brief.get("generated_at") or ""),
        "saved_at": str(value.get("saved_at") or brief.get("generated_at") or ""),
        "total_duration_ms": float(value.get("total_duration_ms") or 0.0),
        "estimated_cost_usd": float(value.get("estimated_cost_usd") or 0.0),
    }


async def _list_run_history(store: Any, user_id: str, limit: int = 15) -> list[dict[str, Any]]:
    items = await _store_list_namespace(store, (user_id, "history"), limit=50)
    summaries: list[dict[str, Any]] = []
    for item in items:
        key = str(getattr(item, "key", "") or "")
        value = getattr(item, "value", item)
        summary = _summarize_history_entry(key, value)
        if summary is not None:
            summaries.append(summary)
    summaries.sort(key=lambda r: r["saved_at"], reverse=True)
    return summaries[:limit]


def _sse_event(event: str, data: dict[str, Any]) -> str:
    """Serialize an SSE event frame with JSON data."""
    payload = json.dumps(data, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


def _summarize_node_update(node: str, update: Any) -> str:
    """Produce a concise, human-readable status message for a node update."""
    if not isinstance(update, dict):
        return f"Completed {node}"
    if node == "intake_request":
        role = update.get("role") or "role"
        loc = update.get("location") or "location"
        clarity = "clear" if update.get("is_clear") else "needs clarification"
        return f"Parsed request ({role}, {loc}) — {clarity}"
    if node == "clarify_with_user":
        return "Applied clarification answers"
    if node == "plan_search":
        plan = update.get("search_plan")
        variants = getattr(plan, "title_variants", None) or (
            plan.get("title_variants", []) if isinstance(plan, dict) else []
        )
        return f"Planned search ({len(variants)} title variants)"
    if node == "approve_plan":
        return "Search plan approved"
    if node == "fetch_postings":
        postings = update.get("raw_postings") or []
        return f"Fetched {len(postings)} deduplicated postings"
    if node == "broaden_search":
        retry = update.get("retry_count", "?")
        return f"Broadened search strategy (retry {retry})"
    if node == "web_search_fallback":
        return "0 postings found — ran Gemini Google Search fallback (directional)"
    if node == "analyze_batch":
        batches = update.get("batch_analyses") or []
        count = sum(len(getattr(b, "extractions", []) or []) for b in batches)
        return f"Analyzed batch ({count} postings extracted)"
    if node == "merge_analysis":
        metrics = update.get("merged_metrics")
        rel = getattr(metrics, "relevant_postings", None)
        return f"Merged metrics ({rel} relevant postings)" if rel is not None else "Merged metrics"
    if node == "write_brief":
        return "Generated evidence-backed hiring brief"
    return f"Completed {node}"


def _extract_interrupt_payload(chunk: Any) -> Any:
    """Unwrap LangGraph interrupt tuple/object into a JSON-serializable payload."""
    item = chunk[0] if isinstance(chunk, (list, tuple)) and chunk else chunk
    if hasattr(item, "value"):
        return item.value
    return item


def _to_jsonable(value: Any) -> Any:
    """Convert Pydantic models or arbitrary objects into JSON-serializable values."""
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def _summarize_postings(raw_postings: Any) -> list[dict[str, Any]]:
    """Return compact source postings metadata (without descriptions) for client inspection."""
    items: list[dict[str, Any]] = []
    for p in raw_postings or []:
        if hasattr(p, "model_dump"):
            d = p.model_dump(mode="json")
        elif isinstance(p, dict):
            d = p
        else:
            continue
        items.append(
            {
                "id": d.get("id", ""),
                "title": d.get("title", ""),
                "company": d.get("company", ""),
                "location": d.get("location", ""),
                "salary_min": d.get("salary_min"),
                "salary_max": d.get("salary_max"),
                "currency": d.get("currency", ""),
                "salary_is_predicted": bool(d.get("salary_is_predicted", False)),
                "created": d.get("created", ""),
                "redirect_url": d.get("redirect_url", ""),
                "schedule_type": d.get("schedule_type", ""),
                "work_from_home": bool(d.get("work_from_home", False)),
                "company_type": d.get("company_type", "unknown"),
                "exp_min_years": d.get("exp_min_years"),
                "exp_max_years": d.get("exp_max_years"),
                "match_status": d.get("match_status", "matched"),
                "match_score": int(d.get("match_score") or 0),
                "filter_reason": d.get("filter_reason", ""),
            }
        )
    return items


def _snapshot_has_interrupt(snapshot: Any) -> bool:
    """Return True if a LangGraph StateSnapshot is paused at an interrupt or next node."""
    if getattr(snapshot, "next", None):
        return True
    tasks = getattr(snapshot, "tasks", ()) or ()
    return any(bool(getattr(task, "interrupts", ()) or ()) for task in tasks)


def _extract_estimated_cost(brief: Any) -> float:
    """Safely extract estimated_cost_usd from a MarketBrief model or dict."""
    if brief is None:
        return 0.0
    if isinstance(brief, dict):
        notes = brief.get("run_notes") or {}
        if isinstance(notes, dict):
            return float(notes.get("estimated_cost_usd") or 0.0)
        return 0.0
    notes = getattr(brief, "run_notes", None)
    if notes is None:
        return 0.0
    return float(getattr(notes, "estimated_cost_usd", 0.0) or 0.0)


def _extract_node_duration_ms(node_name: str, update: Any) -> float | None:
    """Extract per-node latency from a node update dict if present."""
    if not isinstance(update, dict):
        return None
    latencies = update.get("node_latencies_ms")
    if isinstance(latencies, dict) and node_name in latencies:
        val = latencies[node_name]
        if isinstance(val, (int, float)):
            return round(float(val), 2)
    return None


async def _stream_graph_run(
    graph: Any,
    graph_input: Any,
    *,
    request: Request,
    thread_id: str,
    user_id: str,
    require_plan_approval: bool,
    store: Any = None,
) -> AsyncIterator[str]:
    """Stream LangGraph node updates, interrupts, and final brief over SSE."""
    settings = get_settings()
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": settings.max_concurrency,
    }
    context = Context(user_id=user_id, require_plan_approval=require_plan_approval)

    saw_interrupt = False
    try:
        async for chunk in graph.astream(
            graph_input,
            config=config,
            context=context,
            stream_mode="updates",
        ):
            if await request.is_disconnected():
                logger.info("Client disconnected mid-stream for thread %s", thread_id)
                return

            if not isinstance(chunk, dict):
                continue

            if "__interrupt__" in chunk:
                saw_interrupt = True
                payload = _extract_interrupt_payload(chunk["__interrupt__"])
                yield _sse_event(
                    "interrupt",
                    {"thread_id": thread_id, "payload": _to_jsonable(payload)},
                )
                return

            for node_name, update in chunk.items():
                if node_name.startswith("__"):
                    continue
                summary = _summarize_node_update(node_name, update)
                event_data: dict[str, Any] = {
                    "thread_id": thread_id,
                    "node": node_name,
                    "summary": summary,
                }
                duration_ms = _extract_node_duration_ms(node_name, update)
                if duration_ms is not None:
                    event_data["duration_ms"] = duration_ms
                yield _sse_event("node_update", event_data)

        if not saw_interrupt:
            snapshot = await graph.aget_state(config)
            values = getattr(snapshot, "values", {}) or {}
            # Check for interrupts persisted on state tasks (handles edge cases across versions)
            tasks = getattr(snapshot, "tasks", ()) or ()
            for task in tasks:
                interrupts = getattr(task, "interrupts", ()) or ()
                if interrupts:
                    payload = _extract_interrupt_payload(interrupts)
                    yield _sse_event(
                        "interrupt",
                        {"thread_id": thread_id, "payload": _to_jsonable(payload)},
                    )
                    return

            brief_raw = values.get("brief")
            node_latencies = values.get("node_latencies_ms") or {}
            total_duration_ms = round(
                sum(float(v) for v in node_latencies.values() if isinstance(v, (int, float))),
                2,
            )
            token_usage = values.get("token_usage") or {}
            estimated_cost_usd = _extract_estimated_cost(brief_raw)
            brief_json = _to_jsonable(brief_raw)
            brief_markdown = values.get("brief_markdown") or ""
            postings_summary = _summarize_postings(values.get("raw_postings"))

            await _save_run_history(
                store,
                user_id,
                thread_id,
                {
                    "thread_id": thread_id,
                    "brief": brief_json,
                    "brief_markdown": brief_markdown,
                    "token_usage": token_usage,
                    "total_duration_ms": total_duration_ms,
                    "estimated_cost_usd": estimated_cost_usd,
                    "postings": postings_summary,
                },
            )

            yield _sse_event(
                "complete",
                {
                    "thread_id": thread_id,
                    "brief": brief_json,
                    "brief_markdown": brief_markdown,
                    "run_notes": values.get("run_notes") or [],
                    "node_latencies_ms": node_latencies,
                    "total_duration_ms": total_duration_ms,
                    "token_usage": token_usage,
                    "estimated_cost_usd": estimated_cost_usd,
                    "postings": postings_summary,
                },
            )
    except Exception:
        logger.exception("Unhandled error while streaming thread %s", thread_id)
        yield _sse_event(
            "error",
            {
                "thread_id": thread_id,
                "message": "Run failed while processing the request. Check server logs for details.",
            },
        )


def create_app(
    *,
    graph: Any | None = None,
    checkpointer: Any | None = None,
    store: Any | None = None,
) -> FastAPI:
    """Build the FastAPI application with optional dependency injection for tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if graph is not None:
            app.state.graph = graph
            app.state.checkpointer = checkpointer
            app.state.store = store if store is not None else InMemoryStore()
            app.state.persistence_backend = "injected"
            yield
            return

        if checkpointer is not None:
            resolved_store = store if store is not None else InMemoryStore()
            app.state.checkpointer = checkpointer
            app.state.store = resolved_store
            app.state.persistence_backend = "injected"
            app.state.graph = create_graph(checkpointer=checkpointer, store=resolved_store)
            yield
            return

        settings = get_settings()
        # ponytail: single open_persistence selector (Postgres when DATABASE_URL set, else SQLite + JSON)
        async with open_persistence(settings) as (backend, saver, resolved_store):
            app.state.checkpointer = saver
            app.state.store = resolved_store
            app.state.persistence_backend = backend
            app.state.graph = create_graph(checkpointer=saver, store=resolved_store)
            yield

    app = FastAPI(title="Talent Market Scout", version="0.1.0", lifespan=lifespan)
    app.state.persistence_backend = "injected"

    @app.middleware("http")
    async def add_timing_header(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.2f}"
        logger.info(
            "%s %s -> %d (%.2f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "persistence": app.state.persistence_backend}

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(FRONTEND_PATH)

    @app.get("/preferences")
    async def get_preferences(user_id: str = "default") -> dict[str, Any]:
        uid = user_id.strip() or "default"
        currency = await _read_user_currency(app.state.store, uid)
        return {"user_id": uid, "currency": currency}

    @app.put("/preferences")
    async def update_preferences(payload: PreferencesUpdate) -> dict[str, Any]:
        uid = payload.user_id.strip() or "default"
        raw_cur = (payload.currency or "").strip().upper()
        if not raw_cur:
            await _store_delete(app.state.store, (uid, "preferences"), "currency")
            return {"user_id": uid, "currency": None}
        if not _CURRENCY_CODE_RE.match(raw_cur):
            raise HTTPException(
                status_code=422,
                detail="Currency must be a 3-letter ISO code (e.g. USD, INR, GBP).",
            )
        await store_put(app.state.store, (uid, "preferences"), "currency", {"currency": raw_cur})
        return {"user_id": uid, "currency": raw_cur}

    @app.get("/runs")
    async def list_runs(user_id: str = "default", limit: int = 15) -> dict[str, Any]:
        uid = user_id.strip() or "default"
        capped = max(1, min(int(limit), 50))
        runs = await _list_run_history(app.state.store, uid, limit=capped)
        return {"user_id": uid, "runs": runs}

    @app.post("/runs")
    async def start_run(payload: RunRequest, request: Request) -> StreamingResponse:
        user_id = payload.user_id.strip() or "default"
        thread_id = f"{user_id}:{uuid4().hex[:12]}"
        return StreamingResponse(
            _stream_graph_run(
                app.state.graph,
                {"raw_request": payload.query.strip(), "filters": payload.filters},
                request=request,
                thread_id=thread_id,
                user_id=user_id,
                require_plan_approval=payload.require_plan_approval,
                store=app.state.store,
            ),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    @app.get("/runs/{thread_id}")
    async def get_run(thread_id: str, user_id: str | None = None) -> dict[str, Any]:
        if user_id is not None and not thread_id.startswith(f"{user_id}:"):
            raise HTTPException(status_code=403, detail="Thread does not belong to user.")

        snapshot = await app.state.graph.aget_state({"configurable": {"thread_id": thread_id}})
        values = getattr(snapshot, "values", None) or {}
        next_nodes = getattr(snapshot, "next", None)

        if not values and not next_nodes:
            owner_uid = thread_id.split(":", 1)[0] if ":" in thread_id else (user_id or "default")
            saved = await store_get(app.state.store, (owner_uid, "history"), thread_id)
            if isinstance(saved, dict) and saved.get("brief") is not None:
                return {
                    "thread_id": thread_id,
                    "status": "complete",
                    "node_latencies_ms": {},
                    "token_usage": saved.get("token_usage") or {},
                    "total_duration_ms": float(saved.get("total_duration_ms") or 0.0),
                    "estimated_cost_usd": float(saved.get("estimated_cost_usd") or 0.0),
                    "brief": saved.get("brief"),
                    "brief_markdown": saved.get("brief_markdown") or "",
                    "postings": saved.get("postings") or [],
                }
            raise HTTPException(status_code=404, detail="Run not found.")

        if _snapshot_has_interrupt(snapshot):
            status = "interrupted"
        elif values.get("brief") is not None:
            status = "complete"
        else:
            status = "running"

        node_latencies = values.get("node_latencies_ms") or {}
        return {
            "thread_id": thread_id,
            "status": status,
            "node_latencies_ms": node_latencies,
            "total_duration_ms": round(
                sum(float(v) for v in node_latencies.values() if isinstance(v, (int, float))),
                2,
            ),
            "token_usage": values.get("token_usage") or {},
            "estimated_cost_usd": _extract_estimated_cost(values.get("brief")),
            "brief": _to_jsonable(values.get("brief")),
            "brief_markdown": values.get("brief_markdown") or "",
            "postings": _summarize_postings(values.get("raw_postings")),
        }

    @app.delete("/runs/{thread_id}")
    async def delete_run(thread_id: str, user_id: str = "default") -> dict[str, Any]:
        uid = user_id.strip() or "default"
        if not thread_id.startswith(f"{uid}:"):
            raise HTTPException(status_code=403, detail="Thread does not belong to user.")
        await _store_delete(app.state.store, (uid, "history"), thread_id)
        return {"deleted": True, "thread_id": thread_id}

    @app.post("/runs/{thread_id}/resume")
    async def resume_run(
        thread_id: str, payload: ResumeRequest, request: Request
    ) -> StreamingResponse:
        user_id = payload.user_id.strip() or "default"
        if not thread_id.startswith(f"{user_id}:"):
            raise HTTPException(status_code=403, detail="Thread does not belong to user.")

        snapshot = await app.state.graph.aget_state({"configurable": {"thread_id": thread_id}})
        if not _snapshot_has_interrupt(snapshot):
            raise HTTPException(
                status_code=409,
                detail="Run is not paused and cannot be resumed.",
            )

        return StreamingResponse(
            _stream_graph_run(
                app.state.graph,
                Command(resume=payload.resume_value),
                request=request,
                thread_id=thread_id,
                user_id=user_id,
                require_plan_approval=payload.require_plan_approval,
                store=app.state.store,
            ),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    return app


app = create_app()
