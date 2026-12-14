"""API tests for the FastAPI SSE server using httpx ASGITransport."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import httpx
from httpx import ASGITransport
from langgraph.types import Command

from src.api.server import create_app


def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    event_name = ""
    data_lines: list[str] = []
    for line in body.splitlines():
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
        elif line == "" and event_name and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
            event_name = ""
            data_lines = []
    return events


class _FakeClearGraph:
    def __init__(self) -> None:
        self.states: dict[str, Any] = {}

    async def astream(
        self,
        graph_input: Any,
        *,
        config: dict[str, Any],
        context: Any,
        stream_mode: str,
    ) -> AsyncIterator[dict[str, Any]]:
        tid = config["configurable"]["thread_id"]
        yield {
            "intake_request": {
                "role": "Data Analyst",
                "location": "Austin",
                "is_clear": True,
                "node_latencies_ms": {"intake_request": 12.5},
            }
        }
        yield {
            "plan_search": {
                "search_plan": {"title_variants": ["Data Analyst"]},
                "node_latencies_ms": {"plan_search": 8.0},
            }
        }
        yield {"write_brief": {"node_latencies_ms": {"write_brief": 15.0}}}
        self.states[tid] = SimpleNamespace(
            values={
                "brief": {
                    "role": "Data Analyst",
                    "location": "Austin",
                    "summary": "OK",
                    "run_notes": {"estimated_cost_usd": 0.0012},
                },
                "brief_markdown": "# Market Brief",
                "run_notes": ["Completed cleanly."],
                "node_latencies_ms": {"intake_request": 12.5, "plan_search": 8.0, "write_brief": 15.0},
                "token_usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            },
            next=(),
            tasks=(),
        )

    async def aget_state(self, config: dict[str, Any]) -> Any:
        tid = config["configurable"]["thread_id"]
        return self.states.get(tid, SimpleNamespace(values={}, next=(), tasks=()))


class _FakeInterruptGraph:
    def __init__(self) -> None:
        self.resumed_values: list[Any] = []
        self.paused_threads: set[str] = set()
        self.completed_threads: set[str] = set()

    async def astream(
        self,
        graph_input: Any,
        *,
        config: dict[str, Any],
        context: Any,
        stream_mode: str,
    ) -> AsyncIterator[dict[str, Any]]:
        tid = config["configurable"]["thread_id"]
        if isinstance(graph_input, Command):
            self.resumed_values.append(graph_input.resume)
            self.paused_threads.discard(tid)
            self.completed_threads.add(tid)
            yield {"clarify_with_user": {}}
            yield {"write_brief": {"node_latencies_ms": {"write_brief": 10.0}}}
            return
        self.paused_threads.add(tid)
        yield {"intake_request": {"role": "Engineer", "location": "Texas", "is_clear": False}}
        yield {
            "__interrupt__": (
                SimpleNamespace(
                    value={"type": "clarify", "questions": ["Which engineering role?"]}
                ),
            )
        }

    async def aget_state(self, config: dict[str, Any]) -> Any:
        tid = config["configurable"]["thread_id"]
        if tid in self.paused_threads:
            return SimpleNamespace(
                values={"role": "Engineer", "location": "Texas"},
                next=("clarify_with_user",),
                tasks=(
                    SimpleNamespace(
                        interrupts=(SimpleNamespace(value={"type": "clarify"}),)
                    ),
                ),
            )
        if tid in self.completed_threads:
            return SimpleNamespace(
                values={
                    "brief": {"role": "Software Engineer", "location": "Austin, TX"},
                    "brief_markdown": "# Resumed Brief",
                    "run_notes": ["Incorporated user clarification answers."],
                    "node_latencies_ms": {"write_brief": 10.0},
                    "token_usage": {"total_tokens": 90},
                },
                next=(),
                tasks=(),
            )
        return SimpleNamespace(values={}, next=(), tasks=())


async def test_health_endpoint_includes_persistence_and_timing() -> None:
    app = create_app(graph=_FakeClearGraph())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "persistence": "injected"}
    assert "x-response-time-ms" in {k.lower() for k in resp.headers}


async def test_index_serves_html() -> None:
    app = create_app(graph=_FakeClearGraph())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "<html" in resp.text.lower()


async def test_post_runs_clear_request_and_get_runs() -> None:
    app = create_app(graph=_FakeClearGraph())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.post(
            "/runs",
            json={"query": "Data Analyst in Austin TX", "user_id": "tester"},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        events = _parse_sse(resp.text)
        names = [name for name, _ in events]
        assert "node_update" in names
        assert names[-1] == "complete"
        complete_data = events[-1][1]
        tid = complete_data["thread_id"]
        assert tid.startswith("tester:")
        assert complete_data["brief_markdown"] == "# Market Brief"
        assert complete_data["total_duration_ms"] > 0
        assert complete_data["estimated_cost_usd"] == 0.0012

        # GET /runs/{thread_id} -> 200 complete
        get_ok = await client.get(f"/runs/{tid}", params={"user_id": "tester"})
        assert get_ok.status_code == 200
        body = get_ok.json()
        assert body["status"] == "complete"
        assert body["brief_markdown"] == "# Market Brief"

        # Wrong user -> 403
        get_forbidden = await client.get(f"/runs/{tid}", params={"user_id": "other"})
        assert get_forbidden.status_code == 403

        # Missing thread -> 404
        get_missing = await client.get("/runs/tester:missing")
        assert get_missing.status_code == 404

        # Resuming a completed (non-paused) thread -> 409
        resume_conflict = await client.post(
            f"/runs/{tid}/resume",
            json={"resume_value": {"role": "X"}, "user_id": "tester"},
        )
        assert resume_conflict.status_code == 409


async def test_post_runs_interrupt_then_resume_and_ownership_guard() -> None:
    mock_graph = _FakeInterruptGraph()
    app = create_app(graph=mock_graph)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        start = await client.post("/runs", json={"query": "Engineer, Texas", "user_id": "u2"})
        assert start.status_code == 200
        start_events = _parse_sse(start.text)
        assert start_events[-1][0] == "interrupt"
        interrupt_data = start_events[-1][1]
        thread_id = interrupt_data["thread_id"]
        assert thread_id.startswith("u2:")
        assert interrupt_data["payload"]["type"] == "clarify"

        # GET paused run -> 200 interrupted
        get_paused = await client.get(f"/runs/{thread_id}", params={"user_id": "u2"})
        assert get_paused.status_code == 200
        assert get_paused.json()["status"] == "interrupted"

        # Resume with wrong user_id -> 403
        wrong_user = await client.post(
            f"/runs/{thread_id}/resume",
            json={"resume_value": {"role": "Hacker"}, "user_id": "u9"},
        )
        assert wrong_user.status_code == 403

        # Resume with correct user_id -> 200 complete
        resume = await client.post(
            f"/runs/{thread_id}/resume",
            json={"resume_value": {"role": "Software Engineer", "location": "Austin, TX"}, "user_id": "u2"},
        )
        assert resume.status_code == 200
        resume_events = _parse_sse(resume.text)
        assert any(name == "node_update" for name, _ in resume_events)
        assert resume_events[-1][0] == "complete"
        assert resume_events[-1][1]["thread_id"] == thread_id
        assert mock_graph.resumed_values == [{"role": "Software Engineer", "location": "Austin, TX"}]


async def test_preferences_get_put_clear_and_validation() -> None:
    app = create_app(graph=_FakeClearGraph())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        init = await client.get("/preferences", params={"user_id": "priya_in"})
        assert init.status_code == 200
        assert init.json() == {"user_id": "priya_in", "currency": None}

        saved = await client.put("/preferences", json={"user_id": "priya_in", "currency": "usd"})
        assert saved.status_code == 200
        assert saved.json() == {"user_id": "priya_in", "currency": "USD"}

        fetched = await client.get("/preferences", params={"user_id": "priya_in"})
        assert fetched.status_code == 200
        assert fetched.json() == {"user_id": "priya_in", "currency": "USD"}

        # Isolation across profiles
        other = await client.get("/preferences", params={"user_id": "alex_us"})
        assert other.status_code == 200
        assert other.json() == {"user_id": "alex_us", "currency": None}

        bad = await client.put("/preferences", json={"user_id": "priya_in", "currency": "12345"})
        assert bad.status_code == 422

        cleared = await client.put("/preferences", json={"user_id": "priya_in", "currency": None})
        assert cleared.status_code == 200
        assert cleared.json() == {"user_id": "priya_in", "currency": None}


async def test_run_history_list_reopen_isolation_and_delete() -> None:
    graph = _FakeClearGraph()
    app = create_app(graph=graph)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        r1 = await client.post("/runs", json={"query": "Data Analyst, Bangalore", "user_id": "priya_in"})
        assert r1.status_code == 200
        tid_priya = _parse_sse(r1.text)[-1][1]["thread_id"]

        r2 = await client.post("/runs", json={"query": "Data Analyst, Austin", "user_id": "alex_us"})
        assert r2.status_code == 200
        tid_alex = _parse_sse(r2.text)[-1][1]["thread_id"]

        hist_priya = await client.get("/runs", params={"user_id": "priya_in"})
        assert hist_priya.status_code == 200
        priya_ids = [item["thread_id"] for item in hist_priya.json()["runs"]]
        assert priya_ids == [tid_priya]
        assert tid_alex not in priya_ids

        # Clear checkpointer state to prove GET /runs/{tid} falls back to persistent Store history
        graph.states.clear()
        reopened = await client.get(f"/runs/{tid_priya}", params={"user_id": "priya_in"})
        assert reopened.status_code == 200
        assert reopened.json()["status"] == "complete"
        assert reopened.json()["brief"]["role"] == "Data Analyst"

        # Cross-profile delete blocked with 403
        bad_del = await client.delete(f"/runs/{tid_priya}", params={"user_id": "alex_us"})
        assert bad_del.status_code == 403

        ok_del = await client.delete(f"/runs/{tid_priya}", params={"user_id": "priya_in"})
        assert ok_del.status_code == 200
        assert ok_del.json() == {"deleted": True, "thread_id": tid_priya}

        after = await client.get("/runs", params={"user_id": "priya_in"})
        assert after.status_code == 200
        assert after.json()["runs"] == []


async def test_json_file_store_adelete_persists_to_disk(tmp_path: Any) -> None:
    from src.persistence import JsonFileStore

    store_file = tmp_path / "prefs.json"
    store = JsonFileStore(store_file)
    await store.aput(("priya_in", "preferences"), "currency", {"currency": "GBP"})
    await store.adelete(("priya_in", "preferences"), "currency")
    await store.adelete(("priya_in", "preferences"), "nonexistent")  # idempotent

    reloaded = JsonFileStore(store_file)
    assert await reloaded.aget(("priya_in", "preferences"), "currency") is None


def test_frontend_has_no_dangling_dom_ids_or_removed_helpers() -> None:
    import re
    from pathlib import Path

    html = Path("frontend/index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>(.*)</script>", html, re.DOTALL)
    assert match is not None
    script = match.group(1)

    dom_ids = set(re.findall(r'id="([^"]+)"', html))
    referenced_ids = set(re.findall(r'\$\("([^"]+)"\)', script))
    assert referenced_ids - dom_ids == set()

    for required in ("@media print", "print-brief-btn", "cancel-run-btn"):
        assert required in html

    for removed in (
        "renderRecentBriefs",
        "saveRecentBrief",
        "loadRecentBriefs",
        "user-id-input",
        "db-pill",
        "telemetry-bar",
        "thread-meta",
        "LangGraph",
        "SerpApi",
        "Gemini",
        "Pure-Python",
        "(HITL)",
    ):
        assert removed not in html
