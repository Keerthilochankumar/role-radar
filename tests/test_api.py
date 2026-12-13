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
