"""Integration tests for the Talent Market Scout LangGraph workflow (offline)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.agent.graph import create_graph
from src.agent.state import Context
from src.schemas import (
    BatchExtraction,
    BriefNarrative,
    HiringOutlook,
    Insight,
    IntakeAssessment,
    JobPosting,
    PostingExtraction,
    Recommendations,
    SearchPlan,
    SkillMerge,
    SkillSynonymMap,
)


def _iso_days_ago(days: int) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).isoformat().replace("+00:00", "Z")


def _make_posting(idx: int, *, salary: float = 100_000, currency: str = "USD") -> dict[str, Any]:
    return JobPosting(
        id=f"job-{idx}",
        title=f"Data Analyst {idx}",
        company=f"Company {idx % 10}",
        location="Austin, TX",
        country_code="us",
        description="SQL, Python, and PostgreSQL experience required.",
        created=_iso_days_ago(idx % 20),
        salary_min=salary,
        salary_max=salary + 10_000,
        salary_is_predicted=False,
        currency=currency,
    ).model_dump()


class FakeStructuredRunnable:
    def __init__(self, llm: FakeLLM, schema: type[Any]) -> None:
        self._llm = llm
        self._schema = schema

    async def ainvoke(self, messages: list[Any]) -> dict[str, Any]:
        return self._llm.handle_structured(self._schema, messages)


class FakeBoundRunnable:
    def __init__(self, llm: FakeLLM, tool_calls: list[dict[str, Any]] | None = None) -> None:
        self._llm = llm
        self._tool_calls = tool_calls

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self._llm.fetch_calls += 1
        tcs = self._tool_calls or [
            {
                "name": "search_jobs",
                "args": {
                    "what": "Data Analyst",
                    "where": "Austin",
                    "country": "us",
                    "page": 1,
                    "results_per_page": 50,
                },
                "id": f"tc-{self._llm.fetch_calls}",
            }
        ]
        return AIMessage(
            content="",
            tool_calls=tcs,
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )


class FakeLLM:
    """Deterministic fake chat model tracking call counts per schema."""

    def __init__(
        self,
        *,
        intake: IntakeAssessment | None = None,
        plan: SearchPlan | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        skills_override: list[str] | None = None,
        synonym_merges: list[SkillMerge] | None = None,
    ) -> None:
        self.intake_response = intake or IntakeAssessment(
            role="Data Analyst",
            location="Austin, TX",
            country_code="us",
            seniority="mid-level",
            currency="USD",
            is_clear=True,
            clarifying_questions=[],
        )
        self.plan_response = plan or SearchPlan(
            title_variants=["Data Analyst"],
            location="Austin, TX",
            country_code="us",
            max_days_old=30,
            distance_km=50,
            target_postings=100,
        )
        self._tool_calls = tool_calls
        self._skills_override = skills_override
        self._synonym_merges = synonym_merges or []
        self.intake_calls = 0
        self.plan_calls = 0
        self.fetch_calls = 0
        self.batch_calls = 0
        self.synonym_calls = 0
        self.brief_calls = 0
        self.last_intake_messages: list[Any] = []

    def with_structured_output(self, schema: type[Any], include_raw: bool = False) -> FakeStructuredRunnable:
        return FakeStructuredRunnable(self, schema)

    def bind_tools(self, tools: list[Any]) -> FakeBoundRunnable:
        return FakeBoundRunnable(self, tool_calls=self._tool_calls)

    def handle_structured(self, schema: type[Any], messages: list[Any]) -> dict[str, Any]:
        raw = AIMessage(
            content="{}",
            usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
        )
        if schema is IntakeAssessment:
            self.intake_calls += 1
            self.last_intake_messages = list(messages)
            return {"raw": raw, "parsed": self.intake_response, "parsing_error": None}
        if schema is SearchPlan:
            self.plan_calls += 1
            return {"raw": raw, "parsed": self.plan_response, "parsing_error": None}
        if schema is BatchExtraction:
            self.batch_calls += 1
            content = str(messages[-1].content)
            count = sum(1 for line in content.splitlines() if line.startswith("["))
            skills = self._skills_override or ["SQL", "Postgres", "PostgreSQL"]
            extractions = [
                PostingExtraction(i=i, rel=True, skills=list(skills))
                for i in range(count)
            ]
            return {
                "raw": raw,
                "parsed": BatchExtraction(batch_index=0, extractions=extractions),
                "parsing_error": None,
            }
        if schema is SkillSynonymMap:
            self.synonym_calls += 1
            return {
                "raw": raw,
                "parsed": SkillSynonymMap(merges=list(self._synonym_merges)),
                "parsing_error": None,
            }
        if schema is BriefNarrative:
            self.brief_calls += 1
            return {
                "raw": raw,
                "parsed": BriefNarrative(
                    summary="Grounded summary.",
                    hiring_outlook=HiringOutlook(label="Competitive", reason="Active hiring."),
                    recommendations=Recommendations(
                        suggested_title="Data Analyst",
                        salary_band="$100k-$110k",
                        top_skills_to_lead=["SQL", "PostgreSQL"],
                        ad_strategy_note="Lead with SQL and Postgres.",
                    ),
                    insights=[
                        Insight(
                            category="skills",
                            statement="SQL is in high demand.",
                            confidence="High",
                            supporting_postings_count=999,
                        )
                    ],
                ),
                "parsing_error": None,
            }
        raise AssertionError(f"Unexpected schema: {schema}")


def _fake_search_tool(postings: list[dict[str, Any]], total_count: int | None = None) -> Any:
    class _FakeTool:
        async def ainvoke(self, args: dict[str, Any]) -> dict[str, Any]:
            return {
                "count": total_count if total_count is not None else len(postings),
                "results": postings,
                "warning": None,
            }

    return _FakeTool()


async def test_clear_request_skips_clarify_single_pass() -> None:
    llm = FakeLLM()
    postings = [_make_posting(i) for i in range(20)]
    graph = create_graph(checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm)

    with patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 120)):
        result = await graph.ainvoke(
            {"raw_request": "Data Analyst, Austin TX"},
            config={"configurable": {"thread_id": "clear-1"}},
            context=Context(user_id="u1"),
        )

    assert "__interrupt__" not in result
    assert llm.intake_calls == 1
    assert llm.plan_calls == 1
    assert llm.brief_calls == 1
    assert result["brief"] is not None
    assert result["brief"].metrics.relevant_postings == 20
    # LLM returned supporting_postings_count=999, clamped to 20 (Medium)
    assert result["brief"].insights[0].supporting_postings_count == 20
    assert result["brief"].insights[0].confidence == "Medium"
    assert result["brief_markdown"]
    # Checkpoint slimming: descriptions cleared after merge_analysis
    assert all(p.description == "" for p in result["raw_postings"])
    # Telemetry populated
    assert result["node_latencies_ms"]
    assert result["brief"].run_notes.node_latencies_ms
    assert result["brief"].run_notes.estimated_cost_usd > 0


async def test_ambiguous_request_pauses_and_resumes_idempotently() -> None:
    llm = FakeLLM(
        intake=IntakeAssessment(
            role="Engineer",
            location="Texas",
            country_code="us",
            is_clear=False,
            clarifying_questions=["Which engineering discipline?", "Which city in Texas?"],
        ),
        plan=SearchPlan(
            resolved_role="Software Engineer",
            resolved_location="Austin, TX",
            title_variants=["Software Engineer"],
            location="Austin, TX",
            country_code="us",
        ),
    )
    postings = [_make_posting(i) for i in range(18)]
    graph = create_graph(checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm)
    cfg = {"configurable": {"thread_id": "ambig-1"}}

    with patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 200)):
        first = await graph.ainvoke(
            {"raw_request": "Engineer, Texas"},
            config=cfg,
            context=Context(user_id="u1"),
        )
        assert "__interrupt__" in first
        assert first["__interrupt__"][0].value["type"] == "clarify"
        assert llm.intake_calls == 1

        second = await graph.ainvoke(
            Command(resume={"role": "Software Engineer", "location": "Austin, TX"}),
            config=cfg,
            context=Context(user_id="u1"),
        )

    assert "__interrupt__" not in second
    assert llm.intake_calls == 1
    # Clarified resolved_role / resolved_location propagate into final MarketBrief
    assert second["role"] == "Software Engineer"
    assert second["location"] == "Austin, TX"
    assert second["brief"].role == "Software Engineer"
    assert second["brief"].location == "Austin, TX"


async def test_vague_answer_does_not_loop_and_records_defaults() -> None:
    llm = FakeLLM(
        intake=IntakeAssessment(
            role="Engineer",
            location="Texas",
            country_code="us",
            is_clear=False,
            clarifying_questions=["Which engineering discipline?"],
        )
    )
    postings = [_make_posting(i) for i in range(16)]
    graph = create_graph(checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm)
    cfg = {"configurable": {"thread_id": "vague-1"}}

    with patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 16)):
        first = await graph.ainvoke({"raw_request": "Engineer, Texas"}, config=cfg)
        assert "__interrupt__" in first

        second = await graph.ainvoke(
            Command(resume={"q1": "not sure", "q2": "any"}),
            config=cfg,
        )

    assert "__interrupt__" not in second
    assert llm.intake_calls == 1
    assert any("vague" in note.lower() for note in second.get("run_notes", []))
    assert second["brief"] is not None


async def test_approve_plan_pause_accepts_user_edits() -> None:
    llm = FakeLLM()
    postings = [_make_posting(i) for i in range(16)]
    graph = create_graph(checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm)
    cfg = {"configurable": {"thread_id": "approve-1"}}
    ctx = Context(user_id="u1", require_plan_approval=True)

    with patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 16)):
        first = await graph.ainvoke({"raw_request": "Data Analyst, Austin TX"}, config=cfg, context=ctx)
        assert "__interrupt__" in first
        assert first["__interrupt__"][0].value["type"] == "approve_plan"

        second = await graph.ainvoke(
            Command(resume={"title_variants": ["BI Analyst", "Data Analyst"], "max_days_old": 60}),
            config=cfg,
            context=ctx,
        )

    assert "__interrupt__" not in second
    assert second["search_plan"].title_variants == ["BI Analyst", "Data Analyst"]
    assert second["search_plan"].max_days_old == 60
    assert second["brief"] is not None


async def test_broadening_loop_capped_at_2_and_preserves_postings() -> None:
    llm = FakeLLM()
    calls = 0

    class _ProgressiveTool:
        async def ainvoke(self, args: dict[str, Any]) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            start = (calls - 1) * 2
            return {
                "count": 6,
                "results": [_make_posting(start), _make_posting(start + 1)],
                "warning": None,
            }

    graph = create_graph(checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm)
    with patch("src.agent.nodes.search_jobs", _ProgressiveTool()):
        result = await graph.ainvoke(
            {"raw_request": "Niche Analyst, Smalltown"},
            config={"configurable": {"thread_id": "broaden-1"}},
        )

    assert result["retry_count"] == 2
    assert calls == 3
    assert len(result["raw_postings"]) == 6
    assert result["brief"] is not None


async def test_concurrent_fetch_postings_via_gather() -> None:
    tool_calls = [
        {"name": "search_jobs", "args": {"what": "Data Analyst", "page": p, "country": "us"}, "id": f"p{p}"}
        for p in (1, 2, 3)
    ]
    llm = FakeLLM(tool_calls=tool_calls)
    in_flight = 0
    max_in_flight = 0

    class _SlowTool:
        async def ainvoke(self, args: dict[str, Any]) -> dict[str, Any]:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1
            page = args.get("page", 1)
            start = (page - 1) * 6
            return {
                "count": 18,
                "results": [_make_posting(start + i) for i in range(6)],
                "warning": None,
            }

    graph = create_graph(checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm)
    with patch("src.agent.nodes.search_jobs", _SlowTool()):
        result = await graph.ainvoke(
            {"raw_request": "Data Analyst, Austin TX"},
            config={"configurable": {"thread_id": "gather-1"}},
        )

    assert max_in_flight >= 2
    assert len(result["raw_postings"]) == 18


async def test_skill_synonym_map_merges_non_tech_variants() -> None:
    skills = [
        "ICU",
        "Intensive Care Unit",
        "BLS",
        "ACLS",
        "EMR",
        "EHR",
        "IV Therapy",
        "Triage",
        "Patient Assessment",
        "Medication Administration",
        "Wound Care",
        "HIPAA",
        "Phlebotomy",
        "Telemetry",
    ]
    llm = FakeLLM(
        skills_override=skills,
        synonym_merges=[SkillMerge(variant="ICU", canonical="Intensive Care Unit")],
    )
    postings = [_make_posting(i) for i in range(16)]
    graph = create_graph(checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm)

    with patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 16)):
        result = await graph.ainvoke(
            {"raw_request": "Registered Nurse, Austin TX"},
            config={"configurable": {"thread_id": "syn-1"}},
        )

    assert llm.synonym_calls == 1
    skill_map = {s.name: s.count for s in result["merged_metrics"].top_skills}
    assert "ICU" not in skill_map
    assert skill_map["Intensive Care Unit"] == 16


async def test_send_fan_out_processes_250_postings() -> None:
    llm = FakeLLM()
    postings = [_make_posting(i) for i in range(250)]
    graph = create_graph(checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm)

    with patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 1200)):
        result = await graph.ainvoke(
            {"raw_request": "Data Analyst, Austin TX"},
            config={"configurable": {"thread_id": "scale-250"}},
            context=Context(user_id="u1", max_postings_cap=250),
        )

    assert len(result["raw_postings"]) == 250
    assert llm.batch_calls == 9
    assert len(result["batch_analyses"]) == 9
    metrics = result["merged_metrics"]
    assert metrics.relevant_postings == 250
    skill_map = {s.name: s.count for s in metrics.top_skills}
    assert skill_map["PostgreSQL"] == 250
    assert skill_map["SQL"] == 250


async def test_store_persists_currency_preference_across_threads() -> None:
    store = InMemoryStore()
    checkpointer = InMemorySaver()
    postings = [_make_posting(i, currency="USD") for i in range(16)]

    llm_first = FakeLLM(
        intake=IntakeAssessment(
            role="Data Analyst",
            location="Austin, TX",
            country_code="us",
            explicit_currency_preference="INR",
            is_clear=True,
        )
    )
    graph_first = create_graph(checkpointer=checkpointer, store=store, llm_primary=llm_first)
    with patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 16)):
        r1 = await graph_first.ainvoke(
            {"raw_request": "Data Analyst in Austin, report in INR"},
            config={"configurable": {"thread_id": "thread-A"}},
            context=Context(user_id="recruiter-42"),
        )
    assert r1["currency"] == "INR"

    llm_second = FakeLLM(
        intake=IntakeAssessment(
            role="Data Analyst",
            location="Austin, TX",
            country_code="us",
            currency=None,
            explicit_currency_preference=None,
            is_clear=True,
        )
    )
    graph_second = create_graph(checkpointer=checkpointer, store=store, llm_primary=llm_second)
    with patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 16)):
        r2 = await graph_second.ainvoke(
            {"raw_request": "Data Analyst in Austin"},
            config={"configurable": {"thread_id": "thread-B"}},
            context=Context(user_id="recruiter-42"),
        )
    assert r2["currency"] == "INR"
    assert "Saved user currency preference: INR" in str(llm_second.last_intake_messages[-1].content)


async def test_stored_currency_overrides_location_implied_currency() -> None:
    store = InMemoryStore()
    checkpointer = InMemorySaver()
    await store.aput(("alex_us", "preferences"), "currency", {"currency": "USD"})
    postings = [_make_posting(i, currency="INR") for i in range(16)]
    llm = FakeLLM(
        intake=IntakeAssessment(
            role="Data Analyst",
            location="Hyderabad, India",
            country_code="in",
            currency="INR",  # implied by location, NOT explicit user request
            explicit_currency_preference=None,
            is_clear=True,
        )
    )
    graph = create_graph(checkpointer=checkpointer, store=store, llm_primary=llm)
    with patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 16)):
        result = await graph.ainvoke(
            {"raw_request": "Data Analyst in Hyderabad"},
            config={"configurable": {"thread_id": "thread-store-prio"}},
            context=Context(user_id="alex_us"),
        )
    assert result["currency"] == "USD"


async def test_web_search_fallback_runs_only_on_zero_postings() -> None:
    """web_search_fallback triggers after 2 broadening retries return 0 postings, never when >0."""
    # Case 1: 0 postings -> triggers web_search_fallback and produces Low-confidence brief
    class _ZeroFallbackLLM(FakeLLM):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.web_search_calls = 0

        def bind_tools(self, tools: list[Any]) -> Any:
            if tools and isinstance(tools[0], dict) and "google_search" in tools[0]:
                parent = self

                class _GroundedBound:
                    async def ainvoke(self, messages: list[Any]) -> AIMessage:
                        parent.web_search_calls += 1
                        return AIMessage(
                            content="Directional estimate: $90k-$130k, SQL and Python common.",
                            response_metadata={
                                "grounding_metadata": {
                                    "grounding_chunks": [
                                        {"web": {"uri": "https://example.com/salary"}}
                                    ]
                                }
                            },
                        )

                return _GroundedBound()
            return super().bind_tools(tools)

    llm_zero = _ZeroFallbackLLM(
        intake=IntakeAssessment(
            role="Quantum Ergonomist",
            location="Boise, ID",
            country_code="us",
            is_clear=True,
        )
    )
    graph_zero = create_graph(
        checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm_zero
    )
    with patch("src.agent.nodes.search_jobs", _fake_search_tool([], 0)):
        res_zero = await graph_zero.ainvoke(
            {"raw_request": "Quantum Ergonomist, Boise"},
            config={"configurable": {"thread_id": "t-web-zero"}},
        )
    assert llm_zero.web_search_calls == 1
    assert res_zero["retry_count"] == 2
    assert "example.com/salary" in res_zero["web_fallback_sources"][0]
    assert any("web fallback" in n.lower() for n in res_zero["run_notes"])
    assert all(ins.confidence == "Low" for ins in res_zero["brief"].insights)

    # Case 2: postings > 0 -> web_search_fallback is NEVER invoked
    llm_ok = _ZeroFallbackLLM(
        intake=IntakeAssessment(
            role="Data Analyst",
            location="Austin, TX",
            country_code="us",
            is_clear=True,
        )
    )
    graph_ok = create_graph(
        checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm_ok
    )
    postings = [_make_posting(i) for i in range(16)]
    with patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 16)):
        await graph_ok.ainvoke(
            {"raw_request": "Data Analyst, Austin"},
            config={"configurable": {"thread_id": "t-web-skip"}},
        )
    assert llm_ok.web_search_calls == 0


async def test_web_search_fallback_runs_when_post_filters_reduce_relevant_to_zero() -> None:
    """When fetched postings > 0 but strict post-filters leave 0 relevant, web fallback runs ONCE."""
    from src.schemas import SearchFilters

    class _PostFilterFallbackLLM(FakeLLM):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.web_search_calls = 0

        def bind_tools(self, tools: list[Any]) -> Any:
            if tools and isinstance(tools[0], dict) and "google_search" in tools[0]:
                parent = self

                class _GroundedBound:
                    async def ainvoke(self, messages: list[Any]) -> AIMessage:
                        parent.web_search_calls += 1
                        return AIMessage(
                            content="Directional INR estimate: 18L-28L, SQL and Python.",
                            response_metadata={
                                "grounding_metadata": {
                                    "grounding_chunks": [
                                        {"web": {"uri": "https://example.com/in-da"}}
                                    ]
                                }
                            },
                        )

                return _GroundedBound()
            return super().bind_tools(tools)

    llm = _PostFilterFallbackLLM(
        intake=IntakeAssessment(
            role="Senior Data Analyst",
            location="Bangalore, India",
            country_code="in",
            is_clear=True,
        )
    )
    graph = create_graph(checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm)
    postings = [
        {**_make_posting(i, currency="INR"), "exp_min_years": 1, "exp_max_years": 3}
        for i in range(2)
    ]
    with patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 2)):
        res = await graph.ainvoke(
            {
                "raw_request": "Senior Data Analyst, Bangalore",
                "filters": SearchFilters(min_experience_years=15, max_experience_years=20),
            },
            config={"configurable": {"thread_id": "t-web-post-filter"}},
        )
    assert llm.web_search_calls == 1
    assert res["web_fallback_ran"] is True
    assert res["merged_metrics"].relevant_postings == 0
    assert "example.com/in-da" in res["web_fallback_sources"][0]
    assert all(ins.confidence == "Low" for ins in res["brief"].insights)


async def test_route_after_merge_broadens_when_relevant_below_threshold() -> None:
    """When fetched >= 15 but relevant < 15, route_after_merge loops through broaden_search up to 2x."""

    class _SparseRelevantLLM(FakeLLM):
        def with_structured_output(self, schema: type[Any], include_raw: bool = False) -> Any:
            if schema is BatchExtraction:
                parent = self

                class _BatchRunner:
                    async def ainvoke(self, messages: list[Any]) -> dict[str, Any]:
                        parent.batch_calls += 1
                        text = str(messages[-1].content)
                        count = sum(1 for line in text.splitlines() if line.startswith("["))
                        extractions = [
                            PostingExtraction(
                                i=i,
                                rel=(i < 6),
                                relevance_score=3 if i < 6 else 1,
                                skills=["Python"] if i < 6 else [],
                            )
                            for i in range(count)
                        ]
                        return {
                            "raw": AIMessage(content="ok"),
                            "parsed": BatchExtraction(batch_index=0, extractions=extractions),
                            "parsing_error": None,
                        }

                return _BatchRunner()
            return super().with_structured_output(schema, include_raw=include_raw)

    llm = _SparseRelevantLLM(
        intake=IntakeAssessment(
            role="Data Analyst",
            location="Bangalore",
            country_code="in",
            is_clear=True,
        )
    )
    graph = create_graph(checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm)
    postings = [_make_posting(i, currency="INR") for i in range(18)]
    with patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 18)):
        res = await graph.ainvoke(
            {"raw_request": "Data Analyst, Bangalore"},
            config={"configurable": {"thread_id": "t-merge-broaden"}},
        )
    assert res["retry_count"] == 2
    assert res["merged_metrics"].relevant_postings == 6
    # Latest batch_index wins — SQL/Python must not be triple-counted across retries.
    assert res["merged_metrics"].top_skills[0].count == 6


async def test_comp_only_web_benchmark_runs_when_zero_salaries_disclosed() -> None:
    """When relevant_postings > 0 but disclosed_count == 0, gather external pay benchmark once."""
    class _CompBenchLLM(FakeLLM):
        async def ainvoke(self, messages: Any, *args: Any, **kwargs: Any) -> AIMessage:
            return AIMessage(
                content="Glassdoor and AmbitionBox report INR 600,000 to INR 1,200,000 annually for Data Analysts in Bangalore."
            )

    postings = [
        {**_make_posting(i, currency="INR"), "salary_min": None, "salary_max": None}
        for i in range(16)
    ]
    llm = _CompBenchLLM(
        intake=IntakeAssessment(
            role="Data Analyst",
            location="Bangalore",
            country_code="in",
            is_clear=True,
        )
    )
    graph = create_graph(checkpointer=InMemorySaver(), store=InMemoryStore(), llm_primary=llm)
    web_mock = AsyncMock(
        return_value=(
            "- Glassdoor: Data Analyst in Bangalore earns INR 600,000 - INR 1,200,000/yr.",
            ["https://www.glassdoor.co.in/Salaries/bangalore-data-analyst", "https://www.ambitionbox.com/profile/data-analyst-salary"],
            None,
        )
    )
    with (
        patch("src.agent.nodes.search_jobs", _fake_search_tool(postings, 16)),
        patch("src.agent.nodes.fetch_serpapi_web_search", web_mock),
    ):
        res = await graph.ainvoke(
            {"raw_request": "Data Analyst, Bangalore"},
            config={"configurable": {"thread_id": "t-comp-bench"}},
        )

    comp = res["brief"].metrics.compensation
    assert comp.disclosed_count == 0
    assert "600,000" in comp.external_benchmark_summary
    assert len(comp.external_benchmark_sources) == 2
    assert "External Pay Reference (Directional)" in res["brief_markdown"]
    web_mock.assert_awaited_once()
