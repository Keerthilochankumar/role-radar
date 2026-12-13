"""Tests for SearchFilters validation, dynamic experience years, and deterministic filtering."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from src.agent.graph import create_default_llms
from src.agent.metrics import compute_market_metrics, employment_type_matches, experience_matches
from src.api.server import create_app
from src.config import Settings
from src.schemas import BatchExtraction, JobPosting, PostingExtraction, SearchFilters


class TestSearchFiltersValidation:
    def test_valid_dynamic_experience_ranges(self) -> None:
        assert SearchFilters(min_experience_years=1, max_experience_years=4).active_summary() == {
            "experience": "1–4 yrs",
        }
        assert SearchFilters(min_experience_years=5, max_experience_years=None).active_summary() == {
            "experience": "5+ yrs",
        }
        assert SearchFilters(min_experience_years=5, max_experience_years=5).active_summary() == {
            "experience": "Exact 5 yrs",
        }
        assert SearchFilters(min_experience_years=1, max_experience_years=10).active_summary() == {
            "experience": "1–10 yrs",
        }

    def test_rejects_min_exp_greater_than_max_exp(self) -> None:
        with pytest.raises(ValidationError, match="min_experience_years"):
            SearchFilters(min_experience_years=8, max_experience_years=3)

    def test_rejects_out_of_bounds_experience_years(self) -> None:
        with pytest.raises(ValidationError):
            SearchFilters(min_experience_years=-1)
        with pytest.raises(ValidationError):
            SearchFilters(max_experience_years=31)

    def test_rejects_salary_min_greater_than_max(self) -> None:
        with pytest.raises(ValidationError, match="salary_min"):
            SearchFilters(salary_min=150_000, salary_max=100_000)

    def test_rejects_invalid_currency(self) -> None:
        with pytest.raises(ValidationError, match="Unsupported currency"):
            SearchFilters(currency="ZZZ")

    def test_rejects_invalid_days(self) -> None:
        with pytest.raises(ValidationError):
            SearchFilters(max_days_old=0)
        with pytest.raises(ValidationError):
            SearchFilters(max_days_old=91)


class TestExperienceMatches:
    def test_1_to_4_range(self) -> None:
        assert experience_matches(2, 4, 1, 4) is True
        assert experience_matches(5, None, 1, 4) is False

    def test_5_plus_open_range(self) -> None:
        assert experience_matches(5, None, 5, None) is True
        assert experience_matches(4, 7, 5, None) is True
        assert experience_matches(1, 4, 5, None) is False

    def test_exact_5_years(self) -> None:
        assert experience_matches(3, 6, 5, 5) is True
        assert experience_matches(5, 5, 5, 5) is True
        assert experience_matches(1, 4, 5, 5) is False
        assert experience_matches(7, 10, 5, 5) is False

    def test_1_to_10_range(self) -> None:
        assert experience_matches(2, 5, 1, 10) is True
        assert experience_matches(5, None, 1, 10) is True
        assert experience_matches(12, None, 1, 10) is False

    def test_unspecified_returns_none(self) -> None:
        assert experience_matches(None, None, 1, 4) is None


class TestEmploymentTypeMatches:
    def test_matches_and_unknown(self) -> None:
        assert employment_type_matches("Full-time", "full_time") is True
        assert employment_type_matches("Contractor", "full_time") is False
        assert employment_type_matches("Contractor", "contract") is True
        assert employment_type_matches("Part-time", "part_time") is True
        assert employment_type_matches("Internship", "internship") is True
        assert employment_type_matches("", "full_time") is None


class TestMetricsWithFilters:
    def test_company_type_exp_salary_and_breakdown(self) -> None:
        now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        postings = [
            JobPosting(
                id="p1",
                title="SWE",
                company="ProdCo",
                created=now,
                salary_min=1_200_000,
                salary_max=1_400_000,
                currency="INR",
                schedule_type="Full-time",
                exp_min_years=2,
                exp_max_years=4,
            ),
            JobPosting(
                id="p2",
                title="Senior SWE",
                company="ProdCo2",
                created=now,
                salary_min=2_500_000,
                salary_max=3_000_000,
                currency="INR",
                schedule_type="Full-time",
                exp_min_years=6,
                exp_max_years=9,
            ),
            JobPosting(
                id="p3",
                title="SWE",
                company="ServiceCo",
                created=now,
                salary_min=900_000,
                salary_max=1_100_000,
                currency="INR",
                schedule_type="Contractor",
            ),
        ]
        batches = [
            BatchExtraction(
                batch_index=0,
                extractions=[
                    PostingExtraction(i=0, rel=True, skills=["Python"], company_type="product"),
                    PostingExtraction(i=1, rel=True, skills=["Python"], company_type="product"),
                    PostingExtraction(i=2, rel=True, skills=["Java"], company_type="service"),
                ],
            )
        ]
        filters = SearchFilters(
            company_type="product",
            employment_type="full_time",
            min_experience_years=1,
            max_experience_years=4,
        )
        m = compute_market_metrics(
            postings, batches, indexed_market_count=3, target_currency="INR", filters=filters
        )
        assert m.pre_filter_relevant_count == 3
        assert m.relevant_postings == 1
        assert {c.name: c.count for c in m.company_type_breakdown} == {"product": 1}
        assert m.active_filters["company_type"] == "product"
        assert m.active_filters["experience"] == "1–4 yrs"
        assert m.compensation.median == 1_300_000.0
        assert float(m.compensation.median).is_integer()


@pytest.mark.asyncio
async def test_api_rejects_invalid_filters_with_422() -> None:
    app = create_app(graph=object())
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
            res = await client.post(
                "/runs",
                json={
                    "query": "Software Engineer, Bangalore",
                    "filters": {"min_experience_years": 8, "max_experience_years": 3},
                },
            )
            assert res.status_code == 422

            res_sal = await client.post(
                "/runs",
                json={
                    "query": "Software Engineer, Bangalore",
                    "filters": {"salary_min": 500_000, "salary_max": 200_000},
                },
            )
            assert res_sal.status_code == 422


def test_create_default_llms_applies_per_node_temperatures() -> None:
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        google_api_key="dummy-key-for-init",
        primary_model="gemini-2.5-pro",
        narrative_model="gemini-2.5-pro",
        fallback_model="gemini-2.5-pro",
        analytical_temperature=0.0,
        fallback_temperature=0.1,
        narrative_temperature=0.2,
    )
    primary, fallback, narrative, web_fb = create_default_llms(cfg)
    assert primary.temperature == 0.0
    assert fallback.temperature == 0.0
    assert narrative.temperature == 0.2
    assert web_fb.temperature == 0.1


def test_default_3tier_models_and_flash_lite_pricing() -> None:
    from src.agent.llm import estimate_cost_usd

    cfg = Settings(_env_file=None, google_api_key="dummy-key-for-init")  # type: ignore[call-arg]
    primary, fallback, narrative, _web = create_default_llms(cfg)
    assert primary.model == "gemini-3.5-flash-lite"
    assert narrative.model == "gemini-2.5-flash"
    assert fallback.model == "gemini-2.5-flash"
    lite_cost = estimate_cost_usd({"input_tokens": 10_000, "output_tokens": 1_000}, model="gemini-3.5-flash-lite")
    flash_cost = estimate_cost_usd({"input_tokens": 10_000, "output_tokens": 1_000}, model="gemini-2.5-flash")
    assert lite_cost < flash_cost


class TestProgressiveFilterRelaxation:
    def test_widens_max_days_old_first_when_date_window_is_bottleneck(self) -> None:
        from datetime import timedelta

        from src.agent.render import render_brief_markdown
        from src.schemas import MarketBrief

        now = datetime.now(UTC)
        postings = [
            JobPosting(
                id=f"d{i}",
                title="Data Analyst",
                company=f"Co{i}",
                created=(now - timedelta(days=2 if i == 0 else 20)).isoformat().replace("+00:00", "Z"),
                currency="INR",
            )
            for i in range(6)
        ]
        batches = [
            BatchExtraction(
                batch_index=0,
                extractions=[PostingExtraction(i=i, rel=True, skills=["SQL"]) for i in range(6)],
            )
        ]
        filters = SearchFilters(max_days_old=7)
        m = compute_market_metrics(
            postings, batches, indexed_market_count=6, target_currency="INR", filters=filters
        )
        assert m.filter_relaxation is not None
        assert m.filter_relaxation.strict_match_count == 1
        assert m.filter_relaxation.expanded_match_count == 6
        assert m.filter_relaxation.relaxed_keys == {"max_days_old": "7d → 30d"}
        assert m.relevant_postings == 6

        md = render_brief_markdown(
            MarketBrief(role="Data Analyst", location="Bangalore", country_code="in", metrics=m)
        )
        assert "Narrow Filter Fallback Applied" in md
        assert "Posted Within: 7 days → 30 days" in md

    def test_cascades_company_type_and_employment_type_like_bangalore_run(self) -> None:
        now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        postings: list[JobPosting] = []
        extractions: list[PostingExtraction] = []
        # 1 strict match: product + contract
        postings.append(
            JobPosting(id="p0", title="Sr Data Analyst", company="Euromonitor", created=now, currency="INR", schedule_type="Contractor")
        )
        extractions.append(PostingExtraction(i=0, rel=True, skills=["SQL"], company_type="product"))
        # 1 more product, full-time (disclosed salary)
        postings.append(
            JobPosting(id="p1", title="Sr Data Analyst", company="Euromonitor", created=now, currency="INR", schedule_type="Full-time", salary_min=700_000, salary_max=1_500_000)
        )
        extractions.append(PostingExtraction(i=1, rel=True, skills=["Power BI"], company_type="product"))
        # 8 service/enterprise full-time postings
        for i in range(2, 10):
            postings.append(
                JobPosting(id=f"p{i}", title="Sr Data Analyst", company=f"Emp{i}", created=now, currency="INR", schedule_type="Full-time")
            )
            extractions.append(PostingExtraction(i=i, rel=True, skills=["SQL"], company_type="enterprise"))

        filters = SearchFilters(
            company_type="product",
            employment_type="contract",
            work_mode="hybrid",
            max_days_old=7,
        )
        m = compute_market_metrics(
            postings,
            [BatchExtraction(batch_index=0, extractions=extractions)],
            indexed_market_count=10,
            target_currency="INR",
            filters=filters,
        )
        assert m.filter_relaxation is not None
        assert m.filter_relaxation.strict_match_count == 1
        assert m.filter_relaxation.expanded_match_count >= 5
        assert "company_type" in m.filter_relaxation.relaxed_keys
        assert "employment_type" in m.filter_relaxation.relaxed_keys
        assert sum(c.count for c in m.company_type_breakdown) == m.relevant_postings

    def test_does_not_relax_when_strict_match_already_healthy(self) -> None:
        now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        postings = [
            JobPosting(id=f"h{i}", title="Data Analyst", company=f"Co{i}", created=now, currency="INR")
            for i in range(6)
        ]
        batches = [
            BatchExtraction(
                batch_index=0,
                extractions=[PostingExtraction(i=i, rel=True, skills=["SQL"], company_type="product") for i in range(6)],
            )
        ]
        m = compute_market_metrics(
            postings,
            batches,
            indexed_market_count=6,
            target_currency="INR",
            filters=SearchFilters(company_type="product"),
        )
        assert m.filter_relaxation is None
        assert m.relevant_postings == 6


def test_posting_snippet_jumps_past_boilerplate_to_qualifications() -> None:
    from src.agent.nodes import _posting_snippet

    intro = "Welcome to Acme Global Digital Hub. " * 30  # > 900 chars of boilerplate
    quals = "Qualifications: Hands-on SAP S/4HANA, MM customizing, ABAP, and SQL experience."
    posting = JobPosting(id="b1", title="SAP Consultant", company="Acme", description=f"{intro}{quals}")
    snippet = _posting_snippet(posting, limit=1600)
    assert "Welcome to Acme" in snippet
    assert "Qualifications:" in snippet
    assert "SAP S/4HANA" in snippet
    assert "ABAP" in snippet


@pytest.mark.asyncio
async def test_fetch_postings_uses_6h_store_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from langgraph.store.memory import InMemoryStore

    from src.agent import nodes as nodes_mod
    from src.agent.nodes import make_nodes
    from src.schemas import SearchPlan

    calls = 0

    class _FakeTool:
        async def ainvoke(self, args: dict[str, object]) -> dict[str, object]:
            nonlocal calls
            calls += 1
            return {
                "count": 1,
                "results": [
                    JobPosting(id="c1", title="Data Analyst", company="Acme", location="Austin").model_dump()
                ],
                "warning": None,
            }

    monkeypatch.setattr(nodes_mod, "search_jobs", _FakeTool())
    store = InMemoryStore()
    runtime = SimpleNamespace(store=store, context=SimpleNamespace(max_postings_cap=20))
    node_map = make_nodes(llm_primary=None)
    state = {
        "role": "Data Analyst",
        "location": "Austin",
        "country_code": "us",
        "search_plan": SearchPlan(
            resolved_role="Data Analyst",
            resolved_location="Austin",
            title_variants=["Data Analyst"],
            location="Austin",
            country_code="us",
            max_days_old=30,
        ),
        "filters": SearchFilters(),
    }

    first = await node_map["fetch_postings"](state, runtime)
    second = await node_map["fetch_postings"](state, runtime)
    assert calls == 1
    assert len(first["raw_postings"]) == 1
    assert len(second["raw_postings"]) == 1
    assert any("cached" in n.lower() for n in second["run_notes"])
