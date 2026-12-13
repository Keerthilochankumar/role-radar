"""Generate sample Talent Market Scout outputs (offline --mock or live mode)."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from src.agent.metrics import audit_prose_numbers, compute_market_metrics, verify_brief_grounding
from src.agent.render import render_brief_markdown
from src.schemas import (
    BatchExtraction,
    BriefNarrative,
    BriefRunNotes,
    HiringOutlook,
    Insight,
    JobPosting,
    MarketBrief,
    PostingExtraction,
    Recommendations,
)


def _mock_data_analyst_bangalore() -> tuple[MarketBrief, dict[str, Any]]:
    now = datetime.now(UTC)
    postings: list[JobPosting] = []
    extractions: list[PostingExtraction] = []

    companies = [
        "Flipkart",
        "Swiggy",
        "Razorpay",
        "Amazon",
        "Meesho",
        "PhonePe",
        "Cred",
        "Infosys",
    ]
    salaries = [
        (1_200_000, 1_800_000, False),
        (1_400_000, 2_000_000, False),
        (900_000, 1_400_000, False),
        (1_600_000, 2_400_000, False),
        (1_100_000, 1_500_000, False),
        (1_800_000, 2_200_000, False),
        (1_300_000, 1_700_000, True),  # predicted -> excluded
        (None, None, False),
    ]
    skill_sets = [
        ["SQL", "Python", "Power BI", "Excel"],
        ["SQL", "Tableau", "Python", "BigQuery"],
        ["SQL", "Python", "dbt", "Snowflake"],
        ["SQL", "Excel", "Power BI", "Looker"],
        ["SQL", "Python", "Tableau", "Pandas"],
    ]

    for i in range(24):
        smin, smax, predicted = salaries[i % len(salaries)]
        created = (now - timedelta(days=i % 20)).isoformat()
        postings.append(
            JobPosting(
                id=f"in-da-{i + 1}",
                title="Senior Data Analyst" if i % 3 == 0 else "Data Analyst",
                company=companies[i % len(companies)],
                location="Bangalore, Karnataka",
                country_code="in",
                description="Analyze product and growth metrics using SQL, Python, and BI tools.",
                created=created,
                redirect_url=f"https://example.com/jobs/in-da-{i + 1}",
                salary_min=smin,
                salary_max=smax,
                salary_is_predicted=predicted,
                currency="INR",
            )
        )
        extractions.append(
            PostingExtraction(i=i, rel=True, skills=skill_sets[i % len(skill_sets)])
        )

    metrics = compute_market_metrics(
        postings=postings,
        batch_analyses=[BatchExtraction(batch_index=0, extractions=extractions)],
        indexed_market_count=342,
        target_currency="INR",
        batch_size=30,
    )
    comp = metrics.compensation
    narrative = BriefNarrative(
        summary=(
            f"Sampled {metrics.relevant_postings} relevant Data Analyst postings in Bangalore "
            f"out of {metrics.indexed_market_count} indexed roles across "
            f"{metrics.unique_employers} active employers. "
            f"SQL leads demand ({metrics.top_skills[0].pct:.1f}% of postings), "
            f"while {comp.disclosure_rate_pct:.1f}% of postings disclosed non-predicted pay."
        ),
        hiring_outlook=HiringOutlook(
            label="Competitive",
            reason=(
                f"{metrics.freshness_7d_pct:.1f}% of sampled roles were posted in the last "
                f"7 days across {metrics.unique_employers} employers."
            ),
        ),
        recommendations=Recommendations(
            suggested_title="Data Analyst (SQL & Python)",
            salary_band=f"INR {comp.p25:,.0f} – {comp.p75:,.0f} annual"
            if comp.p25 is not None and comp.p75 is not None
            else "Insufficient disclosed salary data",
            top_skills_to_lead=[s.name for s in metrics.top_skills[:4]],
            ad_strategy_note=(
                "Lead with concrete analytics stack (SQL, Python, BI) and publish a transparent "
                "salary band to stand out among employers withholding pay."
            ),
        ),
        insights=[
            Insight(
                category="Skills",
                statement=f"{metrics.top_skills[0].name} appears in {metrics.top_skills[0].count} of {metrics.relevant_postings} postings.",
                supporting_postings_count=metrics.top_skills[0].count,
            ),
            Insight(
                category="Compensation",
                statement=(
                    f"Median disclosed annual pay is INR {comp.median:,.0f} "
                    f"(from {comp.disclosed_count} disclosed postings; "
                    f"{comp.predicted_excluded_count} predicted estimates excluded)."
                )
                if comp.median is not None
                else "Insufficient disclosed salary data.",
                supporting_postings_count=comp.disclosed_count,
            ),
            Insight(
                category="Demand",
                statement=(
                    f"{metrics.posted_last_7d} of {metrics.relevant_postings} sampled postings "
                    "were listed in the last 7 days."
                ),
                supporting_postings_count=metrics.posted_last_7d,
            ),
        ],
    )
    mock_latencies = {
        "intake_request": 120.4,
        "plan_search": 95.2,
        "fetch_postings": 210.8,
        "analyze_batch": 145.6,
        "merge_analysis": 8.3,
        "write_brief": 180.1,
    }
    brief = MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        country_code="in",
        generated_at=now.isoformat(),
        summary=narrative.summary,
        hiring_outlook=narrative.hiring_outlook,
        recommendations=narrative.recommendations,
        insights=narrative.insights,
        run_notes=BriefRunNotes(
            indexed_market_count=metrics.indexed_market_count,
            total_fetched=metrics.total_fetched,
            postings_analyzed=metrics.relevant_postings,
            retries_used=0,
            predicted_salaries_excluded=comp.predicted_excluded_count,
            assumptions=list(metrics.assumptions),
            warnings=["Generated in --mock mode using offline fixtures."],
            token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            node_latencies_ms=mock_latencies,
            estimated_cost_usd=0.0,
        ),
    )
    verified = verify_brief_grounding(brief, metrics)
    audit_warnings = audit_prose_numbers(verified, metrics)
    if audit_warnings:
        verified = verified.model_copy(
            update={
                "run_notes": verified.run_notes.model_copy(
                    update={"warnings": [*verified.run_notes.warnings, *audit_warnings]}
                )
            }
        )
    run_log = {
        "mode": "mock",
        "scenario": "clear_data_analyst_bangalore",
        "retry_count": 0,
        "indexed_market_count": metrics.indexed_market_count,
        "fetched_count": metrics.total_fetched,
        "relevant_count": metrics.relevant_postings,
        "node_latencies_ms": mock_latencies,
        "estimated_cost_usd": 0.0,
        "warnings": list(verified.run_notes.warnings),
    }
    return verified, run_log


def _mock_engineer_texas() -> tuple[MarketBrief, dict[str, Any]]:
    now = datetime.now(UTC)
    postings: list[JobPosting] = []
    extractions: list[PostingExtraction] = []
    companies = ["Tesla", "Dell", "Oracle", "Indeed", "Cloudflare", "Atlassian"]
    salaries = [
        (125_000, 155_000, False),
        (135_000, 170_000, False),
        (140_000, 180_000, False),
        (120_000, 145_000, True),  # predicted -> excluded
        (None, None, False),
    ]
    skill_sets = [
        ["Python", "AWS", "PostgreSQL", "Docker"],
        ["Python", "Kubernetes", "Terraform", "CI/CD"],
        ["Go", "AWS", "PostgreSQL", "REST APIs"],
    ]

    for i in range(18):
        smin, smax, predicted = salaries[i % len(salaries)]
        created = (now - timedelta(days=i % 14)).isoformat()
        postings.append(
            JobPosting(
                id=f"us-tx-{i + 1}",
                title="Senior Backend Software Engineer",
                company=companies[i % len(companies)],
                location="Austin, Texas",
                country_code="us",
                description="Build distributed backend services on AWS with Python or Go.",
                created=created,
                redirect_url=f"https://example.com/jobs/us-tx-{i + 1}",
                salary_min=smin,
                salary_max=smax,
                salary_is_predicted=predicted,
                currency="USD",
            )
        )
        extractions.append(
            PostingExtraction(i=i, rel=True, skills=skill_sets[i % len(skill_sets)])
        )

    metrics = compute_market_metrics(
        postings=postings,
        batch_analyses=[BatchExtraction(batch_index=0, extractions=extractions)],
        indexed_market_count=195,
        target_currency="USD",
        batch_size=30,
    )
    comp = metrics.compensation
    questions_asked = [
        "Which engineering discipline or role (e.g., Backend, Frontend, Data, Mechanical)?",
        "Which city or metro in Texas should I focus on (e.g., Austin, Dallas, Houston)?",
    ]
    answers_given: dict[str, str] = {
        "role": "Senior Backend Software Engineer",
        "location": "Austin, Texas",
    }
    qa: dict[str, Any] = {
        "original_request": "engineer in texas",
        "questions_asked": questions_asked,
        "answers_given": answers_given,
    }
    narrative = BriefNarrative(
        summary=(
            f"After clarifying the ambiguous request to focus on Senior Backend Software Engineers "
            f"in Austin, Texas, {metrics.relevant_postings} relevant postings were analyzed "
            f"across {metrics.unique_employers} employers."
        ),
        hiring_outlook=HiringOutlook(
            label="Hard to fill",
            reason=(
                f"High recency ({metrics.freshness_7d_pct:.1f}% posted within 7 days) and "
                "strong competition among major Austin tech employers."
            ),
        ),
        recommendations=Recommendations(
            suggested_title="Senior Backend Engineer (Python/AWS)",
            salary_band=f"USD {comp.p25:,.0f} – {comp.p75:,.0f} annual"
            if comp.p25 is not None and comp.p75 is not None
            else "Insufficient disclosed salary data",
            top_skills_to_lead=[s.name for s in metrics.top_skills[:4]],
            ad_strategy_note=(
                "Highlight remote/hybrid flexibility and publish the target base band upfront."
            ),
        ),
        insights=[
            Insight(
                category="Skills",
                statement=f"{metrics.top_skills[0].name} appears in {metrics.top_skills[0].count} of {metrics.relevant_postings} postings.",
                supporting_postings_count=metrics.top_skills[0].count,
            ),
            Insight(
                category="Compensation",
                statement=(
                    f"Median disclosed annual pay is USD {comp.median:,.0f} "
                    f"({comp.disclosed_count} disclosed; {comp.predicted_excluded_count} predicted excluded)."
                )
                if comp.median is not None
                else "Insufficient disclosed salary data.",
                supporting_postings_count=comp.disclosed_count,
            ),
        ],
    )
    mock_latencies = {
        "intake_request": 118.2,
        "plan_search": 91.5,
        "fetch_postings": 198.4,
        "analyze_batch": 132.0,
        "merge_analysis": 7.1,
        "write_brief": 171.9,
    }
    brief = MarketBrief(
        role="Senior Backend Software Engineer",
        location="Austin, Texas",
        country_code="us",
        generated_at=now.isoformat(),
        summary=narrative.summary,
        hiring_outlook=narrative.hiring_outlook,
        recommendations=narrative.recommendations,
        insights=narrative.insights,
        run_notes=BriefRunNotes(
            questions_asked=questions_asked,
            answers_given=[f"{k}: {v}" for k, v in answers_given.items()],
            indexed_market_count=metrics.indexed_market_count,
            total_fetched=metrics.total_fetched,
            postings_analyzed=metrics.relevant_postings,
            retries_used=0,
            predicted_salaries_excluded=comp.predicted_excluded_count,
            assumptions=list(metrics.assumptions),
            warnings=["Generated in --mock mode using offline fixtures."],
            token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            node_latencies_ms=mock_latencies,
            estimated_cost_usd=0.0,
        ),
    )
    verified = verify_brief_grounding(brief, metrics)
    audit_warnings = audit_prose_numbers(verified, metrics)
    if audit_warnings:
        verified = verified.model_copy(
            update={
                "run_notes": verified.run_notes.model_copy(
                    update={"warnings": [*verified.run_notes.warnings, *audit_warnings]}
                )
            }
        )
    return verified, qa


def _write_dir(path: Path, brief: MarketBrief, extra_name: str, extra_data: dict[str, Any]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (path / "brief.md").write_text(render_brief_markdown(brief), encoding="utf-8")
    (path / extra_name).write_text(json.dumps(extra_data, indent=2), encoding="utf-8")


async def _run_live(samples_root: Path, only: str = "all") -> None:
    import shutil

    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.store.memory import InMemoryStore
    from langgraph.types import Command

    from src.agent.graph import create_graph
    from src.agent.llm import create_default_llms
    from src.agent.state import Context
    from src.config import Settings, get_settings

    # Use new 3-tier defaults (gemini-3.5-flash-lite + gemini-2.5-flash) while loading keys from .env.
    base_cfg = get_settings()
    live_cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        google_api_key=base_cfg.google_api_key,
        serpapi_api_key=base_cfg.serpapi_api_key,
        serpapi_max_pages=2,
    )
    primary, fallback, narrative, web_fb = create_default_llms(live_cfg)
    graph = create_graph(
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
        llm_primary=primary,
        llm_fallback=fallback,
        llm_narrative=narrative,
        llm_web_fallback=web_fb,
    )
    ctx = Context(user_id="samples", max_postings_cap=60)

    def _reset_dir(d: Path) -> Path:
        if d.exists():
            shutil.rmtree(d)
        return d

    # 1. Clear scenario (full compiled StateGraph end-to-end)
    if only in {"all", "clear"}:
        clear_dir = _reset_dir(samples_root / "clear_data_analyst_bangalore")
        res1 = await graph.ainvoke(
            {"raw_request": "Data Analyst in Bangalore, India"},
            config={"configurable": {"thread_id": "sample-clear"}},
            context=ctx,
        )
        if res1.get("brief") is not None:
            _write_dir(
                clear_dir,
                res1["brief"],
                "run_log.json",
                {
                    "mode": "live",
                    "raw_request": "Data Analyst in Bangalore, India",
                    "retry_count": res1.get("retry_count", 0),
                    "indexed_market_count": res1.get("indexed_market_count", 0),
                    "fetched_count": len(res1.get("raw_postings") or []),
                    "run_notes": res1.get("run_notes") or [],
                },
            )

    # 2. Ambiguous scenario (full compiled StateGraph with interrupt() + Command(resume=...))
    if only in {"all", "ambiguous"}:
        ambig_dir = _reset_dir(samples_root / "ambiguous_engineer_texas")
        cfg2 = {"configurable": {"thread_id": "sample-ambiguous"}}
        res2 = await graph.ainvoke({"raw_request": "engineer in texas"}, config=cfg2, context=ctx)
        qa: dict[str, Any] = {"original_request": "engineer in texas", "questions_asked": []}
        if res2.get("__interrupt__"):
            payload = getattr(res2["__interrupt__"][0], "value", {})
            qa["questions_asked"] = payload.get("questions", []) if isinstance(payload, dict) else []
            qa["answers_given"] = {
                "role": "Senior Backend Software Engineer",
                "location": "Austin, Texas",
            }
            res2 = await graph.ainvoke(Command(resume=qa["answers_given"]), config=cfg2, context=ctx)
        if res2.get("brief") is not None:
            _write_dir(
                ambig_dir,
                res2["brief"],
                "clarification_qa.json",
                {
                    **qa,
                    "mode": "live",
                    "retry_count": res2.get("retry_count", 0),
                    "indexed_market_count": res2.get("indexed_market_count", 0),
                    "fetched_count": len(res2.get("raw_postings") or []),
                },
            )

    # 3. Niche sparse scenario (demonstrates bounded broaden_search retry loop)
    if only in {"all", "niche"}:
        niche_dir = _reset_dir(samples_root / "niche_k8s_boise")
        res3 = await graph.ainvoke(
            {"raw_request": "Kubernetes Platform Engineer in Boise, Idaho"},
            config={"configurable": {"thread_id": "sample-niche"}},
            context=ctx,
        )
        if res3.get("brief") is not None:
            _write_dir(
                niche_dir,
                res3["brief"],
                "run_log.json",
                {
                    "mode": "live",
                    "raw_request": "Kubernetes Platform Engineer in Boise, Idaho",
                    "retry_count": res3.get("retry_count", 0),
                    "indexed_market_count": res3.get("indexed_market_count", 0),
                    "fetched_count": len(res3.get("raw_postings") or []),
                    "run_notes": res3.get("run_notes") or [],
                },
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample Talent Market Scout briefs.")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic offline fixtures instead of calling live Gemini/SerpApi APIs.",
    )
    parser.add_argument(
        "--only",
        choices=["all", "clear", "ambiguous", "niche"],
        default="all",
        help="Which live sample(s) to regenerate.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("samples"),
        help="Root directory for generated sample folders.",
    )
    args = parser.parse_args()

    if args.mock:
        brief1, log1 = _mock_data_analyst_bangalore()
        _write_dir(args.out_root / "clear_data_analyst_bangalore", brief1, "run_log.json", log1)
        brief2, qa2 = _mock_engineer_texas()
        _write_dir(
            args.out_root / "ambiguous_engineer_texas", brief2, "clarification_qa.json", qa2
        )
        print(f"Generated mock samples under {args.out_root}/")
    else:
        asyncio.run(_run_live(args.out_root, only=args.only))
        print(f"Generated live sample(s) ({args.only}) under {args.out_root}/")


if __name__ == "__main__":
    main()
