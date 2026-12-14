"""Unit tests for deterministic market metrics and grounding verification."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from src.agent.metrics import (
    FX_RATES_TO_USD,
    audit_prose_numbers,
    canonicalize_skill,
    compute_confidence,
    compute_market_metrics,
    convert_currency,
    filter_outliers_iqr,
    normalize_salary_annual,
    verify_brief_grounding,
)
from src.schemas import (
    BatchExtraction,
    BriefRunNotes,
    Insight,
    JobPosting,
    MarketBrief,
    PostingExtraction,
)


def _iso_days_ago(days: int) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).isoformat().replace("+00:00", "Z")


class TestCurrencyConversion:
    def test_same_currency_noop(self) -> None:
        assert convert_currency(100_000.0, "USD", "USD") == 100_000.0
        assert convert_currency(1_200_000.0, "inr", "INR") == 1_200_000.0

    def test_inr_to_usd(self) -> None:
        result = convert_currency(1_000_000.0, "INR", "USD")
        expected = 1_000_000.0 * FX_RATES_TO_USD["INR"] / FX_RATES_TO_USD["USD"]
        assert result == pytest.approx(expected)

    def test_usd_to_inr(self) -> None:
        result = convert_currency(12_000.0, "USD", "INR")
        expected = 12_000.0 * FX_RATES_TO_USD["USD"] / FX_RATES_TO_USD["INR"]
        assert result == pytest.approx(expected)

    def test_round_trip(self) -> None:
        inr = 1_500_000.0
        usd = convert_currency(inr, "INR", "USD")
        assert convert_currency(usd, "USD", "INR") == pytest.approx(inr)


class TestNormalizeSalaryAnnual:
    def test_usd_hourly(self) -> None:
        annual, note = normalize_salary_annual(50.0, "USD")
        assert annual == pytest.approx(50.0 * 2080.0)
        assert note is not None and "hourly" in note.lower()

    def test_usd_daily(self) -> None:
        annual, note = normalize_salary_annual(600.0, "USD")
        assert annual == pytest.approx(600.0 * 260.0)
        assert note is not None and "daily" in note.lower()

    def test_usd_monthly(self) -> None:
        annual, note = normalize_salary_annual(8_000.0, "USD")
        assert annual == pytest.approx(8_000.0 * 12.0)
        assert note is not None and "monthly" in note.lower()

    def test_usd_annual(self) -> None:
        annual, note = normalize_salary_annual(120_000.0, "USD")
        assert annual == pytest.approx(120_000.0)
        assert note is None

    def test_inr_hourly(self) -> None:
        # INR threshold: hourly <= 2,500
        annual, note = normalize_salary_annual(500.0, "INR")
        assert annual == pytest.approx(500.0 * 2080.0)
        assert note is not None and "hourly" in note.lower()

    def test_inr_daily(self) -> None:
        # INR threshold: daily in (2,500, 8,000]
        annual, note = normalize_salary_annual(5_000.0, "INR")
        assert annual == pytest.approx(5_000.0 * 260.0)
        assert note is not None and "daily" in note.lower()

    def test_inr_19k_monthly_not_daily(self) -> None:
        # Entry-level ₹19,000/mo must annualize x12 (228,000), never x260 (4,940,000)
        annual, note = normalize_salary_annual(19_000.0, "INR")
        assert annual == pytest.approx(228_000.0)
        assert note is not None and "monthly" in note.lower()

    def test_inr_monthly(self) -> None:
        # INR threshold: monthly in (8,000, 180,000]
        annual, note = normalize_salary_annual(60_000.0, "INR")
        assert annual == pytest.approx(720_000.0)
        assert note is not None and "monthly" in note.lower()

    def test_inr_annual_8_lpa_and_12_lpa(self) -> None:
        # INR 8 LPA (800,000) and 12 LPA (1,200,000) must stay annual (no 12x bug)
        annual_8, note_8 = normalize_salary_annual(800_000.0, "INR")
        assert annual_8 == pytest.approx(800_000.0)
        assert note_8 is None

        annual_12, note_12 = normalize_salary_annual(1_200_000.0, "INR")
        assert annual_12 == pytest.approx(1_200_000.0)
        assert note_12 is None


class TestFilterOutliersIQR:
    def test_small_sample_unchanged(self) -> None:
        vals = [10.0, 20.0, 1_000_000.0]
        kept, removed = filter_outliers_iqr(vals)
        assert kept == vals
        assert removed == 0

    def test_removes_high_outlier(self) -> None:
        vals = [80_000.0, 90_000.0, 95_000.0, 100_000.0, 105_000.0, 110_000.0, 9_999_999.0]
        kept, removed = filter_outliers_iqr(vals)
        assert removed == 1
        assert 9_999_999.0 not in kept
        assert len(kept) == 6

    def test_no_outliers_when_uniform(self) -> None:
        vals = [100_000.0, 100_000.0, 100_000.0, 100_000.0]
        kept, removed = filter_outliers_iqr(vals)
        assert kept == vals
        assert removed == 0


class TestComputeConfidence:
    @pytest.mark.parametrize(
        ("count", "expected"),
        [
            (0, "Low"),
            (14, "Low"),
            (15, "Medium"),
            (39, "Medium"),
            (40, "High"),
            (100, "High"),
        ],
    )
    def test_non_comp_boundaries(self, count: int, expected: str) -> None:
        assert compute_confidence(count, is_comp=False) == expected

    @pytest.mark.parametrize(
        ("count", "expected"),
        [
            (0, "Low"),
            (4, "Low"),
            (5, "Medium"),
            (14, "Medium"),
            (15, "High"),
            (30, "High"),
        ],
    )
    def test_comp_boundaries(self, count: int, expected: str) -> None:
        assert compute_confidence(count, is_comp=True) == expected


class TestComputeMarketMetrics:
    def test_predicted_excluded_and_exact_stats(self) -> None:
        postings = [
            JobPosting(
                id="1",
                title="Data Analyst",
                company="Acme",
                created=_iso_days_ago(2),
                salary_min=80_000,
                salary_max=80_000,
                salary_is_predicted=False,
                currency="USD",
            ),
            JobPosting(
                id="2",
                title="Data Analyst",
                company="Acme",
                created=_iso_days_ago(5),
                salary_min=100_000,
                salary_max=100_000,
                salary_is_predicted=False,
                currency="USD",
            ),
            JobPosting(
                id="3",
                title="Data Analyst",
                company="Beta",
                created=_iso_days_ago(10),
                salary_min=120_000,
                salary_max=120_000,
                salary_is_predicted=False,
                currency="USD",
            ),
            JobPosting(
                id="4",
                title="Data Analyst",
                company="Gamma",
                created=_iso_days_ago(20),
                salary_min=140_000,
                salary_max=140_000,
                salary_is_predicted=False,
                currency="USD",
            ),
            # Predicted salary: must be excluded from disclosed stats
            JobPosting(
                id="5",
                title="Data Analyst",
                company="Delta",
                created=_iso_days_ago(45),
                salary_min=500_000,
                salary_max=600_000,
                salary_is_predicted=True,
                currency="USD",
            ),
        ]
        metrics = compute_market_metrics(
            postings=postings,
            batch_analyses=[],
            indexed_market_count=250,
            target_currency="USD",
        )

        assert metrics.indexed_market_count == 250
        assert metrics.total_fetched == 5
        assert metrics.relevant_postings == 5
        assert metrics.posted_last_7d == 2
        assert metrics.posted_last_30d == 4
        assert metrics.freshness_7d_pct == pytest.approx(40.0)
        assert metrics.unique_employers == 4
        assert metrics.top_employers[0].name == "Acme"
        assert metrics.top_employers[0].count == 2

        comp = metrics.compensation
        assert comp.disclosed_count == 4
        assert comp.predicted_excluded_count == 1
        assert comp.disclosure_rate_pct == pytest.approx(80.0)
        assert comp.median == pytest.approx(110_000.0)
        # Linear interpolation on [80k, 100k, 120k, 140k]: pos(0.25)=0.75 -> 95k, pos(0.75)=2.25 -> 125k
        assert comp.p25 == pytest.approx(95_000.0)
        assert comp.p75 == pytest.approx(125_000.0)
        assert comp.min_val == pytest.approx(80_000.0)
        assert comp.max_val == pytest.approx(140_000.0)

    def test_zero_salary_no_crash(self) -> None:
        postings = [
            JobPosting(id="1", title="Analyst", company="Acme"),
            JobPosting(id="2", title="Analyst", company="Beta", salary_min=100_000, salary_is_predicted=True),
        ]
        metrics = compute_market_metrics(postings, [], indexed_market_count=10, target_currency="USD")
        comp = metrics.compensation
        assert comp.disclosed_count == 0
        assert comp.predicted_excluded_count == 1
        assert comp.disclosure_rate_pct == 0.0
        assert comp.median is None
        assert comp.p25 is None
        assert comp.p75 is None

    def test_skill_dedupe_once_per_posting_and_alias_merge_across_batches(self) -> None:
        # 4 postings across 2 batches (batch_size=2)
        postings = [
            JobPosting(id="0", title="Engineer", company="A"),
            JobPosting(id="1", title="Engineer", company="B"),
            JobPosting(id="2", title="Engineer", company="C"),
            JobPosting(id="3", title="Irrelevant", company="D"),
        ]
        batches = [
            BatchExtraction(
                batch_index=0,
                extractions=[
                    # Same posting mentions Postgres AND PostgreSQL -> must count ONCE
                    PostingExtraction(i=0, rel=True, skills=["Postgres", "PostgreSQL", "psql", "Python"]),
                    PostingExtraction(i=1, rel=True, skills=["k8s", "py"]),
                ],
            ),
            BatchExtraction(
                batch_index=1,
                extractions=[
                    PostingExtraction(i=0, rel=True, skills=["PostgreSQL", "Kubernetes"]),
                    PostingExtraction(i=1, rel=False, skills=["Java"]),  # irrelevant
                ],
            ),
        ]
        metrics = compute_market_metrics(
            postings=postings,
            batch_analyses=batches,
            indexed_market_count=4,
            target_currency="USD",
            batch_size=2,
        )
        assert metrics.relevant_postings == 3
        skill_counts = {s.name: s.count for s in metrics.top_skills}
        assert skill_counts == {"PostgreSQL": 2, "Python": 2, "Kubernetes": 2}
        assert canonicalize_skill("PowerBI") == "Power BI"


class TestVerifyBriefGrounding:
    def test_clamps_counts_and_enforces_confidence(self) -> None:
        postings = [
            JobPosting(
                id=str(i),
                title="Data Analyst",
                company=f"Co{i}",
                salary_min=100_000,
                salary_max=100_000,
                salary_is_predicted=False,
                currency="USD",
            )
            for i in range(6)
        ]
        metrics = compute_market_metrics(postings, [], indexed_market_count=50, target_currency="USD")
        brief = MarketBrief(
            role="Data Analyst",
            location="Austin",
            country_code="us",
            insights=[
                Insight(
                    category="demand",
                    statement="Huge demand",
                    confidence="High",  # LLM hallucinated High for 6 postings
                    supporting_postings_count=999,  # exceeds relevant_postings=6
                ),
                Insight(
                    category="compensation",
                    statement="Strong pay",
                    confidence="High",  # 6 comp postings -> Medium
                    supporting_postings_count=50,  # exceeds disclosed_count=6
                ),
                Insight(
                    category="skills",
                    statement="SQL required",
                    confidence="High",
                    supporting_postings_count=-5,  # clamped to 0
                ),
            ],
            run_notes=BriefRunNotes(indexed_market_count=0, total_fetched=0, postings_analyzed=0),
        )

        verified = verify_brief_grounding(brief, metrics)
        assert verified.insights[0].supporting_postings_count == 6
        assert verified.insights[0].confidence == "Low"  # 6 < 15
        assert verified.insights[1].supporting_postings_count == 6
        assert verified.insights[1].confidence == "Medium"  # 5 <= 6 < 15 (comp)
        assert verified.insights[2].supporting_postings_count == 0
        assert verified.insights[2].confidence == "Low"
        assert verified.run_notes.indexed_market_count == 50
        assert verified.run_notes.total_fetched == 6
        assert verified.run_notes.postings_analyzed == 6
        assert verified.metrics == metrics


class TestAuditProseNumbers:
    def test_flags_ungrounded_currency_and_large_numbers(self) -> None:
        postings = [
            JobPosting(
                id="1",
                title="Data Analyst",
                company="Acme",
                salary_min=100_000,
                salary_max=100_000,
                salary_is_predicted=False,
                currency="USD",
            )
        ]
        metrics = compute_market_metrics(postings, [], indexed_market_count=50, target_currency="USD")
        brief = MarketBrief(
            role="Data Analyst",
            location="Austin",
            country_code="us",
            summary="Typical pay is $999,999 across 45,000 open roles.",
            insights=[
                Insight(
                    category="compensation",
                    statement="Median salary hits ₹888,888.",
                    confidence="Low",
                    supporting_postings_count=1,
                )
            ],
        )
        warnings = audit_prose_numbers(brief, metrics)
        assert len(warnings) >= 2
        joined = " ".join(warnings)
        assert "999" in joined
        assert "45,000" in joined or "45000" in joined

    def test_accepts_grounded_numbers(self) -> None:
        postings = [
            JobPosting(
                id="1",
                title="Data Analyst",
                company="Acme",
                salary_min=100_000,
                salary_max=120_000,
                salary_is_predicted=False,
                currency="USD",
            )
        ]
        metrics = compute_market_metrics(postings, [], indexed_market_count=1_250, target_currency="USD")
        brief = MarketBrief(
            role="Data Analyst",
            location="Austin",
            country_code="us",
            summary="Median annual pay is $110,000 across 1,250 indexed postings.",
            insights=[
                Insight(
                    category="compensation",
                    statement="Disclosed midpoint stands at $110,000.",
                    confidence="Low",
                    supporting_postings_count=1,
                )
            ],
        )
        warnings = audit_prose_numbers(brief, metrics)
        assert warnings == []

    def test_flags_ungrounded_percentage_and_snake_case_leak(self) -> None:
        postings = [
            JobPosting(
                id=str(i),
                title="Junior Frontend Developer",
                company=f"Co{i}",
                salary_min=32_000 if i < 3 else None,
                salary_max=33_000 if i < 3 else None,
                currency="GBP",
            )
            for i in range(5)
        ]
        metrics = compute_market_metrics(postings, [], indexed_market_count=5, target_currency="GBP")
        assert metrics.compensation.disclosure_rate_pct == 60.0
        brief = MarketBrief(
            role="Junior Frontend Developer",
            location="London",
            country_code="gb",
            summary="The market has an indexed_market_count of 5 and an 80.0% disclosure rate.",
        )
        warnings = audit_prose_numbers(brief, metrics)
        assert any("80.0%" in w for w in warnings)
        assert any("indexed_market_count" in w for w in warnings)

    def test_accepts_grounded_percentage(self) -> None:
        postings = [
            JobPosting(
                id=str(i),
                title="Junior Frontend Developer",
                company=f"Co{i}",
                salary_min=32_000 if i < 3 else None,
                salary_max=33_000 if i < 3 else None,
                currency="GBP",
            )
            for i in range(5)
        ]
        metrics = compute_market_metrics(postings, [], indexed_market_count=5, target_currency="GBP")
        brief = MarketBrief(
            role="Junior Frontend Developer",
            location="London",
            country_code="gb",
            summary="Salary disclosure is 60.0% across 5 relevant postings.",
        )
        assert audit_prose_numbers(brief, metrics) == []


def test_canonicalize_nontech_and_erp_aliases() -> None:
    assert canonicalize_skill("RN") == "Registered Nurse"
    assert canonicalize_skill("BLS") == "Basic Life Support"
    assert canonicalize_skill("S/4HANA") == "SAP S/4HANA"
    assert canonicalize_skill("Advanced Excel") == "Microsoft Excel"


def test_disclosure_rate_reconciles_with_disclosed_count_after_iqr_outlier_removal() -> None:
    salaries = [30_000, 32_000, 35_000, 36_000, 38_000, 40_000, 42_000, 250_000]
    postings = [
        JobPosting(
            id=f"m{i}",
            title="Accountant",
            company=f"Firm{i}",
            salary_min=s,
            salary_max=s,
            currency="GBP",
        )
        for i, s in enumerate(salaries)
    ]
    postings.append(JobPosting(id="m_none", title="Accountant", company="FirmNoPay", currency="GBP"))
    metrics = compute_market_metrics(postings, [], indexed_market_count=9, target_currency="GBP")
    assert metrics.compensation.outliers_removed == 1
    assert metrics.compensation.disclosed_count == 7
    assert metrics.compensation.disclosure_rate_pct == round((7 / 9) * 100.0, 1)


def test_location_bleed_guard_and_30d_recency_enforcement() -> None:
    from datetime import timedelta

    from src.agent.metrics import location_matches
    from src.schemas import SearchFilters

    assert location_matches("Bengaluru, Karnataka", "Bangalore") is True
    assert location_matches("Gurugram, Haryana", "Gurgaon") is True
    assert location_matches("Secunderabad, Telangana", "Bangalore") is False
    assert location_matches("Anywhere", "Austin, TX") is False
    assert location_matches("Remote", "London") is False
    assert location_matches("Austin, TX", "United States") is None

    now = datetime.now(UTC)
    postings = [
        JobPosting(
            id=f"loc{i}",
            title="Data Analyst",
            company=f"Co{i}",
            location="Bengaluru, Karnataka",
            created=(now - timedelta(days=5)).isoformat().replace("+00:00", "Z"),
            currency="INR",
        )
        for i in range(5)
    ] + [
        JobPosting(
            id="stale",
            title="Data Analyst",
            company="OldCo",
            location="Bengaluru, Karnataka",
            created=(now - timedelta(days=45)).isoformat().replace("+00:00", "Z"),
            currency="INR",
        ),
        JobPosting(
            id="remote_bleed",
            title="Data Analyst",
            company="AnyCo",
            location="Anywhere",
            created=(now - timedelta(days=2)).isoformat().replace("+00:00", "Z"),
            currency="INR",
        ),
    ]
    m = compute_market_metrics(
        postings,
        [],
        indexed_market_count=7,
        target_currency="INR",
        filters=SearchFilters(work_mode="hybrid", max_days_old=30),
        target_location="Bangalore",
    )
    assert m.relevant_postings == 5
    assert any("remote bleed guard" in a or "out-of-area" in a for a in m.assumptions)
    assert any("older than 30 days" in a for a in m.assumptions)


def test_role_echo_stripped_from_top_skills() -> None:
    postings = [JobPosting(id="n1", title="Registered Nurse", company="Hospital")]
    batches = [
        BatchExtraction(
            batch_index=0,
            extractions=[
                PostingExtraction(
                    i=0,
                    rel=True,
                    relevance_score=3,
                    skills=[
                        "RN",
                        "Registered Nurse License",
                        "Registered Nurse Certification",
                        "Registered Nurse Degree",
                        "BLS",
                        "CPR",
                    ],
                )
            ],
        )
    ]
    m = compute_market_metrics(
        postings, batches, indexed_market_count=1, target_currency="USD", target_role="Registered Nurse"
    )
    skill_names = {s.name for s in m.top_skills}
    assert "Registered Nurse" not in skill_names
    assert "Registered Nurse License" not in skill_names
    assert "Registered Nurse Certification" not in skill_names
    assert "Registered Nurse Degree" not in skill_names
    assert {"Basic Life Support", "CPR"} == skill_names


def test_metro_suburb_location_matching_and_scoring() -> None:
    from src.agent.metrics import compute_match_score, location_match_tier, location_matches

    assert location_match_tier("Chicago, IL", "Chicago") == "exact"
    assert location_match_tier("Evanston, IL", "Chicago") == "metro"
    assert location_match_tier("Naperville, IL", "Chicago") == "metro"
    assert location_match_tier("Round Rock, TX", "Austin, TX") == "metro"
    assert location_match_tier("Cedar Park, Texas", "Austin, TX") == "metro"
    assert location_match_tier("Mississauga, ON", "Toronto") == "metro"
    assert location_match_tier("Parramatta, NSW", "Sydney") == "metro"
    assert location_match_tier("Secunderabad, Telangana", "Bangalore") == "mismatch"
    assert location_match_tier("Dallas, TX", "Chicago, IL") == "mismatch"

    assert location_matches("Evanston, IL", "Chicago") is True
    assert location_matches("Round Rock, TX", "Austin, TX") is True
    assert location_matches("Dallas, TX", "Chicago, IL") is False

    exact = JobPosting(id="p1", title="RN", company="Hospital A", location="Chicago, IL")
    suburb = JobPosting(id="p2", title="RN", company="Hospital B", location="Evanston, IL")
    assert compute_match_score(exact, 3, "Chicago") > compute_match_score(suburb, 3, "Chicago")


def test_employer_name_suffix_and_case_dedupe() -> None:
    postings = [
        JobPosting(id="e1", title="Data Analyst", company="Trigent Software Private Limited"),
        JobPosting(id="e2", title="Data Analyst", company="TRIGENT SOFTWARE PRIVATE"),
        JobPosting(id="e3", title="Data Analyst", company="Citi"),
    ]
    m = compute_market_metrics(postings, [], indexed_market_count=3, target_currency="INR")
    assert m.unique_employers == 2
    assert [(e.name, e.count) for e in m.top_employers] == [
        ("Trigent Software", 2),
        ("Citi", 1),
    ]


def test_employer_suffix_strips_truncated_pvt_lt() -> None:
    postings = [
        JobPosting(id="t1", title="Data Analyst", company="Clock Edge Technologies Pvt Lt"),
        JobPosting(id="t2", title="Data Analyst", company="Clock Edge Technologies Pvt. Ltd."),
    ]
    m = compute_market_metrics(postings, [], indexed_market_count=2, target_currency="INR")
    assert m.unique_employers == 1
    assert [(e.name, e.count) for e in m.top_employers] == [("Clock Edge Technologies", 2)]


def test_verify_grounding_clamps_skills_to_max_skill_count() -> None:
    postings = [JobPosting(id=f"s{i}", title="Data Analyst", company=f"Co{i}") for i in range(6)]
    batches = [
        BatchExtraction(
            batch_index=0,
            extractions=[
                PostingExtraction(i=i, rel=True, relevance_score=3, skills=["SQL"] if i < 3 else [])
                for i in range(6)
            ],
        )
    ]
    metrics = compute_market_metrics(postings, batches, indexed_market_count=6, target_currency="INR")
    brief = MarketBrief(
        role="Data Analyst",
        location="Hyderabad",
        country_code="in",
        insights=[
            Insight(
                category="Top Skills",
                statement="SQL appears in 3 of 6 postings.",
                confidence="High",
                supporting_postings_count=6,  # must clamp to max skill count = 3
            )
        ],
    )
    verified = verify_brief_grounding(brief, metrics)
    assert verified.insights[0].supporting_postings_count == 3
    assert verified.insights[0].confidence == "Low"


def test_ensure_core_insights_fills_missing_demand_dimension() -> None:
    from src.agent.metrics import ensure_core_insights

    postings = [
        JobPosting(
            id=f"d{i}",
            title="Data Analyst",
            company=f"Co{i}",
            salary_min=450_000 if i == 0 else None,
            salary_max=450_000 if i == 0 else None,
            currency="INR",
        )
        for i in range(6)
    ]
    batches = [
        BatchExtraction(
            batch_index=0,
            extractions=[
                PostingExtraction(i=i, rel=True, relevance_score=3, skills=["SQL"] if i < 3 else [])
                for i in range(6)
            ],
        )
    ]
    metrics = compute_market_metrics(postings, batches, indexed_market_count=6, target_currency="INR")
    initial = [
        Insight(category="Compensation", statement="1 disclosed", confidence="Low", supporting_postings_count=1),
        Insight(category="Skills", statement="SQL in 3", confidence="Low", supporting_postings_count=3),
    ]
    filled = ensure_core_insights(initial, metrics)
    demand = next(i for i in filled if i.category == "Demand & Velocity")
    assert demand.supporting_postings_count == 6
    assert "6 matching postings" in demand.statement


def test_audit_prose_flags_backwards_sourcing_from_postings() -> None:
    from src.schemas import HiringOutlook

    postings = [JobPosting(id=f"b{i}", title="Data Analyst", company=f"Co{i}") for i in range(6)]
    metrics = compute_market_metrics(postings, [], indexed_market_count=6, target_currency="INR")
    brief = MarketBrief(
        role="Data Analyst",
        location="Hyderabad",
        country_code="in",
        hiring_outlook=HiringOutlook(
            label="Competitive",
            reason="5 unique employers are actively sourcing from a limited pool of 6 relevant postings.",
        ),
    )
    warnings = audit_prose_numbers(brief, metrics)
    assert any("Backwards labor-market phrasing" in w for w in warnings)
