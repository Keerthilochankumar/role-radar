"""Tests for SerpApi Google Jobs client, parsing helpers, and deduplication."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest
import respx

from src.schemas import JobPosting
from src.tools.serpapi import (
    SERPAPI_URL,
    dedupe_postings,
    fetch_serpapi_jobs,
    parse_experience_years,
    parse_relative_date,
    parse_salary_text,
)


class TestParseSalaryText:
    def test_usd_k_range(self) -> None:
        lo, hi, cur = parse_salary_text("$90K–$120K a year", "USD")
        assert lo == 90_000.0
        assert hi == 120_000.0
        assert cur == "USD"

    def test_usd_hourly_range(self) -> None:
        lo, hi, cur = parse_salary_text("$45–$60 an hour", "USD")
        assert lo == 93_600.0
        assert hi == 124_800.0
        assert cur == "USD"

    def test_inr_lakhs_range(self) -> None:
        lo, hi, cur = parse_salary_text("₹8L–₹14L a year", "INR")
        assert lo == 800_000.0
        assert hi == 1_400_000.0
        assert cur == "INR"

    def test_inr_range_suffix_propagation(self) -> None:
        lo, hi, cur = parse_salary_text("₹4–8L a year", "INR")
        assert lo == 400_000.0
        assert hi == 800_000.0
        assert cur == "INR"

    def test_inr_t_suffix_monthly(self) -> None:
        lo, hi, cur = parse_salary_text("₹25T–₹45T a month", "INR")
        assert lo == 300_000.0
        assert hi == 540_000.0
        assert cur == "INR"

    def test_inr_monthly_single(self) -> None:
        lo, hi, cur = parse_salary_text("₹19,000 a month", "INR")
        assert lo == 228_000.0
        assert hi == 228_000.0
        assert cur == "INR"

    def test_gbp_range(self) -> None:
        lo, hi, cur = parse_salary_text("£50,000 - £65,000", "GBP")
        assert lo == 50_000.0
        assert hi == 65_000.0
        assert cur == "GBP"

    def test_empty_returns_none(self) -> None:
        lo, hi, cur = parse_salary_text("", "USD")
        assert lo is None
        assert hi is None
        assert cur == "USD"


class TestParseRelativeDate:
    def test_days_ago(self) -> None:
        ref = datetime(2026, 12, 13, 12, 0, 0, tzinfo=UTC)
        assert parse_relative_date("3 days ago", now=ref) == (
            (ref - timedelta(days=3)).isoformat().replace("+00:00", "Z")
        )

    def test_hours_ago(self) -> None:
        ref = datetime(2026, 12, 13, 12, 0, 0, tzinfo=UTC)
        assert parse_relative_date("12 hours ago", now=ref) == (
            (ref - timedelta(hours=12)).isoformat().replace("+00:00", "Z")
        )

    def test_weeks_ago(self) -> None:
        ref = datetime(2026, 12, 13, 12, 0, 0, tzinfo=UTC)
        assert parse_relative_date("2 weeks ago", now=ref) == (
            (ref - timedelta(weeks=2)).isoformat().replace("+00:00", "Z")
        )

    def test_yesterday_and_today(self) -> None:
        ref = datetime(2026, 12, 13, 12, 0, 0, tzinfo=UTC)
        assert parse_relative_date("yesterday", now=ref) == (
            (ref - timedelta(days=1)).isoformat().replace("+00:00", "Z")
        )
        assert parse_relative_date("Just posted", now=ref) == ref.isoformat().replace("+00:00", "Z")


class TestParseExperienceYears:
    def test_range(self) -> None:
        assert parse_experience_years("Requires 3-5 years of Python experience.") == (3, 5)
        assert parse_experience_years("1–4 yrs in analytics") == (1, 4)

    def test_open_lower_bound(self) -> None:
        assert parse_experience_years("5+ years in distributed systems") == (5, None)
        assert parse_experience_years("Minimum 2 years required") == (2, None)
        assert parse_experience_years("At least 7 yrs experience") == (7, None)

    def test_exact(self) -> None:
        assert parse_experience_years("5 years of experience in SQL") == (5, 5)

    def test_none_when_unspecified(self) -> None:
        assert parse_experience_years("Strong communication and teamwork skills.") == (None, None)


class TestDedupePostings:
    def test_dedupes_by_id_and_tuple(self) -> None:
        p1 = JobPosting(id="1", title="Data Analyst", company="Acme", location="Bengaluru")
        p2 = JobPosting(id="1", title="Data Analyst", company="Acme", location="Bengaluru")
        p3 = JobPosting(id="2", title=" data analyst ", company="acme", location="bengaluru")
        p4 = JobPosting(id="3", title="BI Analyst", company="Globex", location="Bengaluru")
        merged = dedupe_postings([p1], [p2, p3, p4])
        assert [p.id for p in merged] == ["1", "3"]


@pytest.mark.asyncio
class TestFetchSerpapiJobs:
    async def test_pagination_filters_and_salary_parsing(self) -> None:
        with respx.mock(assert_all_called=True) as mock:
            route = mock.get(SERPAPI_URL)
            route.side_effect = [
                httpx.Response(
                    200,
                    json={
                        "jobs_results": [
                            {
                                "job_id": "j1",
                                "title": "Data Analyst",
                                "company_name": "Acme",
                                "location": "Bengaluru, India",
                                "description": "3-5 years of analytics.",
                                "job_highlights": [
                                    {"title": "Qualifications", "items": ["Power BI", "Tableau"]}
                                ],
                                "detected_extensions": {
                                    "salary": "₹8L–₹14L a year",
                                    "posted_at": "2 days ago",
                                    "schedule_type": "Full-time",
                                    "work_from_home": True,
                                },
                                "share_link": "https://example.com/j1",
                            }
                        ],
                        "serpapi_pagination": {"next_page_token": "tok-page-2"},
                    },
                ),
                httpx.Response(
                    200,
                    json={
                        "jobs_results": [
                            {
                                "job_id": "j2",
                                "title": "BI Analyst",
                                "company_name": "Globex",
                                "location": "Bengaluru, India",
                                "description": "Excel and Looker.",
                                "detected_extensions": {"posted_at": "5 days ago"},
                            }
                        ]
                    },
                ),
            ]
            data = await fetch_serpapi_jobs(
                "Data Analyst",
                location="Bengaluru, India",
                country="in",
                max_pages=2,
                employment_type="full_time",
                work_mode="remote",
                experience_level="mid",
                api_key="test-key",
            )
            first_url = str(mock.calls[0].request.url)

        assert data["warning"] is None
        assert data["count"] == 2
        # Verify deprecated chips param is NOT sent and q is enriched with filters.
        assert "chips=" not in first_url
        assert "full+time" in first_url or "full%20time" in first_url
        assert "remote" in first_url

        j1, j2 = data["results"]
        assert j1.salary_min == 800_000.0
        assert j1.salary_max == 1_400_000.0
        assert j1.currency == "INR"
        assert j1.schedule_type == "Full-time"
        assert j1.work_from_home is True
        assert j1.exp_min_years == 3
        assert j1.exp_max_years == 5
        assert j1.description.startswith("Qualifications:")
        assert j2.id == "j2"

    async def test_http_400_retries_once_with_location_folded_into_query(self) -> None:
        with respx.mock(assert_all_called=True) as mock:
            route = mock.get("https://serpapi.com/search.json")
            route.side_effect = [
                httpx.Response(400, json={"error": "Ambiguous location"}),
                httpx.Response(
                    200,
                    json={
                        "jobs_results": [
                            {
                                "job_id": "syd-1",
                                "title": "Civil Engineer",
                                "company_name": "BuildCo",
                                "location": "Sydney NSW, Australia",
                                "description": "AutoCAD and structural design.",
                            }
                        ]
                    },
                ),
            ]
            data = await fetch_serpapi_jobs(
                "Civil Engineer", location="Sydney", country="au", max_pages=1, api_key="test-key"
            )
            second_url = str(mock.calls[1].request.url)

        assert data["warning"] is None
        assert data["count"] == 1
        assert "location=" not in second_url
        assert "Sydney" in second_url

    async def test_429_retries_then_succeeds(self) -> None:
        with respx.mock(assert_all_called=True) as mock:
            route = mock.get(SERPAPI_URL)
            route.side_effect = [
                httpx.Response(429, json={"error": "rate limit"}),
                httpx.Response(200, json={"jobs_results": []}),
            ]
            data = await fetch_serpapi_jobs("Data Analyst", api_key="test-key", max_pages=1)
        assert data["warning"] is None
        assert data["count"] == 0

    async def test_missing_api_key_returns_warning(self) -> None:
        data = await fetch_serpapi_jobs("Data Analyst", api_key="")
        assert data["count"] == 0
        assert data["results"] == []
        assert "SERPAPI_API_KEY" in (data["warning"] or "")

    async def test_distance_km_sends_lrad_param(self) -> None:
        with respx.mock(assert_all_called=True) as mock:
            mock.get(SERPAPI_URL).mock(return_value=httpx.Response(200, json={"jobs_results": []}))
            data = await fetch_serpapi_jobs(
                "Kubernetes Engineer",
                location="Boise, Idaho",
                country="us",
                distance_km=100,
                max_pages=1,
                api_key="test-key",
            )
            req_url = str(mock.calls[0].request.url)
        assert data["warning"] is None
        assert "lrad=100" in req_url
