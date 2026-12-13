"""LangChain tool wrapper for SerpApi Google Jobs search."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from src.config import get_settings
from src.tools.serpapi import fetch_serpapi_jobs


@tool
async def search_jobs(
    what: str = "",
    where: str = "",
    country: str = "us",
    what_or: str = "",
    employment_type: str = "any",
    work_mode: str = "any",
    experience_level: str = "any",
    max_days_old: int | None = None,
    distance_km: int | None = None,
    results_per_page: int = 50,
) -> dict[str, Any]:
    """Search live Google Jobs postings via SerpApi.

    Returns a dictionary with keys:
    - count: number of postings returned
    - results: list of normalized JobPosting dicts
    - warning: error/warning message if the request was degraded or skipped, else None
    """
    settings = get_settings()
    query_parts = [what.strip(), what_or.strip()]
    query = " ".join(p for p in query_parts if p) or "software engineer"
    data = await fetch_serpapi_jobs(
        query=query,
        location=where,
        country=country,
        max_days_old=max_days_old,
        max_pages=min(settings.serpapi_max_pages, max(1, (results_per_page + 9) // 10)),
        employment_type=employment_type,
        work_mode=work_mode,
        experience_level=experience_level,
        distance_km=distance_km,
    )
    return {
        "count": data["count"],
        "results": [p.model_dump() for p in data["results"]],
        "warning": data["warning"],
    }
