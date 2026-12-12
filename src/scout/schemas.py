"""All Pydantic models — single source of truth (see PROJECT_SPEC.md)."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class JobPosting(BaseModel):
    id: str
    title: str
    company: str
    location: str
    description: str  # Adzuna snippet (~500 chars)
    created: datetime | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False  # Adzuna "1" => estimated, NOT disclosed
    contract_time: str | None = None
    redirect_url: str | None = None


class SearchResult(BaseModel):
    count: int  # Adzuna total indexed matches for the query
    postings: list[JobPosting]


# --- LLM outputs ---
class IntakeResult(BaseModel):
    role: str | None = None
    location: str | None = None  # city/region; None or "" = whole country
    country: str | None = None  # Adzuna 2-letter code, e.g. "in","us","gb"
    seniority: str | None = None
    work_mode: str | None = None  # remote|hybrid|on-site
    currency: str | None = None  # ISO 4217 if user stated one
    is_clear: bool
    clarifying_questions: list[str] = []  # 0 if clear, 1–3 if not
    assumptions: list[str] = []


class SearchPlan(BaseModel):
    title_variants: list[str]  # 1–5, first is primary
    location: str  # Adzuna "where" ("" = whole country)
    country: str
    max_days_old: int = 30
    distance_km: int | None = None
    target_postings: int = 100


class PostingExtraction(BaseModel):  # one per posting in a batch
    i: int  # local index inside the batch
    relevant: bool
    skills: list[str] = []


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]


class PostingAnalysis(BaseModel):  # stored in state after mapping i -> posting id
    posting_id: str
    relevant: bool
    skills: list[str] = []


# --- deterministic metrics (metrics.py output) ---
class SkillStat(BaseModel):
    name: str
    postings: int
    share: float  # share of relevant postings 0..1


class EmployerStat(BaseModel):
    name: str
    postings: int


class SalaryStats(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    disclosed_count: int  # relevant postings with employer-disclosed pay
    predicted_excluded: int  # relevant postings whose pay was Adzuna-predicted (excluded)
    disclosure_rate: float  # disclosed_count / relevant_count (0..1)
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    notes: list[str] = []  # conversions / outlier removals applied


class MarketMetrics(BaseModel):
    indexed_market_count: int | None = None  # max Adzuna `count` seen
    fetched_count: int
    relevant_count: int
    posted_last_7d: int
    posted_last_30d: int
    unique_employers: int
    top_employers: list[EmployerStat]  # top 5
    top_skills: list[SkillStat]  # top 15
    salary: SalaryStats
    confidence: dict[str, Confidence]  # keys: "demand","compensation","skills"


# --- brief ---
class Insight(BaseModel):
    dimension: Literal["demand", "compensation", "skills"]
    statement: str
    confidence: Confidence
    supporting_postings: int


class SalaryBand(BaseModel):
    currency: str
    period: str = "annual"
    low: float
    high: float


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None = None
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[str] = []
    answers_given: list[str] = []
    postings_fetched: int = 0
    postings_analysed: int = 0
    retries_used: int = 0
    search_queries: list[str] = []
    assumptions: list[str] = []
    warnings: list[str] = []


class BriefDraft(BaseModel):  # what the writer LLM returns (no numbers it must invent)
    summary: str
    insights: list[Insight]
    job_title: str
    top_skills: list[str]
    hiring_outlook: HiringOutlook


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: datetime
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    metrics: MarketMetrics
    run_notes: RunNotes
