"""Flat, Gemini-compatible Pydantic v2 schemas for Talent Market Scout."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ConfidenceTag = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]

ExperienceLevel = Literal["any", "entry", "mid", "senior", "lead_staff"]
EmploymentType = Literal["any", "full_time", "contract", "part_time", "internship"]
WorkMode = Literal["any", "remote", "hybrid", "onsite"]
CompanyType = Literal["any", "product", "service", "startup", "enterprise", "staffing"]
PostingCompanyType = Literal["product", "service", "startup", "enterprise", "staffing", "unknown"]

SUPPORTED_CURRENCIES: frozenset[str] = frozenset(
    {"USD", "GBP", "EUR", "CAD", "AUD", "SGD", "CHF", "NZD", "INR", "BRL", "MXN", "PLN", "ZAR"}
)


class SearchFilters(BaseModel):
    """Strictly validated user-selected targeting filters for market scouting."""

    experience_level: ExperienceLevel = "any"
    min_experience_years: int | None = Field(default=None, ge=0, le=30)
    max_experience_years: int | None = Field(default=None, ge=0, le=30)
    employment_type: EmploymentType = "any"
    work_mode: WorkMode = "any"
    company_type: CompanyType = "any"
    max_days_old: int = Field(default=30, ge=1, le=90)
    salary_min: float | None = Field(default=None, ge=0)
    salary_max: float | None = Field(default=None, ge=0)
    currency: str | None = None

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().upper()
        if not cleaned:
            return None
        if cleaned not in SUPPORTED_CURRENCIES:
            allowed = ", ".join(sorted(SUPPORTED_CURRENCIES))
            raise ValueError(f"Unsupported currency '{cleaned}'. Allowed: {allowed}.")
        return cleaned

    @model_validator(mode="after")
    def _validate_ranges(self) -> SearchFilters:
        if (
            self.min_experience_years is not None
            and self.max_experience_years is not None
            and self.min_experience_years > self.max_experience_years
        ):
            raise ValueError("min_experience_years cannot exceed max_experience_years.")
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_min > self.salary_max
        ):
            raise ValueError("salary_min cannot exceed salary_max.")
        return self

    def active_summary(self) -> dict[str, Any]:
        """Return only non-default filters for brief headers and run notes."""
        out: dict[str, Any] = {}
        if self.experience_level != "any":
            out["experience_level"] = self.experience_level
        if self.min_experience_years is not None or self.max_experience_years is not None:
            lo = self.min_experience_years
            hi = self.max_experience_years
            if lo is not None and hi is not None:
                out["experience"] = f"Exact {lo} yrs" if lo == hi else f"{lo}–{hi} yrs"
            elif lo is not None:
                out["experience"] = f"{lo}+ yrs"
            else:
                out["experience"] = f"≤{hi} yrs"
        if self.employment_type != "any":
            out["employment_type"] = self.employment_type
        if self.work_mode != "any":
            out["work_mode"] = self.work_mode
        if self.company_type != "any":
            out["company_type"] = self.company_type
        if self.max_days_old != 30:
            out["max_days_old"] = self.max_days_old
        if self.salary_min is not None:
            out["salary_min"] = self.salary_min
        if self.salary_max is not None:
            out["salary_max"] = self.salary_max
        if self.currency is not None:
            out["currency"] = self.currency
        return out


class JobPosting(BaseModel):
    """Normalized representation of a single Google Jobs posting."""

    id: str
    title: str
    company: str = ""
    location: str = ""
    country_code: str = ""
    description: str = ""
    created: str = ""
    redirect_url: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    currency: str = ""
    schedule_type: str = ""
    work_from_home: bool = False
    company_type: PostingCompanyType = "unknown"
    exp_min_years: int | None = None
    exp_max_years: int | None = None
    match_status: Literal["matched", "filtered", "irrelevant"] = "matched"
    match_score: int = 0
    filter_reason: str = ""


class SearchPlan(BaseModel):
    """Planned SerpApi Google Jobs search strategy derived from the hiring request."""

    resolved_role: str = ""
    resolved_location: str = ""
    title_variants: list[str] = Field(default_factory=list)
    location: str = ""
    country_code: str = "us"
    max_days_old: int = 30
    distance_km: int | None = None
    target_postings: int = 100
    rationale: str = ""


class IntakeAssessment(BaseModel):
    """Structured assessment of whether a hiring request is clear enough to proceed."""

    role: str = ""
    location: str = ""
    country_code: str = ""
    seniority: str | None = None
    work_mode: str | None = None
    currency: str | None = None
    explicit_currency_preference: str | None = None
    is_clear: bool = False
    clarifying_questions: list[str] = Field(default_factory=list)


class PostingExtraction(BaseModel):
    """Minimal per-posting extraction returned by the batch LLM pass."""

    i: int
    rel: bool = True
    relevance_score: int = Field(default=2, ge=0, le=3)
    skills: list[str] = Field(default_factory=list)
    company_type: PostingCompanyType = "unknown"
    exp_min_years: int | None = None
    exp_max_years: int | None = None


class BatchExtraction(BaseModel):
    """Batch wrapper mapping compact extraction items back to a slice of postings."""

    batch_index: int
    extractions: list[PostingExtraction] = Field(default_factory=list)


class SkillMerge(BaseModel):
    """Single canonicalization merge mapping a variant skill string to its canonical name."""

    variant: str
    canonical: str


class SkillSynonymMap(BaseModel):
    """Flat, Gemini-compatible list of cross-batch skill synonym merges."""

    merges: list[SkillMerge] = Field(default_factory=list)


class CompensationMetrics(BaseModel):
    """Deterministic compensation statistics computed from disclosed salaries only."""

    currency: str = "USD"
    period: str = "annual"
    disclosed_count: int = 0
    predicted_excluded_count: int = 0
    disclosure_rate_pct: float = 0.0
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    min_val: float | None = None
    max_val: float | None = None
    outliers_removed: int = 0
    notes: list[str] = Field(default_factory=list)
    external_benchmark_summary: str = ""
    external_benchmark_sources: list[str] = Field(default_factory=list)


class SkillStat(BaseModel):
    """Canonicalized skill frequency across relevant postings."""

    name: str
    count: int
    pct: float


class CategoryStat(BaseModel):
    """Category frequency and share (e.g. company type breakdown)."""

    name: str
    count: int
    pct: float


class EmployerStat(BaseModel):
    """Employer posting count across relevant postings."""

    name: str
    count: int


class FilterRelaxation(BaseModel):
    """Audit metadata recorded when narrow filters are progressively relaxed."""

    strict_match_count: int = 0
    expanded_match_count: int = 0
    reason: str = ""
    changes: list[str] = Field(default_factory=list)
    relaxed_keys: dict[str, str] = Field(default_factory=dict)


class MarketMetrics(BaseModel):
    """All deterministic, non-LLM market metrics computed from analyzed postings."""

    indexed_market_count: int = 0
    total_fetched: int = 0
    pre_filter_relevant_count: int = 0
    relevant_postings: int = 0
    posted_last_7d: int = 0
    posted_last_30d: int = 0
    freshness_7d_pct: float = 0.0
    unique_employers: int = 0
    top_employers: list[EmployerStat] = Field(default_factory=list)
    company_type_breakdown: list[CategoryStat] = Field(default_factory=list)
    compensation: CompensationMetrics = Field(default_factory=CompensationMetrics)
    top_skills: list[SkillStat] = Field(default_factory=list)
    active_filters: dict[str, Any] = Field(default_factory=dict)
    filter_relaxation: FilterRelaxation | None = None
    assumptions: list[str] = Field(default_factory=list)


class Insight(BaseModel):
    """Evidence-backed insight with a deterministically enforced confidence tag."""

    category: str
    statement: str
    confidence: ConfidenceTag = "Low"
    supporting_postings_count: int = 0


class Recommendations(BaseModel):
    """Actionable recruiting recommendations derived from the market data."""

    suggested_title: str = ""
    salary_band: str = ""
    top_skills_to_lead: list[str] = Field(default_factory=list)
    ad_strategy_note: str = ""


class HiringOutlook(BaseModel):
    """Overall market difficulty label with a short justification."""

    label: OutlookLabel = "Competitive"
    reason: str = ""


class BriefNarrative(BaseModel):
    """Lean LLM-only narrative output assembled into MarketBrief in Python."""

    summary: str = ""
    hiring_outlook: HiringOutlook = Field(default_factory=HiringOutlook)
    recommendations: Recommendations = Field(default_factory=Recommendations)
    insights: list[Insight] = Field(default_factory=list)


class BriefRunNotes(BaseModel):
    """Audit trail of how the brief was produced."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    indexed_market_count: int = 0
    total_fetched: int = 0
    postings_analyzed: int = 0
    retries_used: int = 0
    predicted_salaries_excluded: int = 0
    active_filters: dict[str, Any] = Field(default_factory=dict)
    filter_relaxation: FilterRelaxation | None = None
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)
    node_latencies_ms: dict[str, float] = Field(default_factory=dict)
    estimated_cost_usd: float = 0.0


class MarketBrief(BaseModel):
    """Final client-ready market brief combining narrative and verified metrics."""

    role: str
    location: str
    country_code: str
    generated_at: str = ""
    summary: str = ""
    hiring_outlook: HiringOutlook = Field(default_factory=HiringOutlook)
    recommendations: Recommendations = Field(default_factory=Recommendations)
    insights: list[Insight] = Field(default_factory=list)
    run_notes: BriefRunNotes = Field(default_factory=BriefRunNotes)
    metrics: MarketMetrics | None = None
