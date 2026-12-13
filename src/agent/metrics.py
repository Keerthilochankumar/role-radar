"""Deterministic salary/FX/IQR/skill analytics for Talent Market Scout.

Pure Python / stdlib only: zero LLM calls and zero I/O.
Filtering lives in `src/agent/filters.py` and grounding/auditing in `src/agent/grounding.py`
(re-exported here for backwards compatibility).
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import UTC, datetime

from src.agent.filters import (
    apply_post_filters,
    apply_post_filters_with_relaxation,
    compute_match_score,
    employment_type_matches,
    experience_matches,
    location_match_tier,
    location_matches,
    parse_created_datetime,
)
from src.agent.grounding import (
    audit_prose_numbers,
    compute_confidence,
    ensure_core_insights,
    verify_brief_grounding,
)
from src.schemas import (
    BatchExtraction,
    CategoryStat,
    CompensationMetrics,
    EmployerStat,
    JobPosting,
    MarketMetrics,
    PostingCompanyType,
    SearchFilters,
    SkillStat,
)

__all__ = [
    "FX_RATES_TO_USD",
    "SKILL_ALIASES",
    "apply_post_filters",
    "apply_post_filters_with_relaxation",
    "audit_prose_numbers",
    "canonicalize_skill",
    "compute_confidence",
    "compute_market_metrics",
    "compute_match_score",
    "convert_currency",
    "employment_type_matches",
    "ensure_core_insights",
    "experience_matches",
    "filter_outliers_iqr",
    "location_match_tier",
    "location_matches",
    "normalize_salary_annual",
    "verify_brief_grounding",
]

# ponytail: static FX table (approx. units of USD per 1 unit of currency) keeps math offline & reproducible
FX_RATES_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.73,
    "AUD": 0.65,
    "SGD": 0.74,
    "CHF": 1.13,
    "NZD": 0.60,
    "INR": 0.012,
    "BRL": 0.18,
    "MXN": 0.052,
    "PLN": 0.25,
    "ZAR": 0.055,
}

# Per-currency annualization thresholds: (hourly_max, daily_max, monthly_max).
_CURRENCY_PERIOD_THRESHOLDS: dict[str, tuple[float, float, float]] = {
    "USD": (250.0, 2_000.0, 15_000.0),
    "INR": (2_500.0, 8_000.0, 180_000.0),
    "GBP": (200.0, 1_600.0, 12_000.0),
    "EUR": (220.0, 1_800.0, 13_000.0),
    "CAD": (320.0, 2_500.0, 18_000.0),
    "AUD": (350.0, 2_800.0, 20_000.0),
    "SGD": (320.0, 2_500.0, 18_000.0),
    "CHF": (250.0, 2_000.0, 16_000.0),
    "NZD": (350.0, 2_800.0, 20_000.0),
    "BRL": (500.0, 4_000.0, 30_000.0),
    "MXN": (2_000.0, 15_000.0, 120_000.0),
    "PLN": (500.0, 4_000.0, 30_000.0),
    "ZAR": (2_000.0, 15_000.0, 120_000.0),
}
_HOURS_PER_YEAR = 2080.0
_DAYS_PER_YEAR = 260.0
_MONTHS_PER_YEAR = 12.0

SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "sql server": "SQL Server",
    "mssql": "SQL Server",
    "tsql": "SQL Server",
    "t-sql": "SQL Server",
    "sqlite": "SQLite",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "k8s": "Kubernetes",
    "kube": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms power bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "excel": "Microsoft Excel",
    "ms excel": "Microsoft Excel",
    "microsoft excel": "Microsoft Excel",
    "advanced excel": "Microsoft Excel",
    "rn": "Registered Nurse",
    "registered nurse": "Registered Nurse",
    "bls": "Basic Life Support",
    "basic life support": "Basic Life Support",
    "acls": "ACLS",
    "s/4hana": "SAP S/4HANA",
    "sap s4hana": "SAP S/4HANA",
    "sap s/4hana": "SAP S/4HANA",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "Google Cloud",
    "google cloud": "Google Cloud",
    "google cloud platform": "Google Cloud",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react.js": "React",
    "reactjs": "React",
    "react": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "vue.js": "Vue.js",
    "vuejs": "Vue.js",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "ai": "AI",
    "artificial intelligence": "AI",
    "gen ai": "Generative AI",
    "genai": "Generative AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "nlp": "NLP",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
    "github": "GitHub",
    "terraform": "Terraform",
    "tf": "Terraform",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
}


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    """Convert an amount using static FX rates to USD as pivot."""
    src = from_currency.strip().upper() or "USD"
    dst = to_currency.strip().upper() or src
    if src == dst:
        return amount
    src_rate = FX_RATES_TO_USD.get(src)
    dst_rate = FX_RATES_TO_USD.get(dst)
    if src_rate is None or dst_rate is None or dst_rate == 0:
        return amount
    return (amount * src_rate) / dst_rate


def normalize_salary_annual(value: float, currency: str) -> tuple[float, str | None]:
    """Annualize a salary figure using per-currency heuristics (USD fallback for unlisted)."""
    cur = currency.strip().upper() or "USD"
    if value <= 0:
        return value, None
    if cur in _CURRENCY_PERIOD_THRESHOLDS:
        compare_val = value
        hourly_max, daily_max, monthly_max = _CURRENCY_PERIOD_THRESHOLDS[cur]
    else:
        compare_val = convert_currency(value, cur, "USD")
        hourly_max, daily_max, monthly_max = _CURRENCY_PERIOD_THRESHOLDS["USD"]

    if compare_val <= hourly_max:
        return value * _HOURS_PER_YEAR, f"Annualized hourly {cur} rate (x{int(_HOURS_PER_YEAR)})"
    if compare_val <= daily_max:
        return value * _DAYS_PER_YEAR, f"Annualized daily {cur} rate (x{int(_DAYS_PER_YEAR)})"
    if compare_val <= monthly_max:
        return value * _MONTHS_PER_YEAR, f"Annualized monthly {cur} rate (x{int(_MONTHS_PER_YEAR)})"
    return value, None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty list.")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * pct
    low = int(pos)
    high = min(low + 1, len(sorted_vals) - 1)
    return sorted_vals[low] + (pos - low) * (sorted_vals[high] - sorted_vals[low])


def filter_outliers_iqr(values: list[float]) -> tuple[list[float], int]:
    """Remove outliers outside Tukey 1.5*IQR fences when len(values) >= 4."""
    if len(values) < 4:
        return list(values), 0
    s = sorted(values)
    q1 = _percentile(s, 0.25)
    q3 = _percentile(s, 0.75)
    iqr = q3 - q1
    if iqr == 0:
        return list(values), 0
    kept = [v for v in values if (q1 - 1.5 * iqr) <= v <= (q3 + 1.5 * iqr)]
    if not kept:
        return list(values), 0
    return kept, len(values) - len(kept)


def canonicalize_skill(raw: str, synonym_map: dict[str, str] | None = None) -> str:
    """Normalize a raw skill name using SKILL_ALIASES and optional dynamic synonyms."""
    cleaned = re.sub(r"\s+", " ", raw.strip())
    if not cleaned:
        return ""
    key = cleaned.lower()
    if synonym_map:
        for k, v in synonym_map.items():
            if k.strip().lower() == key and v.strip():
                return v.strip()
    return SKILL_ALIASES.get(key, cleaned)


def _resolve_relevant_postings(
    postings: list[JobPosting],
    batch_analyses: list[BatchExtraction],
    batch_size: int,
) -> tuple[list[JobPosting], dict[int, list[str]], list[int]]:
    """Map BatchExtraction local indices back to JobPosting indices, keeping relevance_score >= 2."""
    if not batch_analyses:
        return list(postings), {}, list(range(len(postings)))

    relevant_indices: set[int] = set()
    skills_by_idx: dict[int, list[str]] = {}
    ctype_by_idx: dict[int, PostingCompanyType] = {}
    exp_by_idx: dict[int, tuple[int | None, int | None]] = {}
    seen_any = False

    # Keep latest BatchExtraction per batch_index so post-merge broaden retries never double-count.
    latest_by_batch = {b.batch_index: b for b in batch_analyses}
    for batch in (latest_by_batch[k] for k in sorted(latest_by_batch)):
        offset = batch.batch_index * batch_size
        for item in batch.extractions:
            global_idx = offset + item.i
            if not (0 <= global_idx < len(postings)):
                continue
            seen_any = True
            if item.company_type and item.company_type != "unknown":
                ctype_by_idx[global_idx] = item.company_type
            if item.exp_min_years is not None or item.exp_max_years is not None:
                exp_by_idx[global_idx] = (item.exp_min_years, item.exp_max_years)
            if item.rel and item.relevance_score >= 2:
                relevant_indices.add(global_idx)
                skills_by_idx.setdefault(global_idx, []).extend(item.skills)

    if not seen_any:
        return list(postings), {}, list(range(len(postings)))

    ordered = sorted(relevant_indices)
    relevant_postings: list[JobPosting] = []
    for idx in ordered:
        p = postings[idx]
        updates: dict[str, object] = {}
        if idx in ctype_by_idx and p.company_type == "unknown":
            updates["company_type"] = ctype_by_idx[idx]
        if idx in exp_by_idx and p.exp_min_years is None and p.exp_max_years is None:
            updates["exp_min_years"], updates["exp_max_years"] = exp_by_idx[idx]
        relevant_postings.append(p.model_copy(update=updates) if updates else p)

    remapped_skills = {
        new_pos: skills_by_idx.get(orig_idx, [])
        for new_pos, orig_idx in enumerate(ordered)
    }
    return relevant_postings, remapped_skills, ordered


_CORP_SUFFIX_RE = re.compile(
    r"(?:[\s,]+(?:private\s+limited|pvt\.?\s*ltd?\.?|limited|ltd\.?|inc\.?|llc\.?|llp\.?|corp\.?|corporation|private|pvt\.?))+\s*$",
    re.IGNORECASE,
)


def _normalize_employer_name(raw: str) -> tuple[str, str]:
    """Return (canonical_key, clean_display) stripping case and trailing corporate suffixes."""
    cleaned = re.sub(r"\s+", " ", raw.strip())
    if not cleaned:
        return "", ""
    stripped = _CORP_SUFFIX_RE.sub("", cleaned).strip(" ,.-")
    base = stripped or cleaned
    display = base.title() if base.isupper() else base
    return base.lower(), display


def compute_market_metrics(
    postings: list[JobPosting],
    batch_analyses: list[BatchExtraction],
    indexed_market_count: int,
    target_currency: str,
    synonym_map: dict[str, str] | None = None,
    batch_size: int = 30,
    filters: SearchFilters | None = None,
    allow_relaxation: bool = True,
    target_location: str = "",
    target_role: str = "",
) -> MarketMetrics:
    """Compute all deterministic hiring market metrics from postings and extractions."""
    target_cur = target_currency.strip().upper() or "USD"
    total_fetched = len(postings)
    now = datetime.now(UTC)

    raw_relevant, raw_skills_by_pos, _orig_indices = _resolve_relevant_postings(
        postings, batch_analyses, batch_size
    )
    pre_filter_count = len(raw_relevant)

    relevant_postings, skills_by_pos, filter_notes, filter_relaxation, _excl = (
        apply_post_filters_with_relaxation(
            raw_relevant,
            raw_skills_by_pos,
            filters,
            now,
            target_location=target_location,
            allow_relaxation=allow_relaxation,
        )
    )
    rel_count = len(relevant_postings)

    # Company-type breakdown across post-filter matching pool so all charts reconcile.
    ctype_counter: Counter[str] = Counter(p.company_type or "unknown" for p in relevant_postings)
    company_type_breakdown = [
        CategoryStat(
            name=name,
            count=cnt,
            pct=round((cnt / rel_count) * 100.0, 1) if rel_count else 0.0,
        )
        for name, cnt in ctype_counter.most_common()
    ]

    # Recency
    posted_7d = 0
    posted_30d = 0
    for p in relevant_postings:
        dt = parse_created_datetime(p.created)
        if dt is None:
            continue
        age_days = (now - dt).total_seconds() / 86400.0
        if age_days <= 7.0:
            posted_7d += 1
        if age_days <= 30.0:
            posted_30d += 1
    freshness_7d_pct = round((posted_7d / rel_count) * 100.0, 1) if rel_count else 0.0

    # Employers (normalize case & trailing corporate suffixes so duplicates merge cleanly)
    employer_counter: Counter[str] = Counter()
    employer_display: dict[str, str] = {}
    for p in relevant_postings:
        key, display = _normalize_employer_name(p.company)
        if not key:
            continue
        employer_counter[key] += 1
        # Prefer the first non-ALL-CAPS / clean display name seen.
        if key not in employer_display or (employer_display[key].isupper() and not display.isupper()):
            employer_display[key] = display
    top_employers = [
        EmployerStat(name=employer_display[k], count=cnt)
        for k, cnt in employer_counter.most_common(10)
    ]

    # Compensation (strictly exclude salary_is_predicted == True)
    predicted_excluded = 0
    salary_filter_excluded = 0
    disclosed_values: list[float] = []
    comp_notes: list[str] = []
    assumptions: list[str] = list(filter_notes)
    annualized_count = 0
    converted_currencies: set[str] = set()

    for p in relevant_postings:
        if p.salary_is_predicted:
            if p.salary_min is not None or p.salary_max is not None:
                predicted_excluded += 1
            continue
        lo, hi = p.salary_min, p.salary_max
        if lo is None and hi is None:
            continue
        raw_mid = (lo + hi) / 2.0 if (lo is not None and hi is not None) else float(lo if lo is not None else hi)  # type: ignore[arg-type]

        posting_cur = (p.currency or target_cur).strip().upper()
        annual_val, heur_note = normalize_salary_annual(raw_mid, posting_cur)
        if heur_note is not None:
            annualized_count += 1
        if posting_cur != target_cur:
            annual_val = convert_currency(annual_val, posting_cur, target_cur)
            converted_currencies.add(posting_cur)

        if filters is not None:
            if filters.salary_min is not None and annual_val < filters.salary_min:
                salary_filter_excluded += 1
                continue
            if filters.salary_max is not None and annual_val > filters.salary_max:
                salary_filter_excluded += 1
                continue
        disclosed_values.append(annual_val)

    if salary_filter_excluded:
        note = f"Excluded {salary_filter_excluded} disclosed salary value(s) outside requested salary bounds."
        comp_notes.append(note)
        assumptions.append(note)

    filtered_vals, outliers_removed = filter_outliers_iqr(disclosed_values)
    disclosed_count = len(filtered_vals)
    disclosure_rate_pct = round((disclosed_count / rel_count) * 100.0, 1) if rel_count else 0.0

    if annualized_count:
        note = f"{annualized_count} non-annual salary figure(s) annualized via heuristics."
        comp_notes.append(note)
        assumptions.append(note)
    if converted_currencies:
        cur_list = ", ".join(sorted(converted_currencies))
        note = f"Converted {cur_list} salaries to {target_cur} using static FX rates."
        comp_notes.append(note)
        assumptions.append(note)
    if outliers_removed:
        comp_notes.append(f"Removed {outliers_removed} outlier(s) via Tukey 1.5*IQR fence.")
    if predicted_excluded:
        comp_notes.append(f"Excluded {predicted_excluded} predicted salary estimate(s).")

    if filtered_vals:
        s_vals = sorted(filtered_vals)
        compensation = CompensationMetrics(
            currency=target_cur,
            period="annual",
            disclosed_count=disclosed_count,
            predicted_excluded_count=predicted_excluded,
            disclosure_rate_pct=disclosure_rate_pct,
            median=round(statistics.median(s_vals)),
            p25=round(_percentile(s_vals, 0.25)),
            p75=round(_percentile(s_vals, 0.75)),
            min_val=round(s_vals[0]),
            max_val=round(s_vals[-1]),
            outliers_removed=outliers_removed,
            notes=comp_notes,
        )
    else:
        compensation = CompensationMetrics(
            currency=target_cur,
            period="annual",
            disclosed_count=0,
            predicted_excluded_count=predicted_excluded,
            disclosure_rate_pct=0.0,
            outliers_removed=outliers_removed,
            notes=comp_notes,
        )

    # Skills: count each canonical skill at most once per posting; strip role & license/degree echoes.
    role_echo = target_role.strip().lower()
    role_echoes = (
        {
            role_echo,
            f"{role_echo} license",
            f"{role_echo} certification",
            f"{role_echo} degree",
        }
        if role_echo
        else set()
    )
    skill_counter: Counter[str] = Counter()
    for pos in range(rel_count):
        seen_in_posting: set[str] = set()
        for raw_skill in skills_by_pos.get(pos, []):
            canon = canonicalize_skill(raw_skill, synonym_map)
            if not canon or canon.lower() in role_echoes:
                continue
            if canon not in seen_in_posting:
                seen_in_posting.add(canon)
                skill_counter[canon] += 1

    top_skills = [
        SkillStat(
            name=name,
            count=cnt,
            pct=round((cnt / rel_count) * 100.0, 1) if rel_count else 0.0,
        )
        for name, cnt in skill_counter.most_common(15)
    ]

    return MarketMetrics(
        indexed_market_count=max(indexed_market_count, total_fetched, 0),
        total_fetched=total_fetched,
        pre_filter_relevant_count=pre_filter_count,
        relevant_postings=rel_count,
        posted_last_7d=posted_7d,
        posted_last_30d=posted_30d,
        freshness_7d_pct=freshness_7d_pct,
        unique_employers=len(employer_counter),
        top_employers=top_employers,
        company_type_breakdown=company_type_breakdown,
        compensation=compensation,
        top_skills=top_skills,
        active_filters=filters.active_summary() if filters is not None else {},
        filter_relaxation=filter_relaxation,
        assumptions=assumptions,
    )
