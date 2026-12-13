"""Deterministic confidence tags, brief grounding verification, and prose auditing."""

from __future__ import annotations

import re

from src.schemas import ConfidenceTag, Insight, MarketBrief, MarketMetrics, OutlookLabel

_PROSE_NUMBER_RE: re.Pattern[str] = re.compile(
    r"(?P<symbol>\$|£|€|₹|USD\s*|GBP\s*|EUR\s*|INR\s*|CAD\s*|AUD\s*|SGD\s*)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(?P<suffix>k|m|lpa|lakhs?|lakh)\b)?",
    re.IGNORECASE,
)
_PROSE_PCT_RE: re.Pattern[str] = re.compile(r"\b(\d+(?:\.\d+)?)\s*%")
_LEAKED_SNAKE_KEYS: tuple[str, ...] = (
    "indexed_market_count",
    "pre_filter_relevant_count",
    "total_fetched",
    "relevant_postings",
)
_BACKWARDS_POSTINGS_RE: re.Pattern[str] = re.compile(
    r"\b(?:competing|sourcing|hiring|recruiting)\s+(?:for|from)\b[^.]{0,60}\bpostings\b",
    re.IGNORECASE,
)


def compute_confidence(count: int, is_comp: bool = False) -> ConfidenceTag:
    """Assign deterministic confidence tag from supporting posting count."""
    if is_comp:
        if count >= 15:
            return "High"
        if count >= 5:
            return "Medium"
        return "Low"
    if count >= 40:
        return "High"
    if count >= 15:
        return "Medium"
    return "Low"


def _is_comp_category(category: str) -> bool:
    low = category.lower()
    return any(tok in low for tok in ("comp", "salary", "pay"))


def _is_skills_category(category: str) -> bool:
    return "skill" in category.lower()


def _is_demand_category(category: str) -> bool:
    low = category.lower()
    return any(tok in low for tok in ("demand", "velocity", "fresh", "volume", "supply", "market"))


def ensure_core_insights(insights: list[Insight], metrics: MarketMetrics) -> list[Insight]:
    """Ensure Demand & Velocity, Compensation, and Top Skills insights exist when data allows."""
    if metrics.relevant_postings <= 0:
        return list(insights)

    result = list(insights)
    rel = metrics.relevant_postings
    if not any(_is_demand_category(i.category) for i in result):
        result.insert(
            0,
            Insight(
                category="Demand & Velocity",
                statement=(
                    f"{rel} matching posting{'s' if rel != 1 else ''} across "
                    f"{metrics.unique_employers} unique employer{'s' if metrics.unique_employers != 1 else ''}, "
                    f"with {metrics.posted_last_7d} added in the last 7 days and "
                    f"{metrics.posted_last_30d} in the last 30 days."
                ),
                confidence=compute_confidence(rel, is_comp=False),
                supporting_postings_count=rel,
            ),
        )

    if not any(_is_comp_category(i.category) for i in result):
        comp = metrics.compensation
        if comp.disclosed_count > 0 and comp.median is not None:
            comp_stmt = (
                f"{comp.disclosed_count} of {rel} matching postings disclose pay "
                f"({comp.disclosure_rate_pct:.1f}% disclosure rate), with a median of "
                f"{comp.currency} {round(comp.median):,} annual."
            )
        else:
            comp_stmt = f"0 of {rel} matching postings disclose salary information (0.0% disclosure rate)."
        result.append(
            Insight(
                category="Compensation",
                statement=comp_stmt,
                confidence=compute_confidence(comp.disclosed_count, is_comp=True),
                supporting_postings_count=comp.disclosed_count,
            )
        )

    if metrics.top_skills and not any(_is_skills_category(i.category) for i in result):
        top3 = metrics.top_skills[:3]
        lead = top3[0]
        skills_text = ", ".join(f"{s.name} ({s.count}/{rel}, {s.pct:.1f}%)" for s in top3)
        result.append(
            Insight(
                category="Top Skills",
                statement=f"Top requested skills include {skills_text}.",
                confidence=compute_confidence(lead.count, is_comp=False),
                supporting_postings_count=lead.count,
            )
        )
    return result


def verify_brief_grounding(brief: MarketBrief, metrics: MarketMetrics) -> MarketBrief:
    """Enforce deterministic confidence tags, clamped counts, outlook sanity, and metrics."""
    max_skill_count = max((s.count for s in metrics.top_skills), default=metrics.relevant_postings)
    verified_insights = []
    for ins in brief.insights:
        is_comp = _is_comp_category(ins.category)
        if is_comp:
            upper_bound = metrics.compensation.disclosed_count
        elif _is_skills_category(ins.category) and metrics.top_skills:
            upper_bound = max_skill_count
        else:
            upper_bound = metrics.relevant_postings
        clamped_count = max(0, min(ins.supporting_postings_count, upper_bound))
        verified_insights.append(
            ins.model_copy(
                update={
                    "supporting_postings_count": clamped_count,
                    "confidence": compute_confidence(clamped_count, is_comp=is_comp),
                }
            )
        )

    # Guardrail: tiny samples (< 5 postings) should never be labeled "Favourable"; 0 is "Hard to fill".
    outlook = brief.hiring_outlook
    if metrics.relevant_postings == 0 and outlook.label != "Hard to fill":
        reason = outlook.reason.rstrip(". ")
        outlook = outlook.model_copy(
            update={
                "label": "Hard to fill",
                "reason": f"{reason}. (Zero matching postings under active filters.)",
            }
        )
    elif metrics.relevant_postings < 5 and outlook.label == "Favourable":
        downgraded: OutlookLabel = "Hard to fill" if metrics.relevant_postings <= 2 else "Competitive"
        reason = outlook.reason.rstrip(". ")
        outlook = outlook.model_copy(
            update={
                "label": downgraded,
                "reason": (
                    f"{reason}. (Adjusted from Favourable due to thin sample size: "
                    f"{metrics.relevant_postings} matching posting(s).)"
                ),
            }
        )

    updated_notes = brief.run_notes.model_copy(
        update={
            "indexed_market_count": metrics.indexed_market_count,
            "total_fetched": metrics.total_fetched,
            "postings_analyzed": metrics.relevant_postings,
            "predicted_salaries_excluded": metrics.compensation.predicted_excluded_count,
        }
    )
    return brief.model_copy(
        update={
            "hiring_outlook": outlook,
            "insights": verified_insights,
            "run_notes": updated_notes,
            "metrics": metrics,
        }
    )


def _expand_prose_number(raw_num: str, suffix: str | None) -> float | None:
    try:
        value = float(raw_num.replace(",", ""))
    except ValueError:
        return None
    suf = (suffix or "").strip().lower()
    if suf == "k":
        return value * 1_000.0
    if suf == "m":
        return value * 1_000_000.0
    if suf in {"lpa", "lakh", "lakhs"}:
        return value * 100_000.0
    return value


def _matches_allowed(val: float, allowed: list[float], *, scaled: bool) -> bool:
    for ref in allowed:
        if ref == 0:
            if val == 0:
                return True
            continue
        tol = 0.05 if scaled else 0.015
        if abs(val - ref) / abs(ref) <= tol or abs(val - ref) <= 1.0:
            return True
    return False


def audit_prose_numbers(brief: MarketBrief, metrics: MarketMetrics) -> list[str]:
    """Scan brief prose for ungrounded amounts, percentages, or leaked JSON field names."""
    comp = metrics.compensation
    allowed_raw: list[float | None] = [
        float(metrics.indexed_market_count),
        float(metrics.total_fetched),
        float(metrics.pre_filter_relevant_count),
        float(metrics.relevant_postings),
        float(metrics.posted_last_7d),
        float(metrics.posted_last_30d),
        float(metrics.unique_employers),
        float(comp.disclosed_count),
        float(comp.predicted_excluded_count),
        comp.median,
        comp.p25,
        comp.p75,
        comp.min_val,
        comp.max_val,
        *(float(e.count) for e in metrics.top_employers),
        *(float(s.count) for s in metrics.top_skills),
    ]
    allowed = [v for v in allowed_raw if v is not None]
    allowed_pcts: list[float] = [
        0.0,
        100.0,
        metrics.freshness_7d_pct,
        comp.disclosure_rate_pct,
        *(s.pct for s in metrics.top_skills),
        *(c.pct for c in metrics.company_type_breakdown),
    ]

    targets: list[tuple[str, str]] = [("summary", brief.summary)]
    if brief.hiring_outlook.reason:
        targets.append(("hiring_outlook.reason", brief.hiring_outlook.reason))
    for idx, ins in enumerate(brief.insights):
        targets.append((f"insight[{idx}]", ins.statement))

    warnings: list[str] = []
    seen: set[tuple[str, str]] = set()
    for label, text in targets:
        if not text:
            continue
        for match in _PROSE_NUMBER_RE.finditer(text):
            symbol = match.group("symbol")
            raw_num = match.group("num")
            suffix = match.group("suffix")
            val = _expand_prose_number(raw_num, suffix)
            if val is None:
                continue
            if not symbol and val < 1_000.0:
                continue
            token = match.group(0).strip()
            if _matches_allowed(val, allowed, scaled=bool(suffix)):
                continue
            key = (label, token)
            if key not in seen:
                seen.add(key)
                warnings.append(
                    f"Ungrounded number '{token}' in {label} does not match verified metrics."
                )

        for pct_match in _PROSE_PCT_RE.finditer(text):
            try:
                pct_val = float(pct_match.group(1))
            except ValueError:
                continue
            if any(abs(pct_val - ref) <= 0.5 for ref in allowed_pcts):
                continue
            pct_tok = pct_match.group(0).strip()
            key = (label, pct_tok)
            if key not in seen:
                seen.add(key)
                warnings.append(
                    f"Ungrounded percentage '{pct_tok}' in {label} does not match verified metrics."
                )

        if _BACKWARDS_POSTINGS_RE.search(text):
            key = (label, "backwards_postings")
            if key not in seen:
                seen.add(key)
                warnings.append(
                    f"Backwards labor-market phrasing in {label}: employers compete for candidates/talent, not postings."
                )

        if label == "summary" or label.startswith("insight["):
            for leaked in _LEAKED_SNAKE_KEYS:
                if leaked in text:
                    key = (label, leaked)
                    if key not in seen:
                        seen.add(key)
                        warnings.append(
                            f"Raw schema field '{leaked}' leaked into {label} prose."
                        )

    return warnings
