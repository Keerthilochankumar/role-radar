"""Deterministic confidence tags, brief grounding verification, and prose auditing."""

from __future__ import annotations

import re

from src.schemas import ConfidenceTag, MarketBrief, MarketMetrics, OutlookLabel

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


def verify_brief_grounding(brief: MarketBrief, metrics: MarketMetrics) -> MarketBrief:
    """Enforce deterministic confidence tags, clamped counts, outlook sanity, and metrics."""
    verified_insights = []
    for ins in brief.insights:
        is_comp = _is_comp_category(ins.category)
        upper_bound = (
            metrics.compensation.disclosed_count if is_comp else metrics.relevant_postings
        )
        clamped_count = max(0, min(ins.supporting_postings_count, upper_bound))
        verified_insights.append(
            ins.model_copy(
                update={
                    "supporting_postings_count": clamped_count,
                    "confidence": compute_confidence(clamped_count, is_comp=is_comp),
                }
            )
        )

    # Guardrail: tiny samples (< 5 postings) should never be labeled "Favourable".
    outlook = brief.hiring_outlook
    if metrics.relevant_postings < 5 and outlook.label == "Favourable":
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
