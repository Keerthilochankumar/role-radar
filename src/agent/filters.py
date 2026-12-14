"""Deterministic location, remote-bleed, experience, recency filtering & re-ranking."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Literal

from src.schemas import FilterRelaxation, JobPosting, SearchFilters

_COUNTRY_LEVEL_LOCATIONS: frozenset[str] = frozenset(
    {
        "",
        "anywhere",
        "remote",
        "global",
        "worldwide",
        "united states",
        "usa",
        "us",
        "u.s.",
        "india",
        "uk",
        "united kingdom",
        "great britain",
        "canada",
        "australia",
        "germany",
        "singapore",
        "france",
        "netherlands",
        "europe",
    }
)

_CITY_ALIASES: dict[str, tuple[str, ...]] = {
    "bangalore": ("bangalore", "bengaluru"),
    "bengaluru": ("bengaluru", "bangalore"),
    "gurgaon": ("gurgaon", "gurugram"),
    "gurugram": ("gurugram", "gurgaon"),
    "mumbai": ("mumbai", "bombay", "navi mumbai", "thane"),
    "bombay": ("mumbai", "bombay"),
    "hyderabad": ("hyderabad", "secunderabad"),
    "secunderabad": ("hyderabad", "secunderabad"),
    "chennai": ("chennai", "madras"),
    "kolkata": ("kolkata", "calcutta"),
    "sf": ("san francisco", "sf"),
    "san francisco": ("san francisco", "sf", "bay area"),
    "nyc": ("new york", "nyc", "brooklyn", "manhattan"),
    "new york": ("new york", "nyc", "brooklyn", "manhattan"),
    "la": ("los angeles", "la"),
    "los angeles": ("los angeles", "la"),
    "dc": ("washington, dc", "washington dc", "washington, d.c."),
    "washington": ("washington", "dc"),
}

_US_STATE_NAMES: dict[str, str] = {
    "al": "alabama",
    "ak": "alaska",
    "az": "arizona",
    "ar": "arkansas",
    "ca": "california",
    "co": "colorado",
    "ct": "connecticut",
    "de": "delaware",
    "fl": "florida",
    "ga": "georgia",
    "hi": "hawaii",
    "id": "idaho",
    "il": "illinois",
    "in": "indiana",
    "ia": "iowa",
    "ks": "kansas",
    "ky": "kentucky",
    "la": "louisiana",
    "me": "maine",
    "md": "maryland",
    "ma": "massachusetts",
    "mi": "michigan",
    "mn": "minnesota",
    "ms": "mississippi",
    "mo": "missouri",
    "mt": "montana",
    "ne": "nebraska",
    "nv": "nevada",
    "nh": "new hampshire",
    "nj": "new jersey",
    "nm": "new mexico",
    "ny": "new york",
    "nc": "north carolina",
    "nd": "north dakota",
    "oh": "ohio",
    "ok": "oklahoma",
    "or": "oregon",
    "pa": "pennsylvania",
    "ri": "rhode island",
    "sc": "south carolina",
    "sd": "south dakota",
    "tn": "tennessee",
    "tx": "texas",
    "ut": "utah",
    "vt": "vermont",
    "va": "virginia",
    "wa": "washington",
    "wv": "west virginia",
    "wi": "wisconsin",
    "wy": "wyoming",
}

_US_STATE_CODES: dict[str, str] = {name: code for code, name in _US_STATE_NAMES.items()}

_CITY_TO_REGIONS: dict[str, tuple[str, ...]] = {
    "chicago": ("il", "illinois"),
    "austin": ("tx", "texas"),
    "dallas": ("tx", "texas"),
    "houston": ("tx", "texas"),
    "bangalore": ("karnataka",),
    "bengaluru": ("karnataka",),
    "hyderabad": ("telangana",),
    "mumbai": ("maharashtra",),
    "pune": ("maharashtra",),
    "gurgaon": ("haryana", "delhi", "ncr"),
    "gurugram": ("haryana", "delhi", "ncr"),
    "chennai": ("tamil nadu",),
    "boise": ("id", "idaho"),
    "seattle": ("wa", "washington"),
    "new york": ("ny", "new york"),
    "san francisco": ("ca", "california"),
    "los angeles": ("ca", "california"),
    "boston": ("ma", "massachusetts"),
    "phoenix": ("az", "arizona"),
    "denver": ("co", "colorado"),
    "atlanta": ("ga", "georgia"),
    "des moines": ("ia", "iowa"),
    "london": ("greater london", "surrey", "berkshire", "hertfordshire", "essex", "kent", "middlesex"),
    "manchester": ("greater manchester", "lancashire", "cheshire"),
    "toronto": ("on", "ontario", "gta"),
    "vancouver": ("bc", "british columbia"),
    "sydney": ("nsw", "new south wales"),
    "melbourne": ("vic", "victoria"),
    "berlin": ("brandenburg",),
    "munich": ("bavaria", "bayern"),
}

_REMOTE_LOCATION_TOKENS: tuple[str, ...] = ("anywhere", "work from home", "remote")


def parse_created_datetime(raw: str) -> datetime | None:
    """Parse an ISO timestamp string into a UTC-aware datetime, or None."""
    if not raw:
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _is_remote_location(posting_location: str) -> bool:
    low = posting_location.strip().lower()
    if not low:
        return False
    return any(tok in low for tok in _REMOTE_LOCATION_TOKENS)


def _target_city(target_location: str) -> str:
    raw = target_location.strip().lower()
    if not raw or raw in _COUNTRY_LEVEL_LOCATIONS:
        return ""
    city = raw.split(",")[0].strip()
    if city in _COUNTRY_LEVEL_LOCATIONS:
        return ""
    return city


def _target_regions(target_location: str, city: str) -> set[str]:
    regions: set[str] = set(_CITY_TO_REGIONS.get(city, ()))
    if "," in target_location:
        tail = target_location.split(",", 1)[1].strip().lower()
        for part in (p.strip() for p in tail.split(",") if p.strip()):
            if part in _COUNTRY_LEVEL_LOCATIONS:
                continue
            regions.add(part)
            if part in _US_STATE_NAMES:
                regions.add(_US_STATE_NAMES[part])
            elif part in _US_STATE_CODES:
                regions.add(_US_STATE_CODES[part])
    return regions


def location_match_tier(
    posting_location: str, target_location: str
) -> Literal["exact", "metro", "none", "mismatch"]:
    """Classify posting_location vs target_location as exact, metro, none, or mismatch."""
    city = _target_city(target_location)
    if not city:
        return "none"
    p_loc = posting_location.strip().lower()
    if not p_loc:
        return "none"
    if _is_remote_location(p_loc):
        return "mismatch"
    aliases = _CITY_ALIASES.get(city, (city,))
    if any(alias in p_loc for alias in aliases):
        return "exact"
    for region in _target_regions(target_location, city):
        if re.search(rf"\b{re.escape(region)}\b", p_loc):
            return "metro"
    return "mismatch"


def location_matches(posting_location: str, target_location: str) -> bool | None:
    """Return True if posting_location matches target city/metro, False on bleed, None to skip."""
    tier = location_match_tier(posting_location, target_location)
    if tier == "none":
        return None
    return tier in {"exact", "metro"}


def experience_matches(
    post_min: int | None,
    post_max: int | None,
    filter_min: int | None,
    filter_max: int | None,
) -> bool | None:
    """Return True if [post_min, post_max] overlaps [filter_min, filter_max], None if unspecified."""
    if post_min is None and post_max is None:
        return None
    p_lo = post_min if post_min is not None else 0
    p_hi = post_max if post_max is not None else 99
    f_lo = filter_min if filter_min is not None else 0
    f_hi = filter_max if filter_max is not None else 99
    return p_lo <= f_hi and f_lo <= p_hi


def employment_type_matches(schedule_type: str, target: str) -> bool | None:
    """Return True if SerpApi schedule_type matches target employment type, else None if unknown."""
    if not schedule_type.strip() or target == "any":
        return None
    low = schedule_type.lower()
    if target == "full_time":
        return "full" in low
    if target == "part_time":
        return "part" in low
    if target == "contract":
        return "contract" in low or "temp" in low or "freelance" in low
    if target == "internship":
        return "intern" in low
    return None


def compute_match_score(
    posting: JobPosting,
    relevance_score: int,
    target_location: str = "",
    filters: SearchFilters | None = None,
    now: datetime | None = None,
) -> int:
    """Deterministic 0–100 composite match score for hybrid re-ranking."""
    ref_now = now or datetime.now(UTC)
    score = round((max(0, min(3, relevance_score)) / 3.0) * 50.0)

    loc_tier = location_match_tier(posting.location, target_location)
    if loc_tier == "exact":
        score += 20
    elif loc_tier == "metro":
        score += 14
    elif loc_tier == "none":
        score += 12

    if filters is not None:
        align = 0
        if filters.employment_type == "any" or employment_type_matches(posting.schedule_type, filters.employment_type) is True:
            align += 5

        if filters.work_mode == "any":
            align += 5
        elif filters.work_mode == "remote":
            hay = f"{posting.title} {posting.location}".lower()
            if posting.work_from_home or "remote" in hay:
                align += 5
        elif filters.work_mode == "onsite":
            if not posting.work_from_home and not _is_remote_location(posting.location):
                align += 5
        elif filters.work_mode == "hybrid":
            hay = f"{posting.title} {posting.description[:400]}".lower()
            if "hybrid" in hay or not _is_remote_location(posting.location):
                align += 5

        has_exp = (
            filters.min_experience_years is not None or filters.max_experience_years is not None
        )
        if not has_exp or (
            experience_matches(
                posting.exp_min_years,
                posting.exp_max_years,
                filters.min_experience_years,
                filters.max_experience_years,
            )
            is True
        ):
            align += 5
        score += align
    else:
        score += 15

    dt = parse_created_datetime(posting.created)
    if dt is not None:
        age_days = (ref_now - dt).total_seconds() / 86400.0
        if age_days <= 14.0:
            score += 10
        elif age_days <= 30.0:
            score += 5
    if (posting.salary_min is not None or posting.salary_max is not None) and not posting.salary_is_predicted:
        score += 5

    return max(0, min(100, score))


def apply_post_filters(
    relevant_postings: list[JobPosting],
    skills_by_pos: dict[int, list[str]],
    filters: SearchFilters | None,
    now: datetime,
    *,
    target_location: str = "",
    enforce_location: bool = True,
) -> tuple[list[JobPosting], dict[int, list[str]], list[str], dict[int, str]]:
    """Apply deterministic SearchFilters + location/remote-bleed guards.

    Returns (kept_postings, kept_skills, notes, excluded_reasons_by_pos).
    """
    city_label = _target_city(target_location).title()
    has_active_filters = filters is not None and bool(filters.active_summary())
    check_location = bool(
        enforce_location
        and city_label
        and (filters is None or filters.work_mode != "remote")
    )
    if not has_active_filters and not check_location:
        return relevant_postings, skills_by_pos, [], {}

    eff = filters if filters is not None else SearchFilters()
    kept_postings: list[JobPosting] = []
    kept_skills: dict[int, list[str]] = {}
    excluded_reasons: dict[int, str] = {}
    notes: list[str] = []
    unspec_exp = 0
    excluded_exp = 0
    excluded_emp = 0
    excluded_ctype = 0
    excluded_mode = 0
    excluded_age = 0
    excluded_loc = 0

    has_exp_filter = (
        eff.min_experience_years is not None or eff.max_experience_years is not None
    )

    for pos, p in enumerate(relevant_postings):
        if eff.company_type != "any" and p.company_type != eff.company_type:
            excluded_ctype += 1
            excluded_reasons[pos] = f"company_type={p.company_type or 'unknown'}"
            continue

        if eff.employment_type != "any":
            emp_ok = employment_type_matches(p.schedule_type, eff.employment_type)
            if emp_ok is False:
                excluded_emp += 1
                excluded_reasons[pos] = f"employment_type={p.schedule_type}"
                continue

        if eff.work_mode == "remote":
            hay = f"{p.title} {p.location} {p.description[:300]}".lower()
            if not p.work_from_home and "remote" not in hay:
                excluded_mode += 1
                excluded_reasons[pos] = "not remote"
                continue
        elif eff.work_mode == "onsite":
            if p.work_from_home or _is_remote_location(p.location):
                excluded_mode += 1
                excluded_reasons[pos] = "remote bleed (onsite)"
                continue
        elif eff.work_mode == "hybrid" and _is_remote_location(p.location):
            hay = f"{p.title} {p.description[:400]}".lower()
            if "hybrid" not in hay:
                excluded_mode += 1
                excluded_reasons[pos] = "remote bleed (hybrid)"
                continue

        if check_location:
            loc_ok = location_matches(p.location, target_location)
            if loc_ok is False:
                excluded_loc += 1
                excluded_reasons[pos] = f"outside {city_label} ({p.location})"
                continue

        if has_exp_filter:
            exp_ok = experience_matches(
                p.exp_min_years,
                p.exp_max_years,
                eff.min_experience_years,
                eff.max_experience_years,
            )
            if exp_ok is None:
                unspec_exp += 1
            elif not exp_ok:
                excluded_exp += 1
                excluded_reasons[pos] = "experience mismatch"
                continue

        if filters is not None:
            dt = parse_created_datetime(p.created)
            if dt is not None and (now - dt).total_seconds() / 86400.0 > float(eff.max_days_old):
                excluded_age += 1
                excluded_reasons[pos] = f"older than {eff.max_days_old}d"
                continue

        new_idx = len(kept_postings)
        kept_postings.append(p)
        kept_skills[new_idx] = skills_by_pos.get(pos, [])

    if excluded_ctype:
        notes.append(f"Filtered out {excluded_ctype} posting(s) outside company_type={eff.company_type}.")
    if excluded_emp:
        notes.append(f"Filtered out {excluded_emp} posting(s) outside employment_type={eff.employment_type}.")
    if excluded_mode:
        notes.append(f"Filtered out {excluded_mode} posting(s) for work_mode={eff.work_mode} (remote bleed guard).")
    if excluded_loc:
        notes.append(f"Filtered out {excluded_loc} out-of-area/remote-bleed posting(s) outside {city_label}.")
    if excluded_exp:
        notes.append(
            f"Filtered out {excluded_exp} posting(s) outside experience range "
            f"{eff.min_experience_years if eff.min_experience_years is not None else 0}–"
            f"{f'{eff.max_experience_years}y' if eff.max_experience_years is not None else '+'}."
        )
    if unspec_exp:
        notes.append(f"{unspec_exp} posting(s) did not specify years of experience and were retained.")
    if excluded_age:
        notes.append(f"Filtered out {excluded_age} posting(s) older than {eff.max_days_old} days.")

    return kept_postings, kept_skills, notes, excluded_reasons


def apply_post_filters_with_relaxation(
    raw_relevant: list[JobPosting],
    raw_skills_by_pos: dict[int, list[str]],
    filters: SearchFilters | None,
    now: datetime,
    *,
    target_location: str = "",
    allow_relaxation: bool = True,
    min_target_sample: int = 5,
) -> tuple[list[JobPosting], dict[int, list[str]], list[str], FilterRelaxation | None, dict[int, str]]:
    """Apply strict filters + bleed guard, then progressively relax secondary filters when sparse."""
    strict_postings, strict_skills, strict_notes, strict_excl = apply_post_filters(
        raw_relevant,
        raw_skills_by_pos,
        filters,
        now,
        target_location=target_location,
        enforce_location=True,
    )
    pre_filter_count = len(raw_relevant)
    city_label = _target_city(target_location).title()
    has_any_rule = bool(
        (filters is not None and filters.active_summary())
        or (city_label and (filters is None or filters.work_mode != "remote"))
    )
    if not allow_relaxation or not has_any_rule or pre_filter_count == 0:
        return strict_postings, strict_skills, strict_notes, None, strict_excl

    strict_count = len(strict_postings)
    needs_relaxation = (strict_count == 0 and pre_filter_count >= 1) or (
        strict_count < min_target_sample and pre_filter_count >= min_target_sample
    )
    if not needs_relaxation:
        return strict_postings, strict_skills, strict_notes, None, strict_excl

    target = min(min_target_sample, pre_filter_count)
    working = (filters or SearchFilters()).model_copy()
    enforce_loc = True
    changes: list[str] = []
    relaxed_keys: dict[str, str] = {}
    best_p, best_s, best_n, best_excl = strict_postings, strict_skills, strict_notes, strict_excl

    def _try_step(updated: SearchFilters, *, use_loc: bool) -> int:
        nonlocal best_p, best_s, best_n, best_excl
        cand_p, cand_s, cand_n, cand_excl = apply_post_filters(
            raw_relevant,
            raw_skills_by_pos,
            updated,
            now,
            target_location=target_location,
            enforce_location=use_loc,
        )
        best_p, best_s, best_n, best_excl = cand_p, cand_s, cand_n, cand_excl
        return len(cand_p)

    # Step 1: Widen date window first (e.g. 7d -> 30d -> 90d).
    orig_days = working.max_days_old
    for new_days in (30, 90):
        if len(best_p) >= target:
            break
        if working.max_days_old < new_days:
            working = working.model_copy(update={"max_days_old": new_days})
            count = _try_step(working, use_loc=enforce_loc)
            if count > strict_count or new_days == 90:
                if changes and changes[-1].startswith("Posted Within:"):
                    changes[-1] = f"Posted Within: {orig_days} days → {new_days} days"
                else:
                    changes.append(f"Posted Within: {orig_days} days → {new_days} days")
                relaxed_keys["max_days_old"] = f"{orig_days}d → {new_days}d"

    # Steps 2-4: Relax company_type, employment_type, work_mode (never role/exp years).
    for field_name, label in (
        ("company_type", "Company Type"),
        ("employment_type", "Role Type"),
        ("work_mode", "Work Mode"),
    ):
        if len(best_p) >= target:
            break
        orig_val = str(getattr(working, field_name))
        if orig_val != "any":
            working = working.model_copy(update={field_name: "any"})
            _try_step(working, use_loc=enforce_loc)
            changes.append(f"{label}: {orig_val} → any")
            relaxed_keys[field_name] = f"{orig_val} → any"

    # Step 5: Relax city boundary last so sparse niche cities never starve.
    if len(best_p) < target and city_label and enforce_loc:
        enforce_loc = False
        _try_step(working, use_loc=False)
        changes.append(f"Location Scope: {city_label} → Metro / Remote")
        relaxed_keys["location"] = f"{city_label} → Metro / Remote"

    if len(best_p) <= strict_count:
        return strict_postings, strict_skills, strict_notes, None, strict_excl

    reason = (
        f"Strict filters matched only {strict_count} posting"
        f"{'' if strict_count == 1 else 's'} out of {pre_filter_count} relevant "
        "postings in the market."
    )
    relaxation = FilterRelaxation(
        strict_match_count=strict_count,
        expanded_match_count=len(best_p),
        reason=reason,
        changes=changes,
        relaxed_keys=relaxed_keys,
    )
    summary_note = (
        f"Narrow filter fallback: strict filters matched {strict_count}/{pre_filter_count} "
        f"relevant postings; expanded {', '.join(changes)} to analyze {len(best_p)} postings."
    )
    return best_p, best_s, [summary_note, *best_n], relaxation, best_excl
