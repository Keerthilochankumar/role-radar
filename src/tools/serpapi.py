"""Async SerpApi Google Jobs client with salary, date, and experience parsing."""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from src.config import get_settings
from src.schemas import JobPosting

SERPAPI_URL = "https://serpapi.com/search.json"

COUNTRY_TO_CURRENCY: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "uk": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

# ponytail: module-level semaphore caps concurrent SerpApi calls to protect rate limits
_SERPAPI_SEMAPHORE = asyncio.Semaphore(3)

_CURRENCY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("A$", "AUD"),
    ("C$", "CAD"),
    ("S$", "SGD"),
    ("NZ$", "NZD"),
    ("R$", "BRL"),
    ("US$", "USD"),
    ("₹", "INR"),
    ("RS.", "INR"),
    ("RS ", "INR"),
    ("INR", "INR"),
    ("£", "GBP"),
    ("GBP", "GBP"),
    ("€", "EUR"),
    ("EUR", "EUR"),
    ("$", "USD"),
    ("USD", "USD"),
)

_NUMBER_RE = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(t|k|m|lpa|lakhs?|lakh|l)?\b",
    re.IGNORECASE,
)

_PERIOD_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"\b(an?\s+hour|per\s+hour|/\s*hr|/\s*hour|hourly)\b", re.IGNORECASE), 2080.0),
    (re.compile(r"\b(a\s+day|per\s+day|/\s*day|daily)\b", re.IGNORECASE), 260.0),
    (re.compile(r"\b(a\s+week|per\s+week|/\s*wk|/\s*week|weekly)\b", re.IGNORECASE), 52.0),
    (re.compile(r"\b(a\s+month|per\s+month|/\s*mo|/\s*month|monthly)\b", re.IGNORECASE), 12.0),
    (
        re.compile(
            r"\b(a\s+year|per\s+year|/\s*yr|/\s*year|yearly|annual(?:ly)?|lpa)\b",
            re.IGNORECASE,
        ),
        1.0,
    ),
)

_RELATIVE_DATE_RE = re.compile(
    r"(\d+)\s*\+?\s*(minute|min|hour|hr|day|week|wk|month|mo)s?\s+ago",
    re.IGNORECASE,
)

_EXP_RANGE_RE = re.compile(
    r"\b(\d{1,2})\s*(?:[-–—]|to)\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_EXP_MIN_RE = re.compile(
    r"(?:\b(?:minimum|min\.?|at\s+least|over|more\s+than)\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b"
    r"|\b(\d{1,2})\s*\+\s*(?:years?|yrs?)\b)",
    re.IGNORECASE,
)
_EXP_EXACT_RE = re.compile(
    r"\b(\d{1,2})\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp)\b",
    re.IGNORECASE,
)

_EMPLOYMENT_KEYWORDS: dict[str, str] = {
    "full_time": "full time",
    "contract": "contract",
    "part_time": "part time",
    "internship": "internship",
}
_WORK_MODE_KEYWORDS: dict[str, str] = {
    "remote": "remote",
    "hybrid": "hybrid",
    "onsite": "on-site",
}
_EXPERIENCE_KEYWORDS: dict[str, str] = {
    "entry": "entry level junior",
    "mid": "mid level",
    "senior": "senior",
    "lead_staff": "staff lead principal",
}


def _is_retryable_error(exc: BaseException) -> bool:
    """Retry only on timeouts, transport errors, HTTP 429, and HTTP 5xx."""
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or 500 <= status < 600
    return False


@retry(
    retry=retry_if_exception(_is_retryable_error),
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=0.5, max=6.0),
    reraise=True,
)
async def _get_json_with_retry(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    response = await client.get(url, params=params)
    response.raise_for_status()
    data = response.json()
    return data if isinstance(data, dict) else {}


def _detect_currency(text: str, default_currency: str) -> str:
    upper = text.upper()
    for token, code in _CURRENCY_PREFIXES:
        if token in upper:
            return code
    return default_currency.strip().upper() or "USD"


def _detect_period_multiplier(text: str) -> float | None:
    for pattern, mult in _PERIOD_PATTERNS:
        if pattern.search(text):
            return mult
    return None


def _suffix_multiplier(suffix: str) -> float:
    low = suffix.lower()
    if low in {"k", "t"}:
        return 1_000.0
    if low == "m":
        return 1_000_000.0
    if low in {"l", "lpa", "lakh", "lakhs"}:
        return 100_000.0
    return 1.0


def parse_salary_text(
    raw: str,
    default_currency: str = "USD",
) -> tuple[float | None, float | None, str]:
    """Parse Google Jobs free-text salary strings into annualized (min, max, currency)."""
    text = (raw or "").strip()
    if not text:
        return None, None, default_currency.strip().upper() or "USD"

    currency = _detect_currency(text, default_currency)
    normalized = text.replace("–", "-").replace("—", "-")
    raw_pairs: list[tuple[float, str]] = []

    for match in _NUMBER_RE.finditer(normalized):
        num_str, suffix = match.group(1), (match.group(2) or "").lower()
        try:
            val = float(num_str.replace(",", ""))
        except ValueError:
            continue
        raw_pairs.append((val, suffix))

    if not raw_pairs:
        return None, None, currency

    if len(raw_pairs) >= 2 and not raw_pairs[0][1] and raw_pairs[1][1]:
        raw_pairs[0] = (raw_pairs[0][0], raw_pairs[1][1])

    period_mult = _detect_period_multiplier(normalized) or 1.0
    values = [val * _suffix_multiplier(suffix) * period_mult for val, suffix in raw_pairs]

    if len(values) == 1:
        return values[0], values[0], currency
    lo, hi = values[0], values[1]
    if lo > hi:
        lo, hi = hi, lo
    return lo, hi, currency


def parse_relative_date(raw: str, *, now: datetime | None = None) -> str:
    """Convert Google Jobs relative timestamps (e.g. '3 days ago') to ISO-8601 UTC."""
    text = (raw or "").strip().lower()
    if not text:
        return ""

    ref = now or datetime.now(UTC)
    if "today" in text or "just posted" in text:
        return ref.isoformat().replace("+00:00", "Z")
    if "yesterday" in text:
        return (ref - timedelta(days=1)).isoformat().replace("+00:00", "Z")

    match = _RELATIVE_DATE_RE.search(text)
    if not match:
        return ""

    amount = int(match.group(1))
    unit = match.group(2)
    if unit in {"minute", "min"}:
        delta = timedelta(minutes=amount)
    elif unit in {"hour", "hr"}:
        delta = timedelta(hours=amount)
    elif unit == "day":
        delta = timedelta(days=amount)
    elif unit in {"week", "wk"}:
        delta = timedelta(weeks=amount)
    else:
        delta = timedelta(days=amount * 30)

    return (ref - delta).isoformat().replace("+00:00", "Z")


def parse_experience_years(text: str) -> tuple[int | None, int | None]:
    """Extract (min_years, max_years) from job description text."""
    if not text:
        return None, None

    range_match = _EXP_RANGE_RE.search(text)
    if range_match:
        lo, hi = int(range_match.group(1)), int(range_match.group(2))
        if 0 <= lo <= 30 and 0 <= hi <= 30:
            return (lo, hi) if lo <= hi else (hi, lo)

    min_match = _EXP_MIN_RE.search(text)
    if min_match:
        raw_val = min_match.group(1) or min_match.group(2)
        if raw_val is not None:
            val = int(raw_val)
            if 0 <= val <= 30:
                return val, None

    exact_match = _EXP_EXACT_RE.search(text)
    if exact_match:
        val = int(exact_match.group(1))
        if 0 <= val <= 30:
            return val, val

    return None, None


def _build_description(item: dict[str, Any]) -> str:
    """Put Qualifications/Responsibilities highlights FIRST so skill extraction never loses them."""
    quals: list[str] = []
    resps: list[str] = []
    others: list[str] = []

    highlights = item.get("job_highlights")
    if isinstance(highlights, list):
        for section in highlights:
            if not isinstance(section, dict):
                continue
            items = section.get("items")
            if isinstance(items, list) and items:
                title = str(section.get("title") or "").strip()
                joined = " ".join(str(x).strip() for x in items if str(x).strip())
                if not joined:
                    continue
                line = f"{title}: {joined}" if title else joined
                low_title = title.lower()
                if "qualif" in low_title or "skill" in low_title or "require" in low_title:
                    quals.append(line)
                elif "responsib" in low_title or "duties" in low_title:
                    resps.append(line)
                else:
                    others.append(line)

    parts = [*quals, *resps, *others]
    base = str(item.get("description") or "").strip()
    if base:
        parts.append(base)
    return "\n".join(parts)


def _extract_redirect_url(item: dict[str, Any]) -> str:
    share_link = str(item.get("share_link") or "").strip()
    if share_link:
        return share_link
    apply_options = item.get("apply_options")
    if isinstance(apply_options, list):
        for opt in apply_options:
            if isinstance(opt, dict) and opt.get("link"):
                return str(opt["link"]).strip()
    return ""


def _parse_serpapi_posting(item: dict[str, Any], country_code: str) -> JobPosting:
    """Normalize a single SerpApi google_jobs result dict into a JobPosting."""
    ext = item.get("detected_extensions")
    ext_dict = ext if isinstance(ext, dict) else {}

    default_currency = COUNTRY_TO_CURRENCY.get(country_code, "USD")
    salary_min, salary_max, currency = parse_salary_text(
        str(ext_dict.get("salary") or ""),
        default_currency=default_currency,
    )
    created = parse_relative_date(str(ext_dict.get("posted_at") or ""))
    description = _build_description(item)
    exp_min, exp_max = parse_experience_years(f"{item.get('title', '')}\n{description}")

    job_id = str(item.get("job_id") or "").strip()
    if not job_id:
        title = str(item.get("title") or "")
        company = str(item.get("company_name") or "")
        loc = str(item.get("location") or "")
        job_id = f"serpapi:{company}:{title}:{loc}".lower()

    return JobPosting(
        id=job_id,
        title=str(item.get("title") or "").strip(),
        company=str(item.get("company_name") or "").strip(),
        location=str(item.get("location") or "").strip(),
        country_code=country_code,
        description=description,
        created=created,
        redirect_url=_extract_redirect_url(item),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=False,
        currency=currency,
        schedule_type=str(ext_dict.get("schedule_type") or "").strip(),
        work_from_home=bool(ext_dict.get("work_from_home", False)),
        exp_min_years=exp_min,
        exp_max_years=exp_max,
    )


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def dedupe_postings(existing: list[JobPosting], new: list[JobPosting]) -> list[JobPosting]:
    """Merge existing and new postings, deduplicating by id or normalized (company, title, location)."""
    merged: list[JobPosting] = []
    seen_ids: set[str] = set()
    seen_tuples: set[tuple[str, str, str]] = set()

    for posting in [*existing, *new]:
        pid = posting.id.strip()
        key = (_norm_key(posting.company), _norm_key(posting.title), _norm_key(posting.location))
        if (pid and pid in seen_ids) or key in seen_tuples:
            continue
        if pid:
            seen_ids.add(pid)
        seen_tuples.add(key)
        merged.append(posting)

    return merged


def _enrich_query(
    query: str,
    *,
    employment_type: str = "any",
    work_mode: str = "any",
    experience_level: str = "any",
) -> str:
    """Append active filter keywords into q (avoids deprecated SerpApi chips/ltype params)."""
    base = query.strip() or "software engineer"
    lowered = base.lower()
    extras: list[str] = []

    emp_kw = _EMPLOYMENT_KEYWORDS.get(employment_type)
    if emp_kw and emp_kw not in lowered:
        extras.append(emp_kw)
    mode_kw = _WORK_MODE_KEYWORDS.get(work_mode)
    if mode_kw and mode_kw.replace("-", "") not in lowered.replace("-", ""):
        extras.append(mode_kw)
    exp_kw = _EXPERIENCE_KEYWORDS.get(experience_level)
    if exp_kw and not any(tok in lowered for tok in exp_kw.split()):
        extras.append(exp_kw.split()[0])

    return " ".join([base, *extras]).strip()


async def fetch_serpapi_jobs(
    query: str,
    location: str = "",
    country: str = "us",
    max_days_old: int | None = None,
    max_pages: int | None = None,
    *,
    employment_type: str = "any",
    work_mode: str = "any",
    experience_level: str = "any",
    distance_km: int | None = None,
    api_key: str | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Fetch Google Jobs postings via SerpApi with next_page_token pagination.

    Returns {'count', 'results', 'warning'} without raising on HTTP/timeout errors.
    """
    settings = get_settings()
    resolved_key = api_key if api_key is not None else settings.serpapi_api_key
    timeout = timeout_seconds if timeout_seconds is not None else settings.serpapi_timeout_seconds
    pages_cap = max(1, max_pages if max_pages is not None else settings.serpapi_max_pages)
    country_code = (country or "us").strip().lower()

    if not resolved_key:
        return {
            "count": 0,
            "results": [],
            "warning": "Missing SERPAPI_API_KEY in environment.",
        }

    enriched_q = _enrich_query(
        query,
        employment_type=employment_type,
        work_mode=work_mode,
        experience_level=experience_level,
    )

    base_params: dict[str, Any] = {
        "engine": "google_jobs",
        "q": enriched_q,
        "api_key": resolved_key,
        "gl": country_code,
        "hl": "en",
    }
    if location.strip():
        base_params["location"] = location.strip()
    if distance_km is not None and distance_km > 0:
        base_params["lrad"] = str(int(distance_km))

    postings: list[JobPosting] = []
    next_token: str | None = None
    warning: str | None = None

    try:
        async with _SERPAPI_SEMAPHORE, httpx.AsyncClient(timeout=timeout) as client:
            retried_location_in_q = False
            for page_idx in range(pages_cap):
                params = dict(base_params)
                if next_token:
                    params["next_page_token"] = next_token

                try:
                    payload = await _get_json_with_retry(client, SERPAPI_URL, params)
                except httpx.HTTPStatusError as exc:
                    if (
                        exc.response.status_code == 400
                        and page_idx == 0
                        and not retried_location_in_q
                        and "location" in base_params
                    ):
                        loc_text = str(base_params.pop("location")).strip()
                        if loc_text and loc_text.lower() not in str(base_params["q"]).lower():
                            base_params["q"] = f"{base_params['q']} {loc_text}".strip()
                        retried_location_in_q = True
                        payload = await _get_json_with_retry(client, SERPAPI_URL, dict(base_params))
                    else:
                        raise
                if payload.get("error"):
                    err_msg = str(payload["error"])
                    if "hasn't returned any results" in err_msg.lower():
                        break
                    warning = f"SerpApi error: {err_msg}"
                    break

                raw_results = payload.get("jobs_results") or []
                for item in raw_results:
                    if isinstance(item, dict):
                        postings.append(_parse_serpapi_posting(item, country_code))

                pagination = payload.get("serpapi_pagination")
                if isinstance(pagination, dict) and pagination.get("next_page_token"):
                    next_token = str(pagination["next_page_token"])
                else:
                    break
    except httpx.HTTPStatusError as exc:
        warning = f"SerpApi returned HTTP {exc.response.status_code} for {country_code}."
    except httpx.TimeoutException:
        warning = f"SerpApi request timed out after {timeout:.1f}s for {country_code}."
    except httpx.HTTPError as exc:
        warning = f"SerpApi request failed: {exc}"

    return {
        "count": len(postings),
        "results": postings,
        "warning": warning,
    }


async def fetch_serpapi_web_search(
    query: str,
    country: str = "us",
    num_results: int = 5,
    api_key: str | None = None,
    timeout_seconds: float | None = None,
) -> tuple[str, list[str], str | None]:
    """Run a single SerpApi standard Google web search (`engine=google`) as backup.

    Returns (compact_snippets_text, source_urls, warning_or_none) without raising.
    """
    settings = get_settings()
    resolved_key = api_key if api_key is not None else settings.serpapi_api_key
    timeout = timeout_seconds if timeout_seconds is not None else settings.serpapi_timeout_seconds
    country_code = (country or "us").strip().lower()

    if not resolved_key:
        return "", [], "Missing SERPAPI_API_KEY for web search backup."

    params: dict[str, Any] = {
        "engine": "google",
        "q": query.strip() or "job market salary skills",
        "api_key": resolved_key,
        "gl": country_code,
        "hl": "en",
        "num": max(1, min(num_results, 10)),
    }

    lines: list[str] = []
    sources: list[str] = []
    try:
        async with _SERPAPI_SEMAPHORE, httpx.AsyncClient(timeout=timeout) as client:
            payload = await _get_json_with_retry(client, SERPAPI_URL, params)
            if payload.get("error"):
                return "", [], f"SerpApi web search error: {payload['error']}"
            for item in (payload.get("organic_results") or [])[:num_results]:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "").strip()
                snippet = str(item.get("snippet") or "").strip()
                link = str(item.get("link") or "").strip()
                if title or snippet:
                    lines.append(f"- {title}: {snippet}".strip(": "))
                if link and link not in sources:
                    sources.append(link)
    except httpx.HTTPStatusError as exc:
        return "", [], f"SerpApi web search returned HTTP {exc.response.status_code}."
    except httpx.TimeoutException:
        return "", [], f"SerpApi web search timed out after {timeout:.1f}s."
    except httpx.HTTPError as exc:
        return "", [], f"SerpApi web search failed: {exc}"

    return "\n".join(lines), sources, None
