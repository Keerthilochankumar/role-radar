# Talent Market Scout — Design Write-Up

## 1. Architecture & Why I Built It This Way

I chose an explicit **LangGraph `StateGraph`** with a typed `ScoutState`, a separate runtime `Context` (`user_id`, `require_plan_approval`, `max_postings_cap`), and reducers (`merge_token_usage`, `merge_latencies`, `operator.add`) for parallel `Send("analyze_batch", ...)` branches.

The central design bet is **LLMs for ambiguity and extraction, pure Python for every number**:
- **Why not let the LLM compute stats?** In early trials, LLMs invented rounded salaries, misstated percentages (e.g., calling `3/5` `"80.0%"`), and inflated `1/1` into market-wide claims. Moving all math (`metrics.py`), filtering/re-ranking (`filters.py`), and confidence enforcement (`grounding.py`) into deterministic Python eliminated arithmetic hallucinations while keeping the brief prompt small.
- **Why 3-tier model routing (`llm.py`)?** Batch JD extraction accounts for ~75% of input tokens. Routing extraction/planning to **`gemini-3.5-flash-lite`** and keeping **`gemini-2.5-flash`** for ambiguity detection, executive prose, and failover cuts cost roughly in half (~`$0.001–$0.002`/brief) without sacrificing narrative quality.
- **Why plain Postgres / SQLite + `Store` instead of `pgvector`?** Currency preferences, per-profile brief history, and the 6-hour SerpApi query/pay caches are exact key/value lookups scoped by namespace. Adding embeddings would add operational cost and fuzzy false positives with zero gain for structured recruiting filters.
- **Why SerpApi Google Jobs?** Adzuna's free account was gated to 25 Pending Activation calls; SerpApi gives 250 free monthly searches with no card and rich `job_highlights`. I keep every module small and focused (`llm.py`, `filters.py`, `metrics.py`, `grounding.py`, `node_helpers.py`, `nodes.py`) so each decision can be walked through live.

## 2. Human-in-the-Loop

Both pauses use LangGraph's native **`interrupt()` + `Command(resume=...)`** on the same `thread_id`:
- **`clarify_with_user` (Step 2):** Fires only when `is_clear` is false (e.g., `"Engineer, Texas"`).
- **`approve_plan` (optional second pause):** Lets a CSM adjust title variants, location, or recency before spending API credits.

Both pause nodes are intentionally **pure (no LLM, API, or timing calls before `interrupt()`)** and carry **no `RetryPolicy`**, because LangGraph re-executes the node body on resume. Non-committal answers (`"any"`, `"not sure"`, `"skip"`) trigger a vague-answer guard that records defaults and proceeds instead of looping.

## 3. Honest Failure Modes

1. **Small samples yield `Low` confidence:** Strict filter combinations (or niche cities like Boise) often return only 8–25 relevant postings across 1–2 SerpApi pages. Even with broadening retries, most insights legitimately stay `Low` confidence (`< 15` postings or `< 5` disclosed salaries).
2. **Page budget vs. sample depth:** SerpApi returns 10 postings per page; fetching 20+ pages per brief burns free-tier credits fast. I cap pages per query (`results_per_page=30` floor, `serpapi_max_pages=2` in samples) and accept smaller samples as an explicit cost/latency trade-off.
3. **Post-fetch filtering trade-off:** Google Jobs deprecated static `chips`/`ltype` parameters in favor of dynamic per-query `uds` tokens. I filter `work_mode`, `max_days_old`, and city/metro aliases post-fetch, which can starve a small pool and trigger progressive relaxation (logged in Run Notes).
4. **Employer & skill string drift:** Corporate suffixes and abbreviations (`Trigent Software Private Limited` vs. `TRIGENT SOFTWARE PRIVATE`, `RN` vs. `Registered Nurse`) still slip past static rules when phrasing is unusual; the regex normalizer and optional `SkillSynonymMap` pass reduce, not eliminate, splits.
5. **Static FX & missing salary disclosures:** Currency conversion uses a static FX table (`FX_RATES_TO_USD`) for offline reproducibility, and many job boards simply omit pay (yielding `0%`–`50%` disclosure; when `0%` disclose pay, a directional External Pay Reference with clickable web source links is shown separately without fabricating posting-level medians).

## 4. What's Next

- **Deeper sampling with cached pagination:** Fetch 3–5 pages (30–50+ postings) on primary markets and reuse the 6-hour `Store` cache so `Medium`/`High` confidence becomes the norm.
- **Dynamic `uds` filter tokens:** Parse Google Jobs' per-query `filters[].parameters.uds` tokens when the extra SerpApi credit is acceptable.
- **SSO authentication** (mapping IdP `sub` → `user_id`), **live cached FX rates**, and shareable read-only brief links.
- **Leaner interview surface:** Keeping the core CLI + graph tests independent of the web UI so the architecture remains simple to demo and defend.
