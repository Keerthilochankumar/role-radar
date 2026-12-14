# Talent Market Scout

A human-in-the-loop **LangGraph** agent that turns a hiring request (for example, `"Data Analyst, Bangalore"` or `"Engineer, Texas"`) into an evidence-backed talent market brief using live **SerpApi Google Jobs** postings, hybrid LLM + deterministic re-ranking, and pure-Python market analytics.

> **Assessment Deliverables:** [1-Page Design Write-Up](docs/WRITEUP.md) · [Live Sample Runs](samples/) · **Demo Walkthrough:** _Add your 2–3 minute Loom / YouTube / Drive link here_

## Key Features

- **Explicit LangGraph `StateGraph`** with typed `ScoutState`, `Context` runtime schema, and pluggable persistence (`open_persistence()`):
  - **PostgreSQL** (`AsyncPostgresSaver` + `AsyncPostgresStore` via health-checked `AsyncConnectionPool`) when `DATABASE_URL` is set.
  - **Zero-setup In-Memory Fallback** (`InMemorySaver` + `InMemoryStore`) locally when `DATABASE_URL` is unset.
  - Explicitly allowlisted `JsonPlusSerializer` (`_ALLOWED_MSGPACK_MODULES` in `src/persistence.py`) for warning-free, strict-ready checkpoint deserialization.
- **True Human-in-the-Loop (`interrupt()` + `Command(resume=...)`)**:
  - Ambiguous requests pause at a pure, side-effect-free `clarify_with_user` node with 1–3 targeted questions.
  - Vague answers (`"any"`, `"not sure"`, `"skip"`) trigger a guard that records sensible defaults and proceeds without looping.
  - Optional `approve_plan` pause lets hiring managers review/edit title variants, location, or recency before fetching.
- **3-Tier Gemini Model Routing (`src/agent/llm.py`)**:
  - **`gemini-3.5-flash-lite`** (`PRIMARY_MODEL`) — planning, tool calling, batch extraction, and skill synonym merging (lowest cost & fast, handles ~75% of tokens).
  - **`gemini-2.5-flash`** (`NARRATIVE_MODEL`, configurable to `gemini-3.6-flash`) — ambiguity detection and executive brief synthesis.
  - **`gemini-2.5-flash`** (`FALLBACK_MODEL`) — fast failover on transient `503` spikes, structured-output parse failures, and backup web-search summarization.
  - Automatically omits `temperature` for fixed-sampling models to eliminate SDK warnings.
- **Hybrid Noise Reduction & Re-Ranking (`src/agent/filters.py`)**:
  - LLM extracts `relevance_score (0–3)` per posting inside `<untrusted_job_postings>` delimiters; peripheral roles (`<= 1`) are excluded from metrics.
  - Deterministic **3-tier location matching** (`exact` / `metro` / `mismatch`) covering city aliases (`Bangalore ↔ Bengaluru`, `Gurgaon ↔ Gurugram`) and metro suburbs across US, India, UK, Canada, Australia, and Germany, plus **remote-bleed guard** and **strict `max_days_old` enforcement**.
  - Broaden Retry 2 passes real SerpApi `lrad` radius (`100 km`) and widens location to the state/region when needed.
  - Composite `match_score (0–100)` ranks every posting (`matched` / `filtered` / `irrelevant`) for the CRM UI's **Matched Only** default view.
  - **Progressive Filter Relaxation** automatically widens secondary filters (`max_days_old → company_type → employment_type → work_mode → location scope`) when strict filters crush a healthy pool below 5 postings, displaying an amber callout banner explaining every expansion.
- **Deterministic Analytics, Grounding & External Pay Reference (`src/agent/metrics.py`, `src/agent/grounding.py`)**:
  - Pure Python computes every metric: deduplication, per-currency annualization thresholds (e.g., INR ₹8L stays annual while ₹60k annualizes to ₹7.2L), static FX conversion, Tukey `1.5×IQR` outlier removal, integer rounding, exact `disclosed_count / relevant_postings` reconciliation, and once-per-posting skill counts with alias canonicalization.
  - `ensure_core_insights()` and `verify_brief_grounding()` enforce single-claim core dimensions (Demand & Velocity, Compensation, Top Skills), clamp counts (including skills to `max(skill.count)`), enforce confidence tags, and calibrate outlook labels.
  - `audit_prose_numbers()` flags ungrounded numbers, percentages, leaked snake_case schema keys, and backwards labor-market phrasing — triggering at most **1 auto-repair pass** when needed.
  - **Compensation-Only Web Benchmark**: when relevant postings disclose `0` salaries (`disclosed_count == 0`), a 6h Store-cached SerpApi organic search (`Glassdoor`, `Levels.fyi`, `AmbitionBox`) supplies a directional **External Pay Reference** with clickable source links while keeping `disclosed_count = 0` strictly honest.
- **Zero-Infra 6h TTL Search Cache**: Caches SerpApi job & pay query results in the existing LangGraph `Store` (`("cache", "serpapi")`, `("cache", "serpapi_pay")`), bypassed on broaden retries.
- **Polished Enterprise SaaS Web UI (`frontend/index.html`)**: Zero external CDNs, `System / Light / Dark` theme toggle, 5-section titled Executive Brief, plain-English filter chips, **Print / PDF** (`@media print`), **Cancel Request** (`AbortController`), HITL pause restoration across browser refreshes, header **Workspace Profile Switcher** with preferred-currency memory, Store-backed **Brief History tabs**, 3-lane animated SVG Research Progress graph, company initials avatars, Match Score badges, and **Matched Only / All Fetched** toggle.

## Architecture

```mermaid
flowchart TD
    START([START]) --> intake_request
    intake_request -->|is_clear = false| clarify_with_user
    intake_request -->|is_clear = true| plan_search
    clarify_with_user --> plan_search
    plan_search --> approve_plan
    approve_plan --> fetch_postings
    fetch_postings -->|"< min postings & retries < 2"| broaden_search
    broaden_search --> fetch_postings
    fetch_postings -->|"0 postings (after retries)"| web_search_fallback
    fetch_postings -->|"Send() batches of 30"| analyze_batch
    analyze_batch --> merge_analysis
    merge_analysis -->|"< min relevant & retries < 2"| broaden_search
    merge_analysis -->|"0 matching or 0 disclosed pay"| web_search_fallback
    merge_analysis -->|"matched > 0"| write_brief
    web_search_fallback --> write_brief
    write_brief --> END([END])
```

| Layer | File | Responsibility |
| --- | --- | --- |
| Config | `src/config.py` | `Settings` loaded from `.env` via `pydantic-settings` |
| Persistence | `src/persistence.py` | PostgreSQL (`AsyncConnectionPool`) with zero-setup `InMemorySaver` / `InMemoryStore` fallback |
| Schemas | `src/schemas.py` | Flat Pydantic v2 models (`SearchFilters`, `JobPosting`, `FilterRelaxation`, `MarketBrief`, etc.) |
| LLM Layer | `src/agent/llm.py` | 3-tier Gemini factory, structured output retry/fallback, token & USD cost estimation |
| Jobs Tool | `src/tools/serpapi.py` & `src/tools/jobs.py` | Async SerpApi Google Jobs client (`HTTP 400` location recovery, `429`/`5xx` backoff), organic web backup, `@tool search_jobs` |
| Filters & Re-Rank | `src/agent/filters.py` | Location/remote-bleed guards, experience range overlap, composite `match_score`, progressive relaxation |
| Analytics | `src/agent/metrics.py` | FX conversion, per-currency annualization, Tukey IQR, skill aliases, `top_skills` echo stripping |
| Grounding | `src/agent/grounding.py` | Confidence tags, outlook guardrail, `audit_prose_numbers` (numbers, %, leaked keys) |
| Graph & Nodes | `src/agent/{state,prompts,nodes,graph,render}.py` | `ScoutState`, `Context`, pure HITL nodes, 6h store cache, `Send` fan-out, Markdown renderer |
| CLI & API | `src/cli.py`, `src/api/server.py` | Rich CLI and FastAPI SSE server (`/health`, `/`, `GET/PUT /preferences`, `GET/POST /runs`, `GET/DELETE /runs/{id}`, `POST /runs/{id}/resume`) |
| Web UI | `frontend/index.html` | Zero-build CRM-style workspace with 3-lane SVG pipeline graph and matched/all toggle |

## Confidence Tag Thresholds

Every insight's confidence tag is enforced deterministically in Python (`compute_confidence`):

| Confidence | Non-compensation insights (relevant postings) | Compensation insights (disclosed salaries) |
| --- | --- | --- |
| **High** | `>= 40` | `>= 15` |
| **Medium** | `15 – 39` | `5 – 14` |
| **Low** | `< 15` | `< 5` |

## Quickstart

### 1. Install dependencies & configure `.env`

```bash
uv sync
cp .env.example .env
```

Set your keys in `.env`:
- `GOOGLE_API_KEY` — Gemini Developer API key (defaults: `PRIMARY_MODEL=gemini-3.5-flash-lite`, `NARRATIVE_MODEL=gemini-2.5-flash`, `FALLBACK_MODEL=gemini-2.5-flash`)
- `SERPAPI_API_KEY` — SerpApi Google Jobs key (250 free searches/month, no credit card required)
- Optional: `DATABASE_URL` for PostgreSQL persistence (omit for zero-setup in-memory mode)

### 2. Run the CLI

```bash
uv run python -m src.cli "Data Analyst, Bangalore"
uv run python -m src.cli "Engineer, Texas" --approve-plan --out-dir samples/my_run
```

### 3. Run the Web UI (FastAPI + SSE)

```bash
uv run uvicorn src.api.server:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000).

Or run via Docker:

```bash
docker compose up --build
```

### 4. Run Tests & Evals (124 tests, 10/10 invariant evals)

```bash
uv run ruff check .
uv run mypy src
uv run pytest -v
uv run python evals/check_invariants.py
```

## Sample Runs

Three live sample runs (generated end-to-end via the compiled `StateGraph` in `scripts/run_samples.py`) are included in `samples/`:
- `samples/clear_data_analyst_bangalore/` (`brief.json`, `brief.md`, `run_log.json`) — clear request going straight through.
- `samples/ambiguous_engineer_texas/` (`brief.json`, `brief.md`, `clarification_qa.json`) — ambiguous request triggering the Step 2 clarifying pause and resuming.
- `samples/niche_k8s_boise/` (`brief.json`, `brief.md`, `run_log.json`) — sparse niche role demonstrating the bounded `broaden_search` retry loop (`Broaden Retries Used: 2`).

## Known Limitations

- Google deprecated static `chips`/`ltype` parameters in Google Jobs, so exact `work_mode` and `max_days_old` filtering are applied deterministically post-fetch (with a transparent relaxation banner if strict filters starve a pool).
- Gemini Search grounding (`{"google_search": {}}`) has tighter free-tier `429` quotas than standard text calls; `web_search_fallback` fails fast (12s) and falls back to 1 SerpApi organic search summarized by Gemini.
- Static FX conversion table (`FX_RATES_TO_USD`) is used for offline reproducibility.
- `SerpApi` job postings occasionally omit `salary` or `posted_at`, which reduces compensation sample size and produces `Low` confidence when disclosure is sparse (mitigated by the directional External Pay Reference when `disclosed_count == 0`).
