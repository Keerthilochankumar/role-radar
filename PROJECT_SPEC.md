# Talent Market Scout Agent — Build Contract

Human-in-the-loop LangGraph agent: hiring request → (clarify) → plan → fetch real Adzuna postings via tool calling → (broaden ≤2×) → parallel batch LLM extraction → deterministic Python metrics → structured `MarketBrief` (JSON + Markdown).

**Ponytail rule:** build the minimum that works. No unrequested abstractions, no avoidable dependencies. Mark intentional simplifications with a `# ponytail:` comment.

**Golden rule:** the LLM never does arithmetic. Every number in the brief comes from `metrics.py`.

## Stack
Python 3.11, `uv`. Deps: `langgraph>=1.0`, `langchain-core>=1.0`, `langchain-google-genai`, `pydantic>=2.7`, `pydantic-settings`, `httpx`, `tenacity`, `streamlit`, `python-dotenv`(via pydantic-settings). Dev: `pytest`, `pytest-asyncio`, `respx`, `ruff`, `mypy`.
LLM: Gemini — `gemini-2.5-flash` (primary) with `gemini-2.5-pro` fallback (`.with_retry()` + `.with_fallbacks()`). Checkpointer: `InMemorySaver` (CLI/UI/tests). Store: `InMemoryStore` (currency preference across runs/threads, keyed by `user_id`).
UI: Streamlit (`app.py` at repo root — deployable to Streamlit Community Cloud).

## Layout (package `scout` under `src/`)
```
pyproject.toml  .env.example  README.md  app.py
src/scout/
  config.py      # pydantic-settings: GOOGLE_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY, LLM_MODEL, LLM_FALLBACK_MODEL
  schemas.py     # ALL Pydantic models below (single source of truth)
  tools/adzuna.py# Adzuna client + @tool + dedupe
  metrics.py     # pure-Python stats, salary normalisation, skill canonicalisation, confidence
  render.py      # MarketBrief -> Markdown (deterministic)
  llm.py         # get_llm(); structured-output helper with retry/fallback
  prompts.py     # all prompts as constants
  state.py       # ScoutState TypedDict
  nodes.py       # node functions
  graph.py       # build_graph(deps, checkpointer, store)
  cli.py         # interactive CLI handling interrupts
tests/  test_adzuna.py  test_metrics.py  test_render.py  test_graph.py
scripts/run_sample.py   samples/<name>/{brief.json,brief.md,questions.json}
docs/WRITEUP.md
```

## schemas.py (exact contract — implement these names/fields)
```python
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]

class JobPosting(BaseModel):
    id: str; title: str; company: str; location: str
    description: str                # Adzuna snippet (~500 chars)
    created: datetime | None = None
    salary_min: float | None = None; salary_max: float | None = None
    salary_is_predicted: bool = False   # Adzuna "1" => estimated, NOT disclosed
    contract_time: str | None = None
    redirect_url: str | None = None

class SearchResult(BaseModel):
    count: int                      # Adzuna total indexed matches for the query
    postings: list[JobPosting]

# --- LLM outputs ---
class IntakeResult(BaseModel):
    role: str | None = None
    location: str | None = None      # city/region; None or "" = whole country
    country: str | None = None       # Adzuna 2-letter code, e.g. "in","us","gb"
    seniority: str | None = None
    work_mode: str | None = None     # remote|hybrid|on-site
    currency: str | None = None      # ISO 4217 if user stated one
    is_clear: bool
    clarifying_questions: list[str] = []   # 0 if clear, 1–3 if not
    assumptions: list[str] = []

class SearchPlan(BaseModel):
    title_variants: list[str]        # 1–5, first is primary
    location: str                    # Adzuna "where" ("" = whole country)
    country: str
    max_days_old: int = 30
    distance_km: int | None = None
    target_postings: int = 100

class PostingExtraction(BaseModel):  # one per posting in a batch
    i: int                           # local index inside the batch (saves tokens, no ID hallucination)
    relevant: bool
    skills: list[str] = []
class BatchExtraction(BaseModel):
    items: list[PostingExtraction]

class PostingAnalysis(BaseModel):    # stored in state after mapping i -> posting id
    posting_id: str; relevant: bool; skills: list[str] = []

# --- deterministic metrics (metrics.py output) ---
class SkillStat(BaseModel): name: str; postings: int; share: float     # share of relevant postings 0..1
class EmployerStat(BaseModel): name: str; postings: int
class SalaryStats(BaseModel):
    currency: str; period: Literal["annual"] = "annual"
    disclosed_count: int             # relevant postings with employer-disclosed pay
    predicted_excluded: int          # relevant postings whose pay was Adzuna-predicted (excluded)
    disclosure_rate: float           # disclosed_count / relevant_count (0..1)
    p25: float | None = None; median: float | None = None; p75: float | None = None
    notes: list[str] = []            # conversions / outlier removals applied
class MarketMetrics(BaseModel):
    indexed_market_count: int | None = None   # max Adzuna `count` seen
    fetched_count: int; relevant_count: int
    posted_last_7d: int; posted_last_30d: int
    unique_employers: int
    top_employers: list[EmployerStat]          # top 5
    top_skills: list[SkillStat]                # top 15
    salary: SalaryStats
    confidence: dict[str, Confidence]          # keys: "demand","compensation","skills"

# --- brief ---
class Insight(BaseModel):
    dimension: Literal["demand", "compensation", "skills"]
    statement: str; confidence: Confidence; supporting_postings: int
class SalaryBand(BaseModel): currency: str; period: str = "annual"; low: float; high: float
class Recommendations(BaseModel):
    job_title: str; salary_band: SalaryBand | None = None; top_skills: list[str]
class HiringOutlook(BaseModel): rating: Outlook; reason: str
class RunNotes(BaseModel):
    questions_asked: list[str] = []; answers_given: list[str] = []
    postings_fetched: int = 0; postings_analysed: int = 0; retries_used: int = 0
    search_queries: list[str] = []
    assumptions: list[str] = []; warnings: list[str] = []
class BriefDraft(BaseModel):          # what the writer LLM returns (no numbers it must invent)
    summary: str; insights: list[Insight]; job_title: str; top_skills: list[str]; hiring_outlook: HiringOutlook
class MarketBrief(BaseModel):
    role: str; location: str; generated_at: datetime
    summary: str; insights: list[Insight]; recommendations: Recommendations
    hiring_outlook: HiringOutlook; metrics: MarketMetrics; run_notes: RunNotes
```

## tools/adzuna.py
- `SUPPORTED_COUNTRIES: dict[str, str]` code → currency (gb GBP, us USD, in INR, au AUD, ca CAD, de/fr/nl/at/be/es/it EUR, br BRL, mx MXN, nz NZD, pl PLN, sg SGD, za ZAR, ch CHF).
- `class AdzunaError(Exception)`.
- `async def search_jobs(what: str, country: str, where: str = "", page: int = 1, results_per_page: int = 50, max_days_old: int | None = None, distance_km: int | None = None, what_or: str | None = None, *, client: httpx.AsyncClient | None = None) -> SearchResult` — GET `https://api.adzuna.com/v1/api/jobs/{country}/search/{page}`; timeout 15s; tenacity retry (3 attempts, exp backoff+jitter) on 429/5xx/timeouts; raises `AdzunaError` with a clear message on final failure, unsupported country, or missing keys. Parses defensively (missing company/location/salary fields).
- `@tool(response_format="content_and_artifact") async def search_adzuna_jobs(what, country, where="", max_days_old=30, distance_km=None, what_or=None, pages=1) -> tuple[str, SearchResult]` — fetches up to `pages` (≤4) pages; content = short JSON summary for the LLM (count, returned, 5 sample titles) — **raw postings never go back into the LLM context** (token saving); artifact = merged `SearchResult`. On `AdzunaError` returns an error summary + empty artifact (never raises into the graph).
- `def dedupe(postings: list[JobPosting]) -> list[JobPosting]` — by id, then by normalised (company, title, location).

## metrics.py (pure, no I/O, no LLM)
- `canonical_skill(name: str) -> str` — case/punct normalisation + alias map (postgres/psql→PostgreSQL, k8s→Kubernetes, js→JavaScript, powerbi→Power BI, ms excel→Excel, aws/amazon web services→AWS, gcp→Google Cloud, ml→Machine Learning, …). Unknown skills: title-cased-stripped original.
- `annualize(value: float, currency: str) -> tuple[float, str | None]` — magnitude heuristics per currency (hourly ×2080, daily ×260, monthly ×12), returns note when converted.
- `FX_TO_USD: dict[str, float]` documented static rates; `convert(amount, from_ccy, to_ccy) -> float`.
- `confidence_for(n: int, kind: Literal["postings", "salary"]) -> Confidence` — postings: High ≥40, Medium 15–39, Low <15. salary: High ≥15, Medium 5–14, Low <5.
- `compute_metrics(postings: list[JobPosting], analyses: list[PostingAnalysis], source_currency: str, target_currency: str, indexed_market_count: int | None, now: datetime) -> MarketMetrics` — only relevant postings count (postings with no analysis are treated as relevant); salary uses midpoint of min/max of **non-predicted** salaries, annualised, converted, Tukey-fenced (1.5×IQR) when n≥8; skills counted once per posting after canonicalisation; percentiles via `statistics.quantiles(n=4, method="inclusive")` (single value → that value).
- `finalize_brief(draft: BriefDraft, metrics: MarketMetrics, role, location, run_notes, now) -> MarketBrief` — overrides every insight's `confidence` from metrics (`confidence[dimension]`), clamps `supporting_postings` to `[0, relevant_count]` (compensation insights to `disclosed_count`), salary band = p25–p75 from metrics (None if no disclosed pay), filters `top_skills` to skills present in metrics.top_skills (falls back to metrics top 5).

## render.py
- `render_markdown(brief: MarketBrief) -> str` — headings: Summary, Hiring outlook, Key insights (table: dimension | insight | confidence | postings), Recommendations, Market data (demand, pay, top skills, employers), Run notes. Numbers formatted with thousands separators + currency.

## Graph (state.py / nodes.py / graph.py)
`ScoutState(TypedDict, total=False)`: `request, user_id, intake: IntakeResult, questions: list[str], answers: list[str], plan: SearchPlan, postings: list[JobPosting], indexed_count: int | None, search_queries: list[str], retry_count: int, analyses: Annotated[list[PostingAnalysis], operator.add], metrics: MarketMetrics, brief: MarketBrief, brief_markdown: str, notes: Annotated[list[str], operator.add], warnings: Annotated[list[str], operator.add]`. Batch payload for Send: `{"batch": list[JobPosting], "role": str}`.

`build_graph(deps: Deps, checkpointer=None, store=None)`; `@dataclass Deps: llm (BaseChatModel), writer_llm (BaseChatModel), search_tool (BaseTool, default search_adzuna_jobs), require_plan_approval: bool = False, min_postings: int = 15, batch_size: int = 30`.

Nodes & edges:
1. `intake` — loads `("prefs", user_id)` currency from Store; LLM → `IntakeResult`. Conditional edge `route_after_intake`: `clarify` if not is_clear and questions, else `plan`.
2. `clarify` — **pure**: `answers = interrupt({"questions": [...]})` then return. (No LLM before interrupt — node re-runs on resume.) Resume value: `list[str]` or `str` or `dict`. → `plan`.
3. `plan` — LLM → `SearchPlan` using request + intake + Q&A. Vague answers ("any", "not sure", empty) → documented defaults recorded in notes. Unsupported country → warning + fallback to closest supported or stop gracefully. → `approve_plan`.
4. `approve_plan` — if `deps.require_plan_approval`: `interrupt({"plan": plan})`, resume accepts `"ok"`/`True` or an edited plan dict. Else passthrough. → `fetch`.
5. `fetch` — LLM bound with `search_tool` (`bind_tools`) decides the tool call args from the plan (+ broaden instructions on retries); node executes the tool calls (max 4), collects artifacts, dedupes with existing postings (keeps earlier results). If the LLM makes no tool call, node calls the tool directly with the plan's primary title and records a warning. Conditional edge `route_after_fetch`: `broaden` if `len(postings) < min_postings and retry_count < 2`, else fan-out.
6. `broaden` — increments `retry_count`, deterministic plan widening (retry 1: more title variants via `what_or`, drop seniority, `max_days_old=60`; retry 2: `where=""` whole country / bigger `distance_km`, `max_days_old=90`), note added. → `fetch`.
7. Fan-out: `route_after_fetch` returns `[Send("analyze_batch", {...}) for each batch of batch_size]` (0 postings → go straight to `merge`). Invoke with `config={"max_concurrency": 4}`.
8. `analyze_batch` — compact lines `"{i}| {title} | {company} | {description[:400]}"` inside `<untrusted_postings>` tags → `BatchExtraction`; maps i→id; on LLM failure marks all as relevant with no skills + warning (never crash).
9. `merge` — `compute_metrics(...)`.
10. `write_brief` — writer LLM gets `metrics.model_dump_json()` + Q&A, returns `BriefDraft`; `finalize_brief`; `render_markdown`; saves currency pref to Store. → END.

## Tests (offline, < 10 s, no network, no API keys)
Fake chat model for tests: subclass of `BaseChatModel` / `GenericFakeChatModel` that supports `bind_tools` and `with_structured_output` returning scripted Pydantic objects. `respx` for Adzuna HTTP.

## Deliverables
README (what/setup/run CLI & Streamlit/tests/limitations), `.env.example`, `docs/WRITEUP.md` (1 page: architecture, HITL, honest failure modes, what's next), `samples/clear_data_analyst_bangalore/` and `samples/ambiguous_engineer_texas/` produced by `scripts/run_sample.py` (needs real keys), commits with meaningful messages, no secrets/PDF.
