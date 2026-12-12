# AGENTS.md

Read `PROJECT_SPEC.md` first — it is the contract (file layout, exact schema names, function signatures). Do not rename contract items; if you must change one, say so on the board to the owner and the coordinator.

Rules:
1. Real LangGraph primitives: `StateGraph`, `interrupt()` + `Command(resume=...)`, checkpointer, conditional edges, `Send`, `Store`, `@tool` + `bind_tools`, `with_structured_output` (Pydantic).
2. Zero LLM arithmetic — all numbers from `src/scout/metrics.py`.
3. Ponytail: minimum code that works; stdlib first; no extra deps without reason; `# ponytail:` comment on deliberate simplifications.
4. Type hints everywhere; `logging`, not `print` (except `cli.py`/`app.py`/scripts).
5. Tests mock all HTTP/LLM; `uv run pytest` offline, fast.
6. Never commit `.env`, keys, or any PDF.
7. Commit only your own files: `git add <your files>` then `git commit -m "<meaningful message>"`. Never `git add -A`.
8. Gates: `uv run ruff check src tests` and `uv run mypy src` clean, `uv run pytest -q` green.
