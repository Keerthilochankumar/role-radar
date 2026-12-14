"""Persistence backend selector: Postgres (when DATABASE_URL set) or local SQLite + JSON store."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.memory import InMemoryStore

from src.config import Settings, get_settings

_ALLOWED_MSGPACK_MODULES: tuple[tuple[str, str], ...] = (
    ("src.schemas", "SearchFilters"),
    ("src.schemas", "IntakeAssessment"),
    ("src.schemas", "SearchPlan"),
    ("src.schemas", "JobPosting"),
    ("src.schemas", "PostingExtraction"),
    ("src.schemas", "BatchExtraction"),
    ("src.schemas", "SkillMerge"),
    ("src.schemas", "SkillSynonymMap"),
    ("src.schemas", "FilterRelaxation"),
    ("src.schemas", "CompensationMetrics"),
    ("src.schemas", "EmployerStat"),
    ("src.schemas", "CategoryStat"),
    ("src.schemas", "SkillStat"),
    ("src.schemas", "MarketMetrics"),
    ("src.schemas", "HiringOutlook"),
    ("src.schemas", "Recommendations"),
    ("src.schemas", "Insight"),
    ("src.schemas", "BriefRunNotes"),
    ("src.schemas", "BriefNarrative"),
    ("src.schemas", "MarketBrief"),
)


def _build_checkpoint_serde() -> JsonPlusSerializer:
    """Allowlist all Pydantic schema models in LangGraph msgpack checkpoint serialization."""
    return JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)


# ponytail: lightweight local JSON-backed Store so preferences survive restarts without Postgres
class JsonFileStore(InMemoryStore):
    """InMemoryStore that persists written key/value entries to a local JSON file."""

    def __init__(self, path: str | Path = "user_prefs.json") -> None:
        super().__init__()
        self._path = Path(path)
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, list):
            return
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            ns = entry.get("namespace")
            key = entry.get("key")
            value = entry.get("value")
            if isinstance(ns, list) and isinstance(key, str) and isinstance(value, dict):
                super().put(tuple(str(part) for part in ns), key, value)

    def _persist(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, Any]] = []
        for ns, entries in self._data.items():
            for key, item in entries.items():
                items.append(
                    {
                        "namespace": list(ns),
                        "key": key,
                        "value": item.value,
                    }
                )
        self._path.write_text(json.dumps(items, indent=2), encoding="utf-8")

    def put(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: Mapping[str, Any],
        index: Any = None,
        *,
        ttl: Any = None,
    ) -> None:
        super().put(namespace, key, value, index=index, ttl=ttl)
        self._persist()

    async def aput(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: Mapping[str, Any],
        index: Any = None,
        *,
        ttl: Any = None,
    ) -> None:
        super().put(namespace, key, value, index=index, ttl=ttl)
        self._persist()

    def delete(self, namespace: tuple[str, ...], key: str) -> None:
        with suppress(KeyError):
            super().delete(namespace, key)
        self._persist()

    async def adelete(self, namespace: tuple[str, ...], key: str) -> None:
        with suppress(KeyError):
            super().delete(namespace, key)
        self._persist()


def configure_windows_event_loop_for_postgres(database_url: str | None = None) -> None:
    """psycopg v3 async requires SelectorEventLoop on Windows instead of ProactorEventLoop.

    Call before asyncio.run() / uvicorn starts the event loop when DATABASE_URL is configured.
    """
    resolved_url = database_url if database_url is not None else get_settings().database_url
    if not resolved_url.strip():
        return
    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        policy = asyncio.get_event_loop_policy()
        if not isinstance(policy, asyncio.WindowsSelectorEventLoopPolicy):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


@asynccontextmanager
async def open_persistence(
    settings: Settings | None = None,
) -> AsyncIterator[tuple[str, Any, Any]]:
    """Open checkpointer + store using Postgres when DATABASE_URL is set, else SQLite + JSON."""
    cfg = settings or get_settings()

    async with AsyncExitStack() as stack:
        if cfg.database_url.strip():
            configure_windows_event_loop_for_postgres(cfg.database_url)
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
            from langgraph.store.postgres.aio import AsyncPostgresStore
            from psycopg.rows import dict_row
            from psycopg_pool import AsyncConnectionPool

            pool: Any = AsyncConnectionPool(
                conninfo=cfg.database_url,
                min_size=1,
                max_size=10,
                max_idle=240.0,
                open=False,
                check=AsyncConnectionPool.check_connection,
                kwargs={
                    "autocommit": True,
                    "prepare_threshold": 0,
                    "row_factory": dict_row,
                    "keepalives": 1,
                    "keepalives_idle": 30,
                    "keepalives_interval": 10,
                    "keepalives_count": 5,
                },
            )
            await pool.open()
            stack.push_async_callback(pool.close)

            serde = _build_checkpoint_serde()
            saver: Any = AsyncPostgresSaver(pool, serde=serde)
            store: Any = AsyncPostgresStore(pool)
            await saver.setup()
            await store.setup()
            yield ("postgres", saver, store)
        else:
            saver = await stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(cfg.sqlite_path)
            )
            saver.serde = _build_checkpoint_serde()
            store = JsonFileStore(cfg.local_store_path)
            yield ("sqlite", saver, store)
