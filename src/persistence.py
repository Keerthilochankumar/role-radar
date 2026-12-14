"""Persistence backend selector: PostgreSQL (when DATABASE_URL set) or in-memory fallback."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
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
    """Open checkpointer + store using PostgreSQL when DATABASE_URL is set, else in-memory."""
    cfg = settings or get_settings()

    async with AsyncExitStack() as stack:
        serde = _build_checkpoint_serde()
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

            saver: Any = AsyncPostgresSaver(pool, serde=serde)
            store: Any = AsyncPostgresStore(pool)
            await saver.setup()
            await store.setup()
            yield ("postgres", saver, store)
        else:
            saver = InMemorySaver(serde=serde)
            store = InMemoryStore()
            yield ("memory", saver, store)
