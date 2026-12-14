"""Persistence layer tests: JsonFileStore restart survival and Postgres pool routing."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from src.config import Settings
from src.persistence import JsonFileStore, _build_checkpoint_serde, open_persistence
from src.schemas import MarketBrief, SearchFilters


async def test_json_file_store_persists_across_instances(tmp_path: Path) -> None:
    store_file = tmp_path / "user_prefs.json"
    store1 = JsonFileStore(store_file)
    await store1.aput(("recruiter-99", "preferences"), "currency", {"currency": "INR"})

    assert store_file.exists()

    # Simulate process restart with a brand new instance pointing to the same JSON file
    store2 = JsonFileStore(store_file)
    item = await store2.aget(("recruiter-99", "preferences"), "currency")
    assert item is not None
    assert item.value == {"currency": "INR"}


async def test_open_persistence_routes_to_postgres_when_database_url_set() -> None:
    pool_mock = MagicMock()
    pool_mock.open = AsyncMock()
    pool_mock.close = AsyncMock()

    saver_mock = MagicMock()
    saver_mock.setup = AsyncMock()
    store_mock = MagicMock()
    store_mock.setup = AsyncMock()

    captured_pool_kwargs: dict[str, Any] = {}

    def _fake_pool(**kwargs: Any) -> Any:
        captured_pool_kwargs.update(kwargs)
        return pool_mock

    cfg = Settings(database_url="postgresql://scout:scout@localhost:5432/scout")
    with (
        patch("psycopg_pool.AsyncConnectionPool", side_effect=_fake_pool) as pool_cls,
        patch(
            "langgraph.checkpoint.postgres.aio.AsyncPostgresSaver",
            return_value=saver_mock,
        ) as saver_cls,
        patch(
            "langgraph.store.postgres.aio.AsyncPostgresStore",
            return_value=store_mock,
        ) as store_cls,
    ):
        pool_cls.check_connection = AsyncConnectionPool.check_connection
        async with open_persistence(cfg) as (backend, saver, store):
            assert backend == "postgres"
            assert saver is saver_mock
            assert store is store_mock

    assert captured_pool_kwargs["conninfo"] == "postgresql://scout:scout@localhost:5432/scout"
    assert captured_pool_kwargs["open"] is False
    assert captured_pool_kwargs["check"] is AsyncConnectionPool.check_connection
    assert captured_pool_kwargs["kwargs"]["autocommit"] is True
    assert captured_pool_kwargs["kwargs"]["prepare_threshold"] == 0
    assert captured_pool_kwargs["kwargs"]["row_factory"] is dict_row
    assert captured_pool_kwargs["kwargs"]["keepalives"] == 1
    saver_cls.assert_called_once()
    assert saver_cls.call_args.args == (pool_mock,)
    assert isinstance(saver_cls.call_args.kwargs["serde"], JsonPlusSerializer)
    store_cls.assert_called_once_with(pool_mock)
    pool_mock.open.assert_awaited_once()
    pool_mock.close.assert_awaited_once()
    saver_mock.setup.assert_awaited_once()
    store_mock.setup.assert_awaited_once()


def test_checkpoint_serde_allows_schema_models_without_warning(caplog: Any) -> None:
    serde = _build_checkpoint_serde()
    filters = SearchFilters(employment_type="contract", work_mode="hybrid", max_days_old=14)
    brief = MarketBrief(role="Data Analyst", location="Austin, TX", country_code="us")

    with caplog.at_level("WARNING"):
        t1, b1 = serde.dumps_typed(filters)
        out1 = serde.loads_typed((t1, b1))
        t2, b2 = serde.dumps_typed(brief)
        out2 = serde.loads_typed((t2, b2))

    assert out1 == filters
    assert out2 == brief
    assert "Unregistered" not in caplog.text
    assert "unregistered" not in caplog.text
