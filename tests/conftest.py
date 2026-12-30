import os
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from app.config import Settings


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def test_url():
    dsn = os.getenv("TEST_DATABASE_URL")
    if not dsn:
        if os.getenv("GITHUB_ACTIONS") == "true":
            pytest.fail("CI requires TEST_DATABASE_URL")
        pytest.skip("Local test DB not configured")
    params = conninfo_to_dict(dsn)
    if (
        params.get("host") not in {"localhost", "127.0.0.1"}
        or params.get("dbname") != "ai_test"
        or "hostaddr" in params
        or "service" in params
    ):
        pytest.fail("Only local ai_test is allowed")
    name = "ai_fixture_" + uuid4().hex
    identifier = sql.Identifier(name)
    with psycopg.connect(dsn, autocommit=True, connect_timeout=5) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(identifier))
        try:
            yield make_conninfo(dsn, dbname=name)
        finally:
            admin.execute(sql.SQL("DROP DATABASE {}").format(identifier))


@pytest.fixture
def settings(test_url):
    return Settings(
        _env_file=None,
        database_url=test_url,
        ai_api_key="test-only",
        crawl_source_id="kau-main",
        embedding_model="qwen-test",
    )
