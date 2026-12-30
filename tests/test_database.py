import os
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from httpx import ASGITransport, AsyncClient
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from app.config import Settings
from app.db.pool import Database
from app.db.repository import Repository, bounded_limit, vector_literal
from app.main import create_app
from app.schemas import DIMENSIONS

X = [1.0, 0.0] + [0.0] * (DIMENSIONS - 2)
Y = [0.0, 1.0] + [0.0] * (DIMENSIONS - 2)
AUTH = {"Authorization": "Bearer test-only"}
PATH = "/v1/health/database"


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


def populate(dsn):
    with psycopg.connect(dsn) as db:
        db.execute((Path(__file__).parent / "fixtures" / "database.sql").read_text())


@pytest.mark.parametrize(
    "vector",
    [[], [0] * DIMENSIONS, [float("nan")] * DIMENSIONS, [float("inf")] * DIMENSIONS],
)
def test_invalid_vector(vector):
    with pytest.raises(ValueError):
        vector_literal(vector)


@pytest.mark.parametrize("limit", [0, -1, 101, True])
def test_invalid_limit(limit):
    with pytest.raises(ValueError):
        bounded_limit(limit)


@pytest.mark.anyio
async def test_optional_database():
    api = create_app(
        Settings(_env_file=None, database_url=None, ai_api_key="test-only")
    )
    async with (
        api.router.lifespan_context(api),
        AsyncClient(transport=ASGITransport(app=api), base_url="http://test") as client,
    ):
        assert (await client.get("/health")).status_code == 200
        assert (await client.get(PATH)).status_code == 401
        assert (await client.get(PATH, headers=AUTH)).json() == {
            "detail": "database_not_configured"
        }


@pytest.mark.integration
@pytest.mark.anyio
async def test_database_health(settings, test_url):
    api = create_app(settings)
    async with (
        api.router.lifespan_context(api),
        AsyncClient(
            transport=ASGITransport(app=api), base_url="http://test", headers=AUTH
        ) as client,
    ):
        error = await client.get(PATH)
        assert error.status_code == 503
        assert error.json() == {"detail": "database_unavailable"}
        populate(test_url)
        assert (await client.get(PATH)).json() == {"status": "ok"}
    assert api.state.database.pool.closed


@pytest.mark.integration
@pytest.mark.anyio
async def test_search_and_isolation(settings, test_url):
    populate(test_url)
    store = Database(settings)
    async with store.pool:
        async with store.repository() as repo:
            a, b = await repo.pending_chunks()
            assert [a.notice_id, b.notice_id] == ["a", "b"]
            assert await repo.pending_chunks(1) == [a]
        async with store.repository() as repo:
            assert await repo.put_embedding(a, Y)
            assert await repo.put_embedding(b, X)
            assert not await repo.pending_chunks()
            assert await repo.put_embedding(b, X)
            other = Repository(repo.db, "kau-main", "bge-test")
            assert await other.pending_chunks() == [a, b]
            assert await other.put_embedding(a, X)
            second = Repository(repo.db, "secondary", repo.model)
            (foreign,) = await second.pending_chunks()
            with pytest.raises(ValueError):
                await repo.put_embedding(foreign, X)
            assert await second.put_embedding(foreign, X)
            assert (await second.search(X))[0].analysis_id == 93
            await repo.db.execute("""INSERT INTO crawl.embeddings
                (source_id,notice_id,chunk_id,model,dimension,content_hash,embedding)
                VALUES ('kau-main','a','part','qwen-test',2,'original','[1,0]')""")
        async with store.repository() as repo:
            hits = await repo.search(X)
            assert [h.analysis_id for h in hits] == [82, 71]
            assert hits[0].similarity == pytest.approx(1)
            assert hits[0].source_url.endswith(".pdf")
            assert hits[0].notice_url.endswith("/notice")
            assert hits[0].locator == "2"
            assert await repo.search(X, limit=1) == hits[:1]
            await repo.db.execute("DELETE FROM public.notice_analyses WHERE id=82")
            assert await repo.search(X) == hits[1:]


@pytest.mark.integration
@pytest.mark.anyio
async def test_changed_and_removed_chunks(settings, test_url):
    populate(test_url)
    store = Database(settings)
    async with store.pool:
        async with store.repository() as repo:
            a, b = await repo.pending_chunks()
            assert await repo.put_embedding(a, X)
            assert await repo.put_embedding(b, Y)
        with psycopg.connect(test_url) as crawler:
            crawler.execute("""UPDATE crawl.chunks SET content_hash='changed', body='수정'
                WHERE source_id='kau-main' AND notice_id='a'""")
            crawler.execute("DELETE FROM crawl.notices WHERE notice_id='b'")
        async with store.repository() as repo:
            assert not await repo.search(X)
            assert not await repo.put_embedding(a, Y)
            assert not await repo.put_embedding(b, Y)
            (updated,) = await repo.pending_chunks()
            assert updated.body == "수정"
            assert await repo.put_embedding(updated, Y)
            assert (await repo.search(Y))[0].similarity == pytest.approx(1)
            await repo.db.execute("UPDATE crawl.notices SET status='privacy_review'")
            assert not await repo.search(Y)
            assert not await repo.put_embedding(updated, X)
            assert not await repo.pending_chunks()


@pytest.mark.integration
@pytest.mark.anyio
async def test_chunk_lock_and_rollback(settings, test_url):
    populate(test_url)
    store = Database(settings)
    async with store.pool, store.repository() as repo:
        a, _ = await repo.pending_chunks()
        async with repo.db.transaction(force_rollback=True):
            assert await repo.put_embedding(a, X)
            # NOWAIT verifies the lock without blocking the event loop.
            async with store.repository() as competing:
                with pytest.raises(psycopg.errors.LockNotAvailable):
                    async with competing.db.transaction():
                        await competing.db.execute(
                            """SELECT 1 FROM crawl.chunks
                                WHERE source_id='kau-main' AND notice_id='a'
                                FOR UPDATE NOWAIT"""
                        )
        assert not await repo.search(X)
        assert a in await repo.pending_chunks()
