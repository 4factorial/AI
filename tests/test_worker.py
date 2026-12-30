import asyncio
import json
from pathlib import Path
from threading import Event
from unittest.mock import AsyncMock, Mock

import psycopg
import pytest

from app import worker
from app.schemas import DIMENSIONS

pytestmark = pytest.mark.anyio
X = [1.0] + [0.0] * (DIMENSIONS - 1)


@pytest.fixture
def configured(settings, test_url):
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures" / "database.sql").read_text())
        db.execute("DROP TABLE public.notice_analyses")
    return settings


@pytest.mark.parametrize(
    "args",
    [
        ["--batch-size", "0"],
        ["--batch-size", "101"],
        ["--limit", "-1"],
        ["--interval", "0"],
        ["--dry-run", "--interval", "5"],
        ["--retries", "6"],
    ],
)
def test_limits(args):
    with pytest.raises(SystemExit):
        worker.parse_args(args)


async def test_disabled_writes(monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", "postgresql://secret:password@localhost/db")
    monkeypatch.setenv("LOCAL_EMBEDDINGS", "false")
    assert await worker.main(worker.parse_args([])) == 2
    assert "secret" not in capsys.readouterr().out


async def test_periodic_run_reuses_encoder(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/db")
    monkeypatch.setenv("LOCAL_EMBEDDINGS", "true")
    run = AsyncMock(side_effect=[worker.Stats(), asyncio.CancelledError()])
    monkeypatch.setattr(worker, "run_once", run)
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await worker.main(worker.parse_args(["--interval", "10"]))
    sleep.assert_awaited_once_with(10)
    first, second = run.await_args_list
    assert first.args[1] is second.args[1]


@pytest.mark.integration
async def test_preview_cli_does_not_load_model(configured, monkeypatch, capsys):
    monkeypatch.setattr(worker, "Settings", lambda: configured)
    model = Mock()
    monkeypatch.setattr(worker, "LocalEncoder", model)
    assert await worker.main(worker.parse_args(["--dry-run", "--limit", "1"])) == 0
    model.assert_not_called()
    result = json.loads(capsys.readouterr().out)
    assert (result["pending"], result["selected"], result["saved"]) == (2, 1, 0)
    assert (await worker.run_once(configured, None, dry_run=True)).pending == 2


@pytest.mark.integration
async def test_incremental_and_model_switch(configured, test_url):
    encoder = Mock()
    encoder.encode.side_effect = lambda texts: [X] * len(texts)
    assert (await worker.run_once(configured, encoder, limit=1)).saved == 1
    assert (await worker.run_once(configured, encoder)).saved == 1
    assert (await worker.run_once(configured, encoder)).pending == 0
    assert encoder.encode.call_count == 2
    with psycopg.connect(test_url) as db:
        db.execute("""UPDATE crawl.chunks SET content_hash='new', body='새 내용'
            WHERE source_id='kau-main' AND notice_id='a'""")
    assert (await worker.run_once(configured, encoder)).saved == 1
    encoder.encode.assert_called_with(["새 내용"])
    other = configured.model_copy(update={"embedding_model": "another"})
    assert (await worker.run_once(other, encoder)).saved == 2
    assert (await worker.run_once(configured, encoder)).pending == 0


@pytest.mark.integration
async def test_change_during_inference(configured, test_url):
    def change(texts):
        with psycopg.connect(test_url) as db:
            db.execute("UPDATE crawl.chunks SET content_hash='new' WHERE notice_id='a'")
            db.execute(
                "UPDATE crawl.notices SET status='privacy_review' WHERE notice_id='b'"
            )
        return [X] * len(texts)

    encoder = Mock()
    encoder.encode.side_effect = change
    stats = await worker.run_once(configured, encoder)
    assert (stats.saved, stats.stale) == (0, 2)
    assert (await worker.run_once(configured, None, dry_run=True)).pending == 1


@pytest.mark.integration
async def test_exclusive_lock(configured):
    started, release = Event(), Event()

    def block(texts):
        started.set()
        assert release.wait(10)
        return [X] * len(texts)

    encoder = Mock()
    encoder.encode.side_effect = block
    task = asyncio.create_task(worker.run_once(configured, encoder))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        assert (await worker.run_once(configured, encoder)).busy
    finally:
        release.set()
        stats = await task
    assert stats.saved == 2
    assert not (await worker.run_once(configured, encoder)).busy


@pytest.mark.integration
async def test_failed_chunk_does_not_block_following_batch(configured):
    encoder = Mock()
    encoder.encode.side_effect = [TimeoutError(), TimeoutError(), [X]]
    stats = await worker.run_once(configured, encoder, batch_size=1, retries=1)
    assert (stats.saved, stats.failed, stats.retries) == (1, 1, 1)
    assert (await worker.run_once(configured, None, dry_run=True)).pending == 1


@pytest.mark.integration
async def test_invalid_vector_and_mismatched_count(configured):
    encoder = Mock()
    encoder.encode.side_effect = [[X], [[0.0] * DIMENSIONS, X]]
    assert (await worker.run_once(configured, encoder)).failed == 2
    stats = await worker.run_once(configured, encoder)
    assert (stats.saved, stats.failed) == (1, 1)


@pytest.mark.integration
async def test_retry_rolls_back_batch(configured, monkeypatch):
    encoder = Mock()
    encoder.encode.return_value = [X, X]
    original = worker.Repository.put_embedding
    attempts = []

    async def interrupted(repo, chunk, vec):
        attempts.append(chunk.notice_id)
        if len(attempts) == 2:
            raise psycopg.errors.DeadlockDetected()
        if len(attempts) == 3:
            assert await repo.pending_count() == 2
        return await original(repo, chunk, vec)

    monkeypatch.setattr(worker.Repository, "put_embedding", interrupted)
    stats = await worker.run_once(configured, encoder)
    assert (stats.saved, stats.retries) == (2, 1)
    assert attempts == ["a", "b", "a", "b"]
    encoder.encode.assert_called_once()


async def test_polling_recovers_from_disconnect(monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/db")
    monkeypatch.setenv("LOCAL_EMBEDDINGS", "true")
    run = AsyncMock(
        side_effect=[psycopg.OperationalError("secret"), asyncio.CancelledError()]
    )
    monkeypatch.setattr(worker, "run_once", run)
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await worker.main(worker.parse_args(["--interval", "60"]))
    assert run.await_count == 2
    sleep.assert_awaited_once_with(60)
    assert json.loads(capsys.readouterr().out) == {"error": "OperationalError"}


@pytest.mark.integration
async def test_read_only_preview_and_connection_retry(configured, monkeypatch):
    original = worker.psycopg.AsyncConnection.connect
    db = await original(configured.database_url.get_secret_value(), autocommit=True)
    connect = AsyncMock(side_effect=[psycopg.OperationalError(), db])
    monkeypatch.setattr(worker.psycopg.AsyncConnection, "connect", connect)
    count = worker.Repository.pending_count

    async def checked(repo):
        cur = await repo.db.execute("SHOW transaction_read_only")
        assert (await cur.fetchone())[0] == "on"
        return await count(repo)

    monkeypatch.setattr(worker.Repository, "pending_count", checked)
    result = await worker.run_once(configured, None, dry_run=True)
    assert result.retries == 1 and result.pending == 2
    assert db.closed
