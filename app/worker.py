"""Incrementally embed crawler chunks. Run once by default, or poll on a timer."""

import argparse
import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from time import perf_counter

import httpx
import psycopg
from psycopg import errors

from app.config import Settings
from app.db.repository import Chunk, Repository, vector_literal
from app.providers import Encoder, LocalEncoder
from app.retrieval.openrouter import (
    OpenRouterEncoder,
    RetrievalClient,
    RetrievalError,
    encode_texts,
)

TRANSIENT_DB = (
    errors.DeadlockDetected,
    errors.SerializationFailure,
    errors.LockNotAvailable,
    errors.QueryCanceled,
)


@dataclass
class Stats:
    pending: int = 0
    selected: int = 0
    saved: int = 0
    stale: int = 0
    failed: int = 0
    retries: int = 0
    busy: bool = False


async def retry[T](
    operation: Callable[[], Awaitable[T]],
    exceptions: tuple[type[Exception], ...],
    retries: int,
    stats: Stats,
) -> T:
    for attempt in range(retries + 1):
        try:
            return await operation()
        except exceptions:
            if attempt == retries:
                raise
            stats.retries += 1
            await asyncio.sleep(0.25 * 2**attempt)
    raise ValueError("Negative retry count")


async def process_batch(
    repo: Repository,
    encoder: Encoder | OpenRouterEncoder,
    chunks: list[Chunk],
    retries: int,
    stats: Stats,
):
    async def encode():
        vectors = await encode_texts(encoder, [c.body for c in chunks])
        if len(vectors) != len(chunks):
            raise ValueError("Encoder output count mismatch")
        return vectors

    try:
        vectors = await retry(encode, (TimeoutError, ConnectionError), retries, stats)
    except (TimeoutError, ConnectionError, ValueError, RetrievalError):
        stats.failed += len(chunks)
        return

    valid = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        try:
            vector_literal(vector)
        except (ValueError, TypeError, OverflowError):
            stats.failed += 1
        else:
            valid.append((chunk, vector))

    async def save():
        # Only count successful writes after the transaction commits.
        saved = 0
        async with repo.db.transaction():
            for chunk, vector in valid:
                saved += await repo.put_embedding(chunk, vector)
        return saved

    if valid:
        saved = await retry(save, TRANSIENT_DB, retries, stats)
        stats.saved += saved
        stats.stale += len(valid) - saved


async def run_once(
    settings: Settings,
    encoder: Encoder | OpenRouterEncoder | None,
    *,
    dry_run: bool = False,
    limit: int | None = None,
    batch_size: int = 32,
    retries: int = 2,
    stats: Stats | None = None,
) -> Stats:
    if not settings.database_url:
        raise ValueError("DATABASE_URL required")
    if (
        not 1 <= batch_size <= 100
        or not 0 <= retries <= 5
        or (limit is not None and limit < 1)
    ):
        raise ValueError("Invalid worker limits")

    if stats is None:
        stats = Stats()
    timeout = settings.database_timeout_seconds

    # A private session owns the advisory lock. Closing it releases the lock,
    # including on errors. Do not return a locked session to the API pool.
    async def connect():
        return await psycopg.AsyncConnection.connect(
            settings.database_url.get_secret_value(),
            autocommit=True,
            connect_timeout=timeout,
            options=f"-c statement_timeout={timeout * 1000}",
        )

    async with await retry(connect, (psycopg.OperationalError,), retries, stats) as db:
        repo = Repository(db, settings.crawl_source_id, settings.vector_model)
        if dry_run:
            async with db.transaction():
                await db.execute("SET TRANSACTION READ ONLY")
                stats.pending = await repo.pending_count()
            stats.selected = min(limit or stats.pending, stats.pending)
            return stats

        if encoder is None:
            raise ValueError("Encoder required")
        lock = json.dumps(["kau-embedding", repo.source, repo.model])
        cur = await db.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (lock,)
        )
        if not (await cur.fetchone())[0]:
            stats.busy = True
            return stats

        stats.pending = await retry(repo.pending_count, TRANSIENT_DB, retries, stats)
        budget = min(limit or stats.pending, stats.pending)
        after = None
        while stats.selected < budget:
            size = min(batch_size, budget - stats.selected)
            chunks = await retry(
                lambda size=size, after=after: repo.pending_chunks(size, after=after),
                TRANSIENT_DB,
                retries,
                stats,
            )
            if not chunks:
                break
            stats.selected += len(chunks)
            after = (chunks[-1].notice_id, chunks[-1].chunk_id)
            await process_batch(repo, encoder, chunks, retries, stats)
    return stats


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Count only, without loading a model"
    )
    parser.add_argument("--limit", type=int, help="Maximum chunks per pass")
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Chunks per DB batch (1-100)"
    )
    parser.add_argument(
        "--retries", type=int, default=2, help="Retries per transient failure (0-5)"
    )
    parser.add_argument("--interval", type=int, help="Seconds to wait between passes")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 1 <= args.batch_size <= 100 or not 0 <= args.retries <= 5:
        parser.error("Expected --batch-size 1-100 and --retries 0-5")
    if args.interval is not None and (args.interval < 1 or args.dry_run):
        parser.error(
            "--interval requires a positive value and cannot be used with --dry-run"
        )
    return args


def report(
    stats: Stats, dry_run: bool, start: float, error: BaseException | None = None
):
    result = {
        **asdict(stats),
        "dry_run": dry_run,
        "seconds": round(perf_counter() - start, 3),
    }
    if error is not None:
        result.update(status="interrupted", error=type(error).__name__)
    print(json.dumps(result), flush=True)


async def main(args):
    try:
        settings = Settings()
        if not settings.database_url:
            print('{"error":"DATABASE_URL required"}', flush=True)
            return 2
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as client:
            encoder: Encoder | OpenRouterEncoder | None = None
            if not args.dry_run:
                if settings.embedding_provider == "openrouter":
                    encoder = OpenRouterEncoder(RetrievalClient(client, settings))
                elif settings.local_embeddings:
                    encoder = LocalEncoder(settings)
                else:
                    print(
                        '{"error":"Enable local or hosted embeddings for writes"}',
                        flush=True,
                    )
                    return 2
            while True:
                # Keep ownership of this pass's counters even if run_once raises.
                stats = Stats()
                start = perf_counter()
                try:
                    stats = await run_once(
                        settings,
                        encoder,
                        dry_run=args.dry_run,
                        limit=args.limit,
                        batch_size=args.batch_size,
                        retries=args.retries,
                        stats=stats,
                    )
                except (asyncio.CancelledError, KeyboardInterrupt) as exc:
                    report(stats, args.dry_run, start, exc)
                    raise
                except Exception as exc:  # noqa: BLE001 - report type only, never raw messages
                    report(stats, args.dry_run, start, exc)
                    if args.interval is None or not isinstance(
                        exc, psycopg.OperationalError
                    ):
                        return 1
                    # Reconnect with fresh counters and reacquire the lock next pass.
                    await asyncio.sleep(args.interval)
                    continue
                report(stats, args.dry_run, start)
                if args.interval is None:
                    return int(stats.failed > 0)
                await asyncio.sleep(args.interval)
    except Exception as exc:  # noqa: BLE001 - never print credentials or source text
        print(json.dumps({"error": type(exc).__name__}), flush=True)
        return 1


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main(parse_args())))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
