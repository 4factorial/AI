from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from psycopg_pool import AsyncConnectionPool

from app.config import Settings
from app.db.repository import Repository


class Database:
    def __init__(self, settings: Settings):
        if settings.database_url is None:
            raise ValueError("DATABASE_URL required")
        self.settings = settings
        timeout = settings.database_timeout_seconds
        self.pool = AsyncConnectionPool(
            settings.database_url.get_secret_value(),
            open=False,
            min_size=0,
            max_size=settings.database_pool_size,
            timeout=timeout,
            max_waiting=32,
            kwargs={
                "connect_timeout": timeout,
                "options": f"-c statement_timeout={timeout * 1000}",
            },
            check=AsyncConnectionPool.check_connection,
        )

    @asynccontextmanager
    async def repository(self) -> AsyncIterator[Repository]:
        async with self.pool.connection() as db:
            yield Repository(
                db, self.settings.crawl_source_id, self.settings.embedding_model
            )
