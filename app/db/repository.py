"""Read crawler chunks, persist embeddings and return BE citation IDs."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from psycopg import AsyncConnection, sql
from psycopg.rows import class_row

from app.schemas import DIMENSIONS

PENDING = sql.SQL("""
FROM crawl.chunks c
JOIN crawl.notices n USING (source_id, notice_id)
WHERE c.source_id = %s AND n.status = 'ok'
  AND NOT EXISTS (
      SELECT 1 FROM crawl.embeddings e
      WHERE (e.source_id, e.notice_id, e.chunk_id) =
            (c.source_id, c.notice_id, c.chunk_id)
        AND e.model = %s AND e.dimension = %s
        AND e.content_hash = c.content_hash
        AND vector_norm(e.embedding) > 0
  )
""")


@dataclass(frozen=True, slots=True)
class Chunk:
    source_id: str
    notice_id: str
    chunk_id: str
    content_hash: str
    body: str


@dataclass(frozen=True, slots=True)
class Hit(Chunk):
    analysis_id: int
    title: str
    notice_url: str
    origin: str
    source_url: str
    locator: str
    similarity: float


def vector_literal(values: Sequence[float]) -> str:
    if len(values) != DIMENSIONS:
        raise ValueError("Expected 1024 dimensions")
    vector = [float(value) for value in values]
    norm = math.hypot(*vector)
    # pgvector uses float32. Reject a norm that would underflow or overflow.
    if not 1e-18 <= norm <= 1e18:
        raise ValueError("Invalid cosine vector")
    return str(vector)


def bounded_limit(limit: int) -> int:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Expected limit between 1 and 100")
    return limit


class Repository:
    """Use within one short transaction. Never hold it during model inference."""

    def __init__(self, db: AsyncConnection, source: str, model: str):
        self.db = db
        self.source = source
        self.model = model

    async def pending_count(self) -> int:
        cur = await self.db.execute(
            sql.SQL("SELECT count(*) ") + PENDING,
            (self.source, self.model, DIMENSIONS),
        )
        return (await cur.fetchone())[0]

    async def pending_chunks(
        self, limit: int = 64, *, after: tuple[str, str] | None = None
    ) -> list[Chunk]:
        query = (
            sql.SQL(
                "SELECT c.source_id, c.notice_id, c.chunk_id, c.content_hash, c.body "
            )
            + PENDING
        )
        params = [self.source, self.model, DIMENSIONS]
        if after is not None:
            query += sql.SQL(" AND (c.notice_id, c.chunk_id) > (%s, %s)")
            params.extend(after)
        query += sql.SQL(" ORDER BY c.notice_id, c.chunk_id LIMIT %s")
        async with self.db.cursor(row_factory=class_row(Chunk)) as cur:
            await cur.execute(query, [*params, bounded_limit(limit)])
            return await cur.fetchall()

    async def put_embedding(self, chunk: Chunk, values: Sequence[float]) -> bool:
        """Return False if the crawler changed or removed this chunk."""
        if chunk.source_id != self.source:
            raise ValueError("Unexpected source")
        vector = vector_literal(values)
        # Lock through the upsert so a competing crawler update must wait.
        cur = await self.db.execute(
            """
            WITH current_chunk AS (
                SELECT c.source_id, c.notice_id, c.chunk_id, c.content_hash
                FROM crawl.chunks c
                JOIN crawl.notices n USING (source_id, notice_id)
                WHERE c.source_id = %s AND c.notice_id = %s AND c.chunk_id = %s
                  AND c.content_hash = %s AND n.status = 'ok'
                FOR SHARE OF c
            )
            INSERT INTO crawl.embeddings
              (source_id, notice_id, chunk_id, content_hash, model, dimension, embedding)
            SELECT source_id, notice_id, chunk_id, content_hash, %s, %s, %s::vector
            FROM current_chunk
            ON CONFLICT (source_id, notice_id, chunk_id, model, dimension)
            DO UPDATE SET content_hash = excluded.content_hash,
                          embedding = excluded.embedding, updated_at = now()
            """,
            (
                self.source,
                chunk.notice_id,
                chunk.chunk_id,
                chunk.content_hash,
                self.model,
                DIMENSIONS,
                vector,
            ),
        )
        return cur.rowcount == 1

    async def search(self, values: Sequence[float], limit: int = 5) -> list[Hit]:
        async with self.db.cursor(row_factory=class_row(Hit)) as cur:
            await cur.execute(
                """
                SELECT c.source_id, c.notice_id, c.chunk_id, c.content_hash, c.body,
                       a.id AS analysis_id, n.title, n.source_url AS notice_url,
                       c.origin, c.source_url, c.locator,
                       1 - (e.embedding <=> %s::vector) AS similarity
                FROM crawl.embeddings e
                JOIN crawl.chunks c USING (source_id, notice_id, chunk_id)
                JOIN crawl.notices n USING (source_id, notice_id)
                JOIN public.notice_analyses a USING (source_id, notice_id)
                WHERE e.source_id = %s AND e.model = %s AND e.dimension = %s
                  AND e.content_hash = c.content_hash AND n.status = 'ok'
                  AND vector_norm(e.embedding) > 0
                ORDER BY similarity DESC, c.notice_id, c.chunk_id
                LIMIT %s
                """,
                (
                    vector_literal(values),
                    self.source,
                    self.model,
                    DIMENSIONS,
                    bounded_limit(limit),
                ),
            )
            return await cur.fetchall()

    async def check(self) -> None:
        """Plan the real read queries without fetching notice text."""
        await self.db.execute(
            """
            SELECT n.status, n.title, n.source_url, c.origin, c.locator, c.source_url,
                   c.body, c.content_hash, a.id, e.model, e.dimension, e.content_hash,
                   vector_norm(e.embedding), e.embedding <=> e.embedding
            FROM crawl.chunks c
            JOIN crawl.notices n USING (source_id, notice_id)
            JOIN public.notice_analyses a USING (source_id, notice_id)
            JOIN crawl.embeddings e USING (source_id, notice_id, chunk_id)
            LIMIT 0
            """
        )
