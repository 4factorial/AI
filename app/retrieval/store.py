"""Use the same live eligibility check for both retrieval paths."""

from collections.abc import Sequence

from psycopg import sql
from psycopg.rows import class_row

from app.db.repository import Chunk, Repository, vector_literal
from app.retrieval.bm25 import Key
from app.retrieval.policy import Plan
from app.schemas import DIMENSIONS, Contract


class Evidence(Contract):
    analysis_id: int
    notice_id: str
    title: str
    board: str
    notice_url: str
    chunk_id: str
    origin: str
    source_url: str
    locator: str
    body: str
    similarity: float | None
    bm25: float
    score: float
    condition_checks: dict[str, bool | None] | None = None
    rerank_score: float | None = None


ELIGIBLE = sql.SQL("""
    FROM crawl.chunks c
    JOIN crawl.notices n USING (source_id, notice_id)
    JOIN public.notice_analyses a USING (source_id, notice_id)
    WHERE c.source_id = %(source)s AND n.status = 'ok' AND btrim(c.body) <> ''
""")


async def index_chunks(repo: Repository) -> list[Chunk]:
    query = (
        sql.SQL("SELECT c.source_id,c.notice_id,c.chunk_id,c.content_hash,c.body ")
        + ELIGIBLE
    )
    async with repo.db.cursor(row_factory=class_row(Chunk)) as cur:
        await cur.execute(query, {"source": repo.source})
        return await cur.fetchall()


# Return only the winning chunks. Keyword-only hits are allowed before a
# notice has been embedded. Never substitute a vector from another model.
RANK = (
    sql.SQL("""
    WITH eligible AS (
        SELECT c.source_id,c.notice_id,c.chunk_id,c.content_hash,c.body,c.source_url,c.locator,
               CASE WHEN c.origin='pdf' THEN 'attachment' ELSE c.origin END AS origin,
               a.id AS analysis_id,n.title,n.category AS board,
               n.source_url AS notice_url
""")
    + ELIGIBLE
    + sql.SQL("""
        AND (%(board)s::text IS NULL OR n.category=%(board)s)
    ), keywords AS (
        SELECT * FROM unnest(%(notices)s::text[],%(chunks)s::text[],
                              %(hashes)s::text[],%(scores)s::float8[])
            AS kw(notice_id,chunk_id,content_hash,bm25)
    ), candidates AS (
        SELECT c.*,coalesce(kw.bm25,0) AS bm25,
            CASE WHEN e.dimension=%(dimension)s AND vector_norm(e.embedding)>0
                 THEN 1-(e.embedding <=> %(vector)s::vector) END AS similarity
        FROM eligible c
        LEFT JOIN keywords kw USING (notice_id,chunk_id,content_hash)
        LEFT JOIN crawl.embeddings e ON %(vector)s::vector IS NOT NULL
          AND e.source_id=c.source_id AND e.notice_id=c.notice_id
          AND e.chunk_id=c.chunk_id AND e.content_hash=c.content_hash
          AND e.model=%(model)s AND e.dimension=%(dimension)s
        WHERE (%(origin)s::text IS NULL OR c.origin=%(origin)s)
    ), blended AS (
        SELECT *,coalesce(similarity,0)
            + %(weight)s::float8 * bm25 / greatest(1.0,max(bm25) OVER ())
            + CASE WHEN %(prefer_attachment)s AND origin='attachment'
                   THEN 0.05 ELSE 0 END AS score
        FROM candidates WHERE bm25>0 OR similarity>0
    ), best AS (
        SELECT DISTINCT ON (analysis_id) *
        FROM blended
        ORDER BY analysis_id,score DESC,bm25 DESC,chunk_id
    )
    SELECT analysis_id,notice_id,title,board,notice_url,chunk_id,origin,
           source_url,locator,body,similarity,bm25,score
    FROM best ORDER BY score DESC,bm25 DESC,analysis_id LIMIT %(limit)s
""")
)


async def rank(
    repo: Repository,
    plan: Plan,
    vector: Sequence[float] | None,
    scores: dict[Key, float],
) -> list[Evidence]:
    params = {
        "source": repo.source,
        "model": repo.model,
        "dimension": DIMENSIONS,
        "board": plan.board,
        "origin": plan.origin,
        "notices": [key[0] for key in scores],
        "chunks": [key[1] for key in scores],
        "hashes": [key[2] for key in scores],
        "scores": list(scores.values()),
        "vector": vector_literal(vector) if vector is not None else None,
        "weight": plan.bm25_weight,
        "limit": plan.limit,
        "prefer_attachment": plan.prefer_attachment,
    }
    async with repo.db.cursor(row_factory=class_row(Evidence)) as cur:
        await cur.execute(RANK, params)
        return await cur.fetchall()
