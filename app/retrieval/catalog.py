"""Read one snapshot of a board's topic, without vector or top-k cutoffs."""

from collections.abc import AsyncIterator
from dataclasses import dataclass

from psycopg.rows import class_row

from app.db.repository import Repository
from app.schemas import Board


@dataclass(frozen=True)
class Listing:
    analysis_id: int | None
    board: str
    title: str
    published: str | None
    body: str | None
    attachment: str | None
    truncated: bool = False


# A missing BE mapping must not resurrect an older version. Keep the row for
# conflict detection, but never emit that notice or an unverified source ID.
QUERY = """
SELECT a.id AS analysis_id, n.category AS board, n.title,
       n.published_at AS published,
       CASE WHEN jsonb_typeof(n.payload->'content')='string'
            THEN CASE WHEN length(n.payload->>'content') <= 32000
                      THEN n.payload->>'content' END
            ELSE coalesce(parts.body, '') END AS body,
       parts.attachment,
       (parts.attachment IS NULL AND parts.has_attachment)
       OR (parts.body IS NULL AND parts.has_body
           AND jsonb_typeof(n.payload->'content') IS DISTINCT FROM 'string') AS truncated
FROM crawl.notices n
LEFT JOIN public.notice_analyses a USING (source_id,notice_id)
JOIN LATERAL (
    SELECT bool_or(c.origin IN ('attachment','pdf')) AS has_attachment,
           bool_or(c.origin='notice') AS has_body,
           CASE WHEN sum(length(c.body)) FILTER (WHERE c.origin='notice')<=32000
                THEN string_agg(c.body, E'\\n' ORDER BY c.chunk_id)
                     FILTER (WHERE c.origin='notice') END AS body,
           CASE WHEN sum(length(c.body)) FILTER (WHERE c.origin IN ('attachment','pdf'))<=32000
                THEN string_agg(c.body, E'\\n' ORDER BY c.source_url, length(c.locator),
                                c.locator, c.chunk_id)
                     FILTER (WHERE c.origin IN ('attachment','pdf')) END AS attachment
    FROM crawl.chunks c
    WHERE c.source_id=n.source_id AND c.notice_id=n.notice_id
      AND c.origin IN ('notice','attachment','pdf') AND btrim(c.body)<>''
    HAVING count(*)>0
) parts ON true
WHERE n.source_id=%(source)s AND n.status='ok'
  AND n.category IN ('general','academic')
  AND (%(board)s::text IS NULL OR n.category=%(board)s)
  AND regexp_replace(n.title, '[[:space:]]+', '', 'g') LIKE ANY(%(topics)s::text[])
ORDER BY n.category, n.notice_id
"""


async def catalog(
    repo: Repository, board: Board | None, topics: tuple[str, ...]
) -> AsyncIterator[list[Listing]]:
    params = {
        "source": repo.source,
        "board": board,
        "topics": [f"%{t}%" for t in topics],
    }
    async with repo.db.cursor("open_list", row_factory=class_row(Listing)) as cur:
        await cur.execute(QUERY, params)
        while rows := await cur.fetchmany(64):
            yield rows
