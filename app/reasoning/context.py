"""Read live, same-notice sources. Chunk IDs are opaque crawler hashes."""

from dataclasses import dataclass

from psycopg.rows import dict_row

from app.db.repository import Repository
from app.retrieval.store import Evidence


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    origin: str
    source_url: str
    locator: str
    body: str


@dataclass(frozen=True)
class Context:
    published: str | None
    parent: str
    chunks: list[Passage]


# Validate the anchor and the BE mapping again, including after supplemental
# retrieval. Never read an attachment outside the crawler's indexed chunks.
SQL = """
SELECT n.published_at,
       CASE WHEN %(origin)s::text IS DISTINCT FROM 'attachment'
            AND jsonb_typeof(n.payload->'content') = 'string'
            AND length(n.payload->>'content') <= 32000
            THEN n.payload->>'content' END AS parent,
       x.parts
FROM crawl.notices n
JOIN public.notice_analyses a USING (source_id,notice_id)
JOIN crawl.chunks anchor USING (source_id,notice_id)
JOIN LATERAL (
    SELECT jsonb_agg(row_to_json(p) ORDER BY p.chunk_id) AS parts FROM (
        SELECT c.chunk_id, CASE WHEN c.origin='pdf' THEN 'attachment' ELSE c.origin END AS origin,
               c.source_url,c.locator,
               CASE WHEN length(c.body)<=4096 THEN c.body END AS body
        FROM crawl.chunks c
        WHERE c.source_id=n.source_id AND c.notice_id=n.notice_id
          AND c.origin IN ('notice','attachment','pdf')
          AND (%(origin)s::text IS NULL OR
                CASE WHEN c.origin='pdf' THEN 'attachment' ELSE c.origin END=%(origin)s)
          AND length(c.body)>0
        ORDER BY (c.chunk_id=anchor.chunk_id) DESC,(c.origin='notice') DESC,
                 c.source_url,length(c.locator),c.locator,c.chunk_id
        LIMIT 49
    ) p
) x ON true
WHERE n.source_id=%(source)s AND n.notice_id=%(notice)s AND n.status='ok'
  AND (%(origin)s::text='attachment' OR jsonb_typeof(n.payload->'content') IS DISTINCT FROM 'string'
       OR length(n.payload->>'content')<=32000)
  AND n.category=%(board)s AND n.title=%(title)s AND n.source_url=%(notice_url)s
  AND a.id=%(analysis)s AND anchor.chunk_id=%(anchor)s AND anchor.body=%(body)s
  AND anchor.source_url=%(url)s AND anchor.locator=%(locator)s
  AND CASE WHEN anchor.origin='pdf' THEN 'attachment' ELSE anchor.origin END=%(kind)s
"""


async def read_context(
    repo: Repository, hit: Evidence, origin: str | None
) -> Context | None:
    if origin and origin != hit.origin:
        return None
    args = {
        "source": repo.source,
        "notice": hit.notice_id,
        "board": hit.board,
        "title": hit.title,
        "notice_url": hit.notice_url,
        "analysis": hit.analysis_id,
        "anchor": hit.chunk_id,
        "body": hit.body,
        "url": hit.source_url,
        "locator": hit.locator,
        "kind": hit.origin,
        "origin": origin,
    }
    async with repo.db.cursor(row_factory=dict_row) as cur:
        await cur.execute(SQL, args)
        row = await cur.fetchone()
    # Truncation could hide a second, contradictory source.
    if (
        not row
        or not row["parts"]
        or len(row["parts"]) > 48
        or any(p["body"] is None for p in row["parts"])
    ):
        return None
    return Context(
        row["published_at"], row["parent"] or "", [Passage(**p) for p in row["parts"]]
    )


def adjacent(hit: Evidence, ctx: Context) -> list[Passage]:
    """Order by source offsets or numbered pages, never by the hash."""
    offsets = []
    for part in ctx.chunks:
        if (part.origin, part.source_url) != (hit.origin, hit.source_url):
            continue
        if hit.origin == "notice":
            body = part.body.removeprefix(hit.title + "\n").strip()
            position = ctx.parent.find(body)
            if not body or position < 0 or ctx.parent.count(body) != 1:
                continue
        elif (
            part.locator.isascii() and part.locator.isdigit() and len(part.locator) < 8
        ):
            position = int(part.locator)
        else:
            continue
        offsets.append((position, part))
    offsets.sort(key=lambda x: x[0])
    if len({x[0] for x in offsets}) != len(offsets):
        return []
    for index, (pos, part) in enumerate(offsets):
        if part.chunk_id == hit.chunk_id:
            return [
                p
                for n, p in offsets[max(0, index - 1) : index + 2]
                if abs(n - pos) <= (850 if hit.origin == "notice" else 1)
            ]
    return []
