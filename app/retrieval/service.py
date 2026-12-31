import asyncio
from time import monotonic

from app.db.pool import Database
from app.db.repository import vector_literal
from app.providers import Encoder
from app.retrieval.bm25 import BM25
from app.retrieval.policy import Plan, SearchRequest, plan_for
from app.retrieval.store import Evidence, index_chunks, rank
from app.schemas import Contract


class SearchResponse(Contract):
    plan: Plan
    query_embedded: bool
    hits: list[Evidence]


class InvalidQueryVector(ValueError):
    pass


class Retriever:
    def __init__(self, database: Database, encoder: Encoder | None, ttl: float = 60):
        self.database = database
        self.encoder = encoder
        self.ttl = ttl
        self._lock = asyncio.Lock()
        self._index: BM25 | None = None
        self._expires = 0.0

    async def _keywords(self) -> BM25:
        async with self._lock:
            if self._index is None or monotonic() >= self._expires:
                async with self.database.repository() as repo:
                    chunks = await index_chunks(repo)
                self._index = await asyncio.to_thread(BM25, chunks)
                self._expires = monotonic() + self.ttl
            return self._index

    async def search(self, request: SearchRequest) -> SearchResponse:
        plan = plan_for(request)
        index = await self._keywords()
        vector = None
        if self.encoder is None:
            plan = plan.model_copy(update={"bm25_weight": 1.0})
        else:
            vectors = await asyncio.to_thread(self.encoder.encode, [request.question])
            try:
                (vector,) = vectors
                vector_literal(vector)
            except (TypeError, ValueError, OverflowError) as exc:
                raise InvalidQueryVector from exc
        scores = await asyncio.to_thread(index.scores, request.question)
        async with self.database.repository() as repo:
            hits = await rank(repo, plan, vector, scores)
        return SearchResponse(plan=plan, query_embedded=vector is not None, hits=hits)
