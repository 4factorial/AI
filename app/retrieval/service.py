import asyncio
import logging
from contextvars import copy_context
from math import isfinite
from time import monotonic
from typing import Literal

from app.db.pool import Database
from app.db.repository import vector_literal
from app.providers import Encoder
from app.retrieval.bm25 import BM25
from app.retrieval.policy import Plan, SearchRequest, plan_for
from app.retrieval.reranker import Reranker
from app.retrieval.store import Evidence, index_chunks, rank
from app.schemas import Contract

logger = logging.getLogger("uvicorn.error")


class SearchResponse(Contract):
    plan: Plan
    query_embedded: bool
    hits: list[Evidence]
    rerank_status: Literal["applied", "skipped", "fallback"] | None = None


class InvalidQueryVector(ValueError):
    pass


class Retriever:
    def __init__(
        self,
        database: Database,
        encoder: Encoder | None,
        ttl: float = 60,
        *,
        reranker: Reranker | None = None,
        mode: Literal["off", "fixed", "adaptive"] = "off",
        candidates: int = 20,
    ):
        self.reranker = reranker
        self.mode = mode
        self.candidates = candidates
        self.database = database
        self.encoder = encoder
        self.ttl = ttl
        self._lock = asyncio.Lock()
        self._rerank_slot = asyncio.Semaphore(1)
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
        depth = self.candidate_limit(plan)
        selection = plan.model_copy(update={"limit": depth})
        async with self.database.repository() as repo:
            hits = await rank(repo, selection, vector, scores)

        response = SearchResponse(
            plan=plan, query_embedded=vector is not None, hits=hits[: plan.limit]
        )
        if self.mode == "off":
            return response
        if not self._enabled(plan) or len(hits) < 2:
            response.rerank_status = "skipped"
            return response

        # Release the database connection before cross-encoder inference.
        try:
            logits = await self._score_candidates(request.question, hits)
            if (
                not isinstance(logits, list)
                or len(logits) != len(hits)
                or not all(
                    type(value) in (float, int) and isfinite(value) for value in logits
                )
            ):
                raise ValueError("Invalid reranker output")
            # Stable sort retains the first-stage order on ties.
            ordered = sorted(
                zip(hits, logits, strict=True), key=lambda pair: pair[1], reverse=True
            )
            response.hits = [
                hit.model_copy(update={"rerank_score": float(value)})
                for hit, value in ordered[: plan.limit]
            ]
            response.rerank_status = "applied"
        except Exception as exc:  # noqa: BLE001 - isolate optional model failures
            logger.warning("Reranking failed type=%s", type(exc).__name__)
            response.rerank_status = "fallback"
        return response

    async def _score_candidates(
        self, question: str, hits: list[Evidence]
    ) -> list[float]:
        if self.reranker is None:
            raise RuntimeError("Missing reranker")
        # Wait on the event loop, not inside a worker shared with BM25 and encoding.
        loop = asyncio.get_running_loop()
        await self._rerank_slot.acquire()
        try:
            job = loop.run_in_executor(
                None,
                copy_context().run,
                self.reranker.score,
                question,
                [h.body for h in hits],
            )
        except BaseException:
            self._rerank_slot.release()
            raise

        # Cancelling a search cannot stop synchronous inference. Only the worker's
        # completion may admit the next job, even after its caller has gone away.
        job.add_done_callback(self._rerank_finished)
        return await asyncio.shield(job)

    def _rerank_finished(self, job: asyncio.Future[list[float]]) -> None:
        self._rerank_slot.release()
        if not job.cancelled():
            job.exception()  # Observe failures even when the caller was cancelled.

    def _enabled(self, plan: Plan) -> bool:
        return self.mode == "fixed" or (
            self.mode == "adaptive" and plan.strategy in {"list", "compare"}
        )

    def candidate_limit(self, plan: Plan) -> int:
        if not self._enabled(plan):
            return plan.limit
        depth = (
            self.candidates
            if self.mode == "fixed"
            else (30 if plan.strategy == "list" else 20)
        )
        return max(plan.limit, depth)
