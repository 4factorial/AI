import asyncio
import logging
from contextlib import asynccontextmanager
from secrets import compare_digest
from time import perf_counter
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg import Error
from pydantic import ValidationError

from app.analysis.notice import analyze_notice
from app.config import Settings
from app.db.pool import Database
from app.generation.ollama import Ollama
from app.generation.openrouter import OpenRouter
from app.generation.provider import GenerationError, Unavailable
from app.generation.service import AnswerService
from app.providers import Encoder, LocalEncoder, RagService
from app.reasoning.engine import ReasonRequest, ReasonResult
from app.reasoning.service import reason
from app.retrieval.openrouter import (
    OpenRouterEncoder,
    OpenRouterReranker,
    RetrievalClient,
    RetrievalError,
    encode_texts,
)
from app.retrieval.policy import SearchRequest
from app.retrieval.reranker import LocalReranker, Reranker
from app.retrieval.service import InvalidQueryVector, Retriever, SearchResponse
from app.schemas import (
    AnswerRequest,
    EmbeddingItem,
    EmbeddingRequest,
    EmbeddingResponse,
    NoticeAnalysis,
    NoticeText,
    RagResult,
)

logger = logging.getLogger("uvicorn.error")
bearer = HTTPBearer(auto_error=False)


def create_app(
    settings: Settings | None = None,
    *,
    rag: RagService | None = None,
    encoder: Encoder | OpenRouterEncoder | None = None,
    reranker: Reranker | OpenRouterReranker | None = None,
) -> FastAPI:
    settings = settings or Settings()
    encoder_slot = asyncio.Semaphore(1)
    local_encoder = None
    if encoder is None and settings.local_embeddings:
        encoder = local_encoder = LocalEncoder(settings)

    local_reranker = None
    if (
        reranker is None
        and settings.reranker_mode != "off"
        and settings.reranker_provider == "local"
    ):
        reranker = local_reranker = LocalReranker(settings.embedding_device)

    @asynccontextmanager
    async def lifespan(api: FastAPI):
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as client:
            remote = RetrievalClient(client, settings)
            enc = encoder
            rr = reranker
            if enc is None and settings.embedding_provider == "openrouter":
                enc = OpenRouterEncoder(remote)
            if (
                rr is None
                and settings.reranker_provider == "openrouter"
                and settings.reranker_mode != "off"
            ):
                rr = OpenRouterReranker(remote)
            api.state.encoder = enc
            try:
                async with startup(api, enc, rr):
                    yield
            finally:
                del api.state.encoder

    @asynccontextmanager
    async def startup(
        api: FastAPI,
        encoder: Encoder | OpenRouterEncoder | None,
        reranker: Reranker | OpenRouterReranker | None,
    ):
        # Loading takes longer than the answer timeout, so do it before serving.
        if local_encoder is not None:
            await asyncio.to_thread(local_encoder.encode, ["준비"])
        if local_reranker is not None:
            try:
                await asyncio.to_thread(local_reranker.score, "준비", ["준비"])
            except Exception as exc:  # noqa: BLE001 - search works without reranking
                logger.warning("Reranker preload failed type=%s", type(exc).__name__)
        if settings.database_url is None:
            yield
            return
        database = Database(settings)
        async with database.pool:
            api.state.database = database
            api.state.retriever = Retriever(
                database,
                encoder,
                settings.bm25_cache_seconds,
                reranker=reranker,
                mode=settings.reranker_mode,
                candidates=settings.reranker_candidates,
                query_mode=settings.query_mode,
                adaptive_candidates=settings.adaptive_candidates,
                encoder_slot=encoder_slot,
            )
            if rag is not None or settings.answer_mode == "off":
                yield
                return
            async with httpx.AsyncClient(
                trust_env=False, follow_redirects=False
            ) as client:
                provider = (
                    OpenRouter if settings.llm_provider == "openrouter" else Ollama
                )
                api.state.answers = AnswerService(
                    api.state.retriever, settings, provider(client, settings)
                )
                try:
                    yield
                finally:
                    del api.state.answers

    api = FastAPI(title="KAU internal AI", version="0.1.0", lifespan=lifespan)

    @api.middleware("http")
    async def log_request(request: Request, call_next):
        started = perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:  # noqa: BLE001 - redact all provider errors
            # Provider errors may include document text, headers or a DSN.
            logger.error("AI backend failure type=%s", type(exc).__name__)
            response = JSONResponse({"detail": "backend_unavailable"}, status_code=503)
        route = request.scope.get("route")
        logger.info(
            "route=%s status=%d elapsed_ms=%.1f",
            getattr(route, "path", "unknown"),
            response.status_code,
            (perf_counter() - started) * 1000,
        )
        return response

    @api.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError):
        return JSONResponse({"detail": "invalid_request"}, status_code=422)

    @api.exception_handler(ResponseValidationError)
    async def invalid_output(request: Request, exc: ResponseValidationError):
        return JSONResponse({"detail": "invalid_backend_response"}, status_code=502)

    def authorize(
        token: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ):
        if settings.ai_api_key is None:
            raise HTTPException(503, "service_not_configured")
        if token is None or not compare_digest(
            token.credentials.encode(), settings.ai_api_key.get_secret_value().encode()
        ):
            raise HTTPException(
                401, "unauthorized", headers={"WWW-Authenticate": "Bearer"}
            )

    @api.get("/health")
    async def health():
        return {"status": "ok"}

    router = APIRouter(prefix="/v1", dependencies=[Depends(authorize)])

    @router.get("/health/database")
    async def database_health(request: Request):
        database = getattr(request.app.state, "database", None)
        if database is None:
            raise HTTPException(503, "database_not_configured")
        try:
            async with database.repository() as repo:
                await repo.check()
        except Error:
            raise HTTPException(503, "database_unavailable") from None
        return {"status": "ok"}

    @router.post("/search", response_model_exclude_unset=True)
    async def search(request: Request, payload: SearchRequest) -> SearchResponse:
        retriever = getattr(request.app.state, "retriever", None)
        if retriever is None:
            raise HTTPException(503, "database_not_configured")
        try:
            return await retriever.search(payload)
        except InvalidQueryVector:
            raise HTTPException(502, "invalid_embedding") from None
        except Error:
            raise HTTPException(503, "database_unavailable") from None

    @router.post("/reason")
    async def reason_from_notices(
        request: Request, payload: ReasonRequest
    ) -> ReasonResult:
        retriever = getattr(request.app.state, "retriever", None)
        if retriever is None:
            raise HTTPException(503, "database_not_configured")
        try:
            return await reason(
                retriever,
                payload,
                recovery=settings.evidence_recovery,
                linking=settings.entity_linking,
            )
        except InvalidQueryVector:
            raise HTTPException(502, "invalid_embedding") from None
        except Error:
            raise HTTPException(503, "database_unavailable") from None

    @router.post("/answer")
    async def answer(request: Request, payload: AnswerRequest) -> RagResult:
        provider = (
            rag if rag is not None else getattr(request.app.state, "answers", None)
        )
        if provider is None:
            raise HTTPException(503, "rag_not_configured")
        try:
            if payload.board is None:
                return await provider.answer(payload.question, payload.today)
            return await provider.answer(
                payload.question, payload.today, board=payload.board
            )
        except (GenerationError, InvalidQueryVector):
            raise HTTPException(502, "invalid_backend_response") from None
        except (Unavailable, TimeoutError, Error):
            raise HTTPException(503, "backend_unavailable") from None
        except ValidationError:
            raise HTTPException(422, "invalid_request") from None

    @router.post("/analyze")
    async def analyze(payload: NoticeText) -> NoticeAnalysis:
        if rag is not None:
            return await rag.analyze(payload)
        return await asyncio.to_thread(analyze_notice, payload)

    @router.post("/embeddings")
    async def embeddings(
        request: Request, payload: EmbeddingRequest
    ) -> EmbeddingResponse:
        if payload.model != settings.active_embedding_model:
            raise HTTPException(400, "unsupported_model")
        active = getattr(request.app.state, "encoder", encoder)
        if active is None:
            raise HTTPException(503, "encoder_not_configured")
        try:
            vectors = await encode_texts(active, payload.input, slot=encoder_slot)
        except RetrievalError:
            raise HTTPException(503, "embedding_unavailable") from None
        if len(vectors) != len(payload.input):
            raise HTTPException(502, "invalid_embedding_count")
        try:
            data = [EmbeddingItem(index=i, embedding=v) for i, v in enumerate(vectors)]
        except ValidationError:
            raise HTTPException(502, "invalid_embedding") from None
        if any(not any(item.embedding) for item in data):
            raise HTTPException(502, "invalid_embedding")
        return EmbeddingResponse(model=payload.model, data=data)

    api.include_router(router)
    return api


app = create_app()
