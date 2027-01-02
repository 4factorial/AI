import asyncio
from collections.abc import Callable
from contextvars import copy_context
from datetime import date
from threading import Lock
from typing import Protocol

from app.config import Settings
from app.schemas import Board, NoticeAnalysis, NoticeText, RagResult, Vector


class RagService(Protocol):
    async def answer(
        self, question: str, today: date, board: Board | None = None
    ) -> RagResult: ...
    async def analyze(self, notice: NoticeText) -> NoticeAnalysis: ...


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> list[Vector]: ...


class LocalEncoder:
    """Load once per process. Keep concurrent jobs off the same device."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = Lock()
        self._model = None

    def encode(self, texts: list[str]) -> list[Vector]:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                device = self.settings.embedding_device
                model = SentenceTransformer(
                    self.settings.embedding_model,
                    device=None if device == "auto" else device,
                    local_files_only=True,
                )
                model.max_seq_length = 512
                self._model = model
            return self._model.encode(
                texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False
            ).tolist()


async def run_serialized[T](
    slot: asyncio.Semaphore, function: Callable[..., T], *args: object
) -> T:
    """Queue on the event loop. A running thread owns the slot until it exits."""
    loop = asyncio.get_running_loop()
    await slot.acquire()
    try:
        job = loop.run_in_executor(None, copy_context().run, function, *args)
    except BaseException:
        slot.release()
        raise

    def finished(done: asyncio.Future[T]) -> None:
        slot.release()
        if not done.cancelled():
            done.exception()  # The caller may have left before the thread failed.

    job.add_done_callback(finished)
    return await asyncio.shield(job)
