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
