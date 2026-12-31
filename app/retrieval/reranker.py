"""Local query/evidence cross-encoder. Only enabled deployments need torch."""

from threading import Lock
from typing import Protocol


class Reranker(Protocol):
    def score(self, question: str, documents: list[str]) -> list[float]: ...


class LocalReranker:
    def __init__(self, device: str = "auto"):
        self.device = device
        self._lock = Lock()
        self._model = None

    def _load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        name = "BAAI/bge-reranker-v2-m3"
        device = self.device
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        self._tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(
                name,
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.float32 if device == "cpu" else torch.float16,
            )
            .to(device)
            .eval()
        )

    def score(self, question: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        import torch

        with self._lock, torch.inference_mode():
            if self._model is None:
                self._load()
            scores = []
            for start in range(0, len(documents), 10):
                batch = documents[start : start + 10]
                inputs = self._tokenizer(
                    [question] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to(self._model.device)
                scores.extend(self._model(**inputs).logits.squeeze(-1).float().tolist())
            return scores
