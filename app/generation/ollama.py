"""Local, non-streaming chat. Never pass upstream bodies into exceptions or logs."""

import asyncio
import json

import httpx
from pydantic import ValidationError

from app.config import Settings
from app.generation.provider import (
    Completion,
    GenerationError,
    Request,
    Unavailable,
    record_usage,
)


class Ollama:
    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.settings = settings
        self.slot = asyncio.Semaphore(1)

    async def generate(self, request: Request) -> Completion:
        payload = {
            "model": self.settings.ollama_model,
            "stream": False,
            "think": False,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.prompt},
            ],
            "options": {
                "num_ctx": 8192,
                "num_predict": 256,
                "temperature": 0,
                "seed": 42,
            },
        }
        if request.schema:
            payload["format"] = request.schema
        try:
            async with self.slot:
                response = await self.client.post(
                    str(self.settings.ollama_url).rstrip("/") + "/api/chat",
                    json=payload,
                    timeout=self.settings.answer_timeout_seconds,
                )
                response.raise_for_status()
        except httpx.HTTPError:
            raise Unavailable from None
        try:
            result = Completion.model_validate(response.json())
        except (ValidationError, json.JSONDecodeError, UnicodeError):
            raise GenerationError from None
        if not result.done or result.done_reason != "stop":
            raise GenerationError
        record_usage("ollama", result, 0.0, "local_api")
        return result
