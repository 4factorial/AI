"""Opt-in OpenRouter Chat Completions client. No fallback to another model."""

import asyncio
import math
import re
import time
from email.utils import parsedate_to_datetime
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from app.analysis.notice import CONTACT
from app.config import Settings
from app.generation.provider import (
    Completion,
    GenerationError,
    Message,
    Request,
    Unavailable,
    record_usage,
)

URL = "https://openrouter.ai/api/v1/chat/completions"
RETRYABLE = {429, 502, 503, 504}
STUDENT_ID = re.compile(r"(?<!\d)20\d{8}(?!\d)")


class Usage(BaseModel):
    prompt_tokens: int = Field(ge=0, le=2**63 - 1)
    completion_tokens: int = Field(ge=0, le=2**63 - 1)
    cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class AssistantMessage(Message):
    refusal: None = None
    role: Literal["assistant"] = "assistant"


class Choice(BaseModel):
    finish_reason: Literal["stop"]
    message: AssistantMessage
    error: None = None


class Reply(BaseModel):
    choices: list[Choice] = Field(min_length=1, max_length=1)
    usage: Usage
    error: None = None


def retry_after(value: str | None, default: float) -> float:
    if not value:
        return default
    try:
        if value.strip().isascii() and value.strip().isdigit():
            seconds = float(value)
            return seconds if math.isfinite(seconds) else default
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (ValueError, TypeError, OverflowError, OSError):
        return default


def payload(model: str, request: Request) -> dict:
    # The source excerpts were filtered at prompt construction. Also cover
    # the question and any computed text before crossing the network boundary.
    prompt = STUDENT_ID.sub("[비공개]", CONTACT.sub("[비공개]", request.prompt))
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": request.system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 256,
        "stream": False,
        "reasoning": {"enabled": False},
        "provider": {"require_parameters": True, "data_collection": "deny"},
    }
    if request.schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "notice_answer",
                "strict": True,
                "schema": request.schema,
            },
        }
    return body


class OpenRouter:
    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.settings = settings
        self.slot = asyncio.Semaphore(settings.openrouter_concurrency)
        self.retry_at = 0.0

    async def generate(self, request: Request) -> Completion:
        key = self.settings.openrouter_api_key
        if not key:
            raise Unavailable
        body = payload(self.settings.openrouter_model, request)
        headers = {"Authorization": f"Bearer {key.get_secret_value()}"}
        timeout = self.settings.answer_timeout_seconds
        # AnswerService also bounds the entire path, including retrieval.
        deadline = asyncio.get_running_loop().time() + timeout
        async with asyncio.timeout_at(deadline), self.slot:
            response = await self._post(headers, body, deadline)
        try:
            data = response.json()
            if isinstance(data, dict) and data.get("error") is not None:
                raise Unavailable
            reply = Reply.model_validate(data, strict=True)
        except (ValueError, RecursionError, OverflowError):
            raise GenerationError from None

        usage = reply.usage
        result = Completion(
            done=True,
            done_reason="stop",
            message=reply.choices[0].message,
            prompt_eval_count=usage.prompt_tokens,
            eval_count=usage.completion_tokens,
        )
        self._record(result, usage)
        return result

    async def _post(self, headers: dict, body: dict, deadline: float) -> httpx.Response:
        loop = asyncio.get_running_loop()
        for attempt in range(self.settings.openrouter_max_retries + 1):
            remaining = deadline - loop.time()
            if remaining <= 0 or loop.time() < self.retry_at:
                raise Unavailable
            delay = 0.25 * 2**attempt
            try:
                response = await self.client.post(
                    URL,
                    headers=headers,
                    json=body,
                    timeout=remaining,
                    follow_redirects=False,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout):
                pass
            except httpx.HTTPError:
                # A read timeout may already have incurred a charge.
                raise Unavailable from None
            else:
                if response.status_code == 200:
                    return response
                if response.status_code not in RETRYABLE:
                    raise Unavailable
                delay = retry_after(response.headers.get("Retry-After"), delay)
                if response.status_code == 429:
                    self.retry_at = max(self.retry_at, loop.time() + delay)
            if (
                attempt == self.settings.openrouter_max_retries
                or loop.time() + delay >= deadline
            ):
                raise Unavailable
            await asyncio.sleep(delay)
        raise Unavailable

    def _record(self, result: Completion, usage: Usage) -> None:
        cost = usage.cost
        source = "reported" if cost is not None else "unknown"
        in_rate = self.settings.openrouter_input_usd_per_million
        out_rate = self.settings.openrouter_output_usd_per_million
        if cost is None and in_rate is not None and out_rate is not None:
            cost = (
                usage.prompt_tokens * in_rate + usage.completion_tokens * out_rate
            ) / 1_000_000
            source = "estimated"
        record_usage("openrouter", result, cost, source)
