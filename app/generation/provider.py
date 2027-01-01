"""Internal contract shared by local and hosted chat providers."""

import logging
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger("uvicorn.error")


class GenerationError(Exception):
    """Unexpected model response."""


class Unavailable(Exception):
    """The selected provider could not complete the request."""


class Message(BaseModel):
    content: str = Field(max_length=12000)


class Completion(BaseModel):
    model_config = ConfigDict(strict=True)
    done: bool
    done_reason: str
    message: Message
    prompt_eval_count: int = Field(ge=0)
    eval_count: int = Field(ge=0)


@dataclass(frozen=True)
class Request:
    system: str
    prompt: str
    schema: dict | None


class LLMProvider(Protocol):
    async def generate(self, request: Request) -> Completion: ...


def record_usage(
    provider: str, result: Completion, cost: float | None, source: str
) -> None:
    logger.info(
        "llm_provider=%s input_tokens=%d output_tokens=%d cost_usd=%s cost_source=%s",
        provider,
        result.prompt_eval_count,
        result.eval_count,
        "unknown" if cost is None else f"{cost:.10f}",
        source,
    )
