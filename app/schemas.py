from datetime import date
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    field_validator,
    model_validator,
)

DIMENSIONS = 1024
type Board = Literal["general", "academic"]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Vector = Annotated[
    list[FiniteFloat], Field(min_length=DIMENSIONS, max_length=DIMENSIONS)
]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnswerRequest(Contract):
    question: Text = Field(max_length=1000)
    today: date
    board: Board | None = None


class RagResult(Contract):
    answer: Text
    # BE public.notice_analyses.id, never the school's seq.
    notice_ids: list[Annotated[int, Field(strict=True, gt=0, le=2**63 - 1)]]

    @field_validator("answer", mode="before")
    @classmethod
    def postgres_text(cls, value: object) -> object:
        return value.replace("\x00", "") if isinstance(value, str) else value


class NoticeText(Contract):
    title: Text
    body: str
    posted_date: date
    attachment_text: str | None = None


class NoticeAnalysis(Contract):
    category: str | None
    application_start_at: AwareDatetime | None
    application_start_has_time: bool
    application_end_at: AwareDatetime | None
    application_end_has_time: bool
    target: str | None
    application_method: str | None

    @model_validator(mode="after")
    def check_dates(self) -> Self:
        if (self.application_start_has_time and self.application_start_at is None) or (
            self.application_end_has_time and self.application_end_at is None
        ):
            raise ValueError("A time flag requires a date")
        return self


class EmbeddingRequest(Contract):
    model: Text
    input: list[Annotated[Text, Field(max_length=8192)]] = Field(
        min_length=1, max_length=64
    )


class EmbeddingItem(Contract):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: Vector


class EmbeddingResponse(Contract):
    object: Literal["list"] = "list"
    model: str
    data: list[EmbeddingItem]
