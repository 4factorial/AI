"""Private, offline evaluation inputs. Neither module nor data is loaded by the API."""

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

Id = Annotated[int, Field(strict=True, gt=0)]
Text = Annotated[str, Field(min_length=1, max_length=2000)]
type Kind = Literal[
    "old_text",
    "text",
    "list",
    "winner",
    "value",
    "number",
    "condition",
    "eligible",
    "elig",
    "threshold",
    "empty",
    "abstain",
    "clock",
    "method",
    "process",
    "remaining",
]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")


class Item(Record):
    question: Text
    reference: Text
    kind: Kind
    required_ids: list[Id]
    support: dict[int, Text] = Field(default_factory=dict)
    terms: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    flag: StrictBool | None = None
    value: str | bool | int | None = None
    unit: str | None = None


class Response(Record):
    arm: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")
    answer: str = Field(max_length=4096)
    ids: list[Id]
    valid: StrictBool
    baseline: StrictBool
    baseline_text: StrictBool


def read[T: Record](path: Path, schema: type[T]) -> list[T]:
    with path.open(encoding="utf-8-sig") as f:
        return [schema.model_validate_json(line) for line in f]


def load(folder: Path) -> tuple[dict[str, Item], list[Response]]:
    items = read(folder / "items.jsonl", Item)
    by_case = {i.case: i for i in items}
    if not items or len(items) != len(by_case):
        raise ValueError("Empty or repeated case")
    for i in items:
        if any(n <= 0 for n in i.support) or len(i.required_ids) != len(
            set(i.required_ids)
        ):
            raise ValueError("Citation IDs must be distinct and positive")
        if (i.kind in ("abstain", "empty")) != (not i.required_ids):
            raise ValueError(
                "Reference missing required sources or unexpected abstention source"
            )
        if i.kind in ("value", "number", "remaining") and i.value is None:
            raise ValueError("Missing reference value")
        if type(i.value) is int and not (i.unit and i.unit.strip()):
            raise ValueError("Integer reference requires a unit")
        if i.kind in ("eligible", "elig", "condition", "threshold") and i.flag is None:
            raise ValueError("Missing expected polarity")
        if set(i.required_ids).intersection(i.support) or (
            not i.required_ids and i.support
        ):
            raise ValueError("Invalid citation policy")
    answers = read(folder / "responses.jsonl", Response)
    arms = {r.arm for r in answers}
    seen = set()
    for r in answers:
        key = (r.case, r.arm)
        if r.case not in by_case or key in seen:
            raise ValueError("Unexpected or duplicate case/arm pair")
        seen.add(key)
        if r.baseline != (
            r.valid
            and r.baseline_text
            and set(r.ids) == set(by_case[r.case].required_ids)
        ):
            raise ValueError("Recorded baseline disagrees with citation set")
    if not arms or len(seen) != len(by_case) * len(arms):
        raise ValueError("Incomplete evaluation matrix")
    return by_case, answers


def dump(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
