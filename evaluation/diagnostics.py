"""Diagnostics independent of evaluator thresholds or model output scores."""

import re
from decimal import Decimal

from .records import Item, Response

# Only self-contained quantity replies with one value and a known unit.
SINGLE = re.compile(
    r"(?P<n>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?P<scale>[천만]?)\s*"
    r"(?P<unit>원|분|일|명|학점|시간)(?:\s*(?P<direction>남았습니다|남았어요|남음|지났습니다|지남))?"
    r"(?:\s*(?:차이|입니다|이에요|예요|차이입니다))?[.!]?"
)


def numeric_control(item: Item, r: Response) -> bool | None:
    """Mechanical cross-check on replies with direction and unambiguous units."""
    if (
        type(item.value) is not int
        or item.kind not in ("value", "number", "remaining")
        or not r.valid
    ):
        return None
    if set(item.required_ids) != set(r.ids):
        return None
    m = SINGLE.fullmatch(r.answer.strip())
    if not m or (m["scale"] and m["unit"] != "원"):
        return None
    amount = (
        Decimal(m["n"].replace(",", "")) * {"": 1, "만": 10000, "천": 1000}[m["scale"]]
    )
    if m["direction"] in ("지남", "지났습니다"):
        amount = -amount
    if m["direction"] is None and item.value < 0:
        return None
    return amount == item.value and m["unit"] == item.unit
