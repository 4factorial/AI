"""Produce a blinded, one-response-per-question review sheet."""

import csv
import random
from pathlib import Path

from .records import Item, Response, dump


def sample(responses: list[Response], per_arm: int, seed: int) -> list[Response]:
    if per_arm < 1:
        raise ValueError("Positive sample size required")
    arms = sorted({r.arm for r in responses})
    pool = {(r.case, r.arm): r for r in responses}
    rng = random.Random(seed)
    names = rng.sample(sorted({r.case for r in responses}), len(arms) * per_arm)
    chosen = [pool[name, arms[i % len(arms)]] for i, name in enumerate(names)]
    rng.shuffle(chosen)
    return chosen


def spreadsheet(value: str) -> str:
    return "'" + value if value.lstrip().startswith(("=", "-", "+", "@")) else value


def blind(
    folder: Path,
    items: dict[str, Item],
    responses: list[Response],
    per_arm: int = 30,
    seed: int = 1401,
) -> None:
    selected = sample(responses, per_arm, seed)
    with (folder / "review.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "index",
                "question",
                "reference",
                "answer",
                "required",
                "optional",
                "cited",
                "correct",
            ]
        )
        for n, r in enumerate(selected, 1):
            i = items[r.case]
            writer.writerow(
                [
                    n,
                    spreadsheet(i.question),
                    spreadsheet(i.reference),
                    spreadsheet(r.answer),
                    dump(i.required_ids),
                    dump(i.support),
                    dump(r.ids),
                    "",
                ]
            )
    with (folder / "review-map.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "case", "arm"])
        for n, r in enumerate(selected, 1):
            writer.writerow([n, r.case, r.arm])
