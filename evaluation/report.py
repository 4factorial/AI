"""CSV exports and independent review agreement. Inputs stay on disk."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .audit import spreadsheet
from .compare import METHODS, citation, evaluate
from .diagnostics import numeric_control
from .models import judge_key, vector_key
from .records import Item, Response, dump


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def reference(
    folder: Path,
    path: Path,
    items: dict[str, Item],
    answers: dict[tuple[str, str], Response],
) -> dict[tuple[str, str], bool]:
    index = read_csv(folder / "review-map.csv")
    keys = {x["index"]: (x["case"], x["arm"]) for x in index}
    labels = {}
    if len(keys) != len(index) or len(set(keys.values())) != len(keys):
        raise ValueError("Review IDs must be unique")
    for row in read_csv(path):
        key = keys[row["index"]]
        item, answer = items[key[0]], answers[key]
        if (
            row["question"] != spreadsheet(item.question)
            or row["reference"] != spreadsheet(item.reference)
            or row["answer"] != spreadsheet(answer.answer)
            or row["required"] != dump(item.required_ids)
            or row["optional"] != dump(item.support)
            or row["cited"] != dump(answer.ids)
        ):
            raise ValueError("Review text or citations no longer match the response")
        if row["correct"] == "":
            continue
        if key in labels or row["correct"] not in ("0", "1"):
            raise ValueError("Use one binary decision per review")
        labels[key] = row["correct"] == "1"
    if not labels:
        raise ValueError("No review decisions")
    return labels


def agreement(actual: list[bool], predicted: list[bool]) -> dict:
    c = Counter(zip(actual, predicted, strict=True))
    tp, tn, fp, fn = c[True, True], c[False, False], c[False, True], c[True, False]
    n = len(actual)

    def ratio(a, b):
        return round(a / b, 6) if b else None

    if not n:
        raise ValueError("No labels")
    prop = (tp + tn) / n
    # Wilson interval for the observed agreement proportion.
    z = 1.96
    mid = prop + z * z / (2 * n)
    half = z * math.sqrt(prop * (1 - prop) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "disagreement": ratio(fp + fn, n),
        "agreement": ratio(tp + tn, n),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "low95": round((mid - half) / scale, 6),
        "high95": round((mid + half) / scale, 6),
    }


def cache(folder: Path):
    votes = {}
    similarities = {}
    models = set()
    with (folder / "judge.jsonl").open() as f:
        for line in f:
            x = json.loads(line)
            if (
                x["key"] in votes
                or type(x["vote"]) is not int
                or x["vote"] not in (0, 1)
            ):
                raise ValueError("Invalid judge cache")
            models.add(x["model"])
            votes[x["key"]] = bool(x["vote"])
    if len(models) != 1:
        raise ValueError("Expected one judge version")
    with (folder / "similarity.jsonl").open() as f:
        for line in f:
            x = json.loads(line)
            if x["key"] in similarities:
                raise ValueError("Duplicate semantic cache entry")
            similarities[x["key"]] = x["similarity"]
    return models.pop(), votes, similarities


def report(
    folder: Path, items: dict[str, Item], responses: list[Response], review: Path | None
):
    needs_models = any(r.valid and r.answer.strip() for r in responses)
    model, votes, sim = cache(folder) if needs_models else (None, {}, {})
    labels = (
        reference(folder, review, items, {(r.case, r.arm): r for r in responses})
        if review
        else {}
    )
    detailed = []
    grouped = defaultdict(list)
    predictions = {}
    numeric = {}
    for r in responses:
        item = items[r.case]
        score = 0.0
        vote = False
        if r.valid and r.answer.strip():
            # Missing predictions are errors, never silently interpreted as failures.
            score = sim[vector_key(item, r.answer)]
            vote = votes[judge_key(model, item, r.answer)]
        role = citation(item, r)
        decisions = evaluate(item, r, score, vote)
        row = {
            "case": r.case,
            "arm": r.arm,
            "kind": item.kind,
            "citation": role,
            "cosine": round(score, 6),
            "valid": int(r.valid),
        }
        for d in decisions:
            row[d.method] = int(d.passed)
            row[d.method + "_text"] = int(d.text_ok)
            row[d.method + "_refs"] = int(d.source_ok)
            for arm in ("*", r.arm):
                grouped[arm, d.method].append((d, r, role))
        if row["A"] != r.baseline:
            raise ValueError("Legacy replay mismatch")
        predictions[r.case, r.arm] = row
        control = numeric_control(item, r)
        if control is not None:
            numeric[r.case, r.arm] = control
        detailed.append(row)
    summary = []
    for (arm, method), values in sorted(grouped.items()):
        n = len(values)
        passed = sum(d.passed for d, _, _ in values)
        summary.append(
            {
                "arm": arm,
                "evaluator": method,
                "n": n,
                "passed": passed,
                "rate": round(passed / n, 6),
                "text_ok": sum(d.text_ok for d, _, _ in values),
                "source_ok": sum(d.source_ok for d, _, _ in values),
                "strict_pass": sum(
                    d.text_ok and role == "exact" for d, _, role in values
                ),
                "gains": sum(d.passed and not r.baseline for d, r, _ in values),
                "losses": sum(not d.passed and r.baseline for d, r, _ in values),
            }
        )
    write(folder / "decisions.csv", detailed)
    write(folder / "comparison.csv", summary)
    by_arm = {r.arm: {"generator": r.arm} for r in responses}
    for group in summary:
        if group["arm"] != "*":
            by_arm[group["arm"]][group["evaluator"]] = group["passed"]
    write(folder / "matrix.csv", [by_arm[arm] for arm in sorted(by_arm)])
    # Keep review queues independent of the score. An A/G disagreement
    # is not evidence that either decision is necessarily correct.
    with (folder / "changes.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "case",
                "arm",
                "previous",
                "hybrid",
                "citation",
                "question",
                "reference",
                "answer",
                "required",
                "cited",
            ]
        )
        for r in responses:
            row = predictions[r.case, r.arm]
            if row["A"] == row["G"]:
                continue
            i = items[r.case]
            writer.writerow(
                [
                    r.case,
                    r.arm,
                    row["A"],
                    row["G"],
                    row["citation"],
                    spreadsheet(i.question),
                    spreadsheet(i.reference),
                    spreadsheet(r.answer),
                    dump(i.required_ids),
                    dump(r.ids),
                ]
            )
    if not numeric:
        (folder / "numeric-check.csv").unlink(missing_ok=True)
    else:
        write(
            folder / "numeric-check.csv",
            [
                {
                    "evaluator": m,
                    **agreement(
                        list(numeric.values()),
                        [bool(predictions[k][m]) for k in numeric],
                    ),
                }
                for m in METHODS
            ],
        )
    if not labels:
        for filename in ("agreement.csv", "review-results.csv"):
            (folder / filename).unlink(missing_ok=True)
    else:
        audit = [
            {
                "evaluator": m,
                **agreement(
                    list(labels.values()), [bool(predictions[k][m]) for k in labels]
                ),
            }
            for m in METHODS
        ]
        write(folder / "agreement.csv", audit)
        write(
            folder / "review-results.csv",
            [{"label": int(v), **predictions[k]} for k, v in labels.items()],
        )
    print(
        dump(
            {
                "pairs": len(detailed),
                "decisions": len(detailed) * len(METHODS),
                "reviewed": len(labels),
                "judge": model,
            }
        )
    )
