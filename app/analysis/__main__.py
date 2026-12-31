"""Analyze UTF-8 NoticeText JSONL locally, preserving the order of records."""

import sys
from collections.abc import Iterable
from typing import TextIO

from pydantic import ValidationError

from app.analysis.notice import analyze_notice
from app.schemas import NoticeText


def run(lines: Iterable[str], out: TextIO, errors: TextIO) -> int:
    invalid = 0
    for line_number, line in enumerate(lines, start=1):
        try:
            notice = NoticeText.model_validate_json(line)
        except ValidationError:
            print(f"invalid notice on line {line_number}", file=errors)
            print("null", file=out)
            invalid += 1
            continue
        print(analyze_notice(notice).model_dump_json(), file=out)
    return int(invalid > 0)


if __name__ == "__main__":
    raise SystemExit(run(sys.stdin, sys.stdout, sys.stderr))
