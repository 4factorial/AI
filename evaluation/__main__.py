"""Run locally against an explicit directory of saved responses."""

import argparse
from pathlib import Path

from .audit import blind
from .models import embed, judge
from .records import load
from .report import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("blind", "embed", "judge", "report"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--per-arm", type=int, default=30)
    args = parser.parse_args()
    items, responses = load(args.folder)
    if args.action == "blind":
        blind(args.folder, items, responses, args.per_arm)
    elif args.action == "judge":
        judge(args.folder, items, responses, args.port)
    elif args.action == "embed":
        embed(args.folder, items, responses, args.device)
    else:
        report(args.folder, items, responses, args.review)


if __name__ == "__main__":
    main()
