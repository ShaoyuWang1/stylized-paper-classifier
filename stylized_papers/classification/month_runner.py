"""Safe CLI for read-only legacy-to-v2 month classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .models import CLASSIFIER_VERSION
from .pipeline import inspect_month, reclassify_month


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", required=True)
    parser.add_argument("--year", required=True, type=int)
    parser.add_argument("--month", required=True, type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--new-version",
        help="write to a new results_v2 namespace instead of overwriting",
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    return parser


def main() -> int:
    args = _parser().parse_args()
    journal = args.journal.lower()
    year_month = f"{args.year:04d}-{args.month:02d}"
    legacy = args.root / "results" / journal / f"{year_month}.json"
    if not legacy.is_file():
        raise SystemExit(f"Legacy result not found: {legacy}")

    inspection = inspect_month(legacy, root=args.root, limit=args.limit)
    print(json.dumps(inspection, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0
    if args.limit is None and not args.resume:
        raise SystemExit("Live classification requires --limit or --resume.")

    namespace = args.new_version or CLASSIFIER_VERSION
    output = (
        args.root
        / "results_v2"
        / namespace
        / journal
        / f"{year_month}.json"
    )
    result = reclassify_month(
        legacy,
        output,
        root=args.root,
        limit=args.limit,
        resume=args.resume,
    )
    print(json.dumps({"output": str(output), "counts": result["counts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
