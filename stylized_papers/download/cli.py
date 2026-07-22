"""Download and validate the full MSOM or POMS PDF corpus."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Sequence

from .journal_corpus_v2 import (
    download_journal_pdfs,
    ensure_journal_metadata,
    get_journal_config,
    inventory_journal_sources,
    route_for_phase,
    session_factory_for,
)
from .ms_corpus_v2 import DownloadSummary, MonthSource, SessionFactory
from .runtime import exclusive_lock


MetadataLoader = Callable[..., list[MonthSource]]
InventoryFunction = Callable[..., dict[str, int]]
DownloaderFunction = Callable[..., DownloadSummary]
SessionFactoryResolver = Callable[..., SessionFactory]
LockFactory = Callable[..., object]


def status_path(root: str | Path, journal: str) -> Path:
    key = get_journal_config(journal).key
    return Path(root) / "status" / f"{key}_full_v2_download.json"


def failure_path(root: str | Path, journal: str) -> Path:
    key = get_journal_config(journal).key
    return Path(root) / "status" / f"{key}_full_v2_download_failures.json"


def journal_lock_path(root: str | Path, journal: str) -> Path:
    key = get_journal_config(journal).key
    return Path(root) / "status" / f"{key}_full_v2_download.lock"


def ebsco_lock_path(root: str | Path) -> Path:
    return Path(root) / "status" / "ebsco_download.lock"


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_status(root: str | Path, journal: str, event: dict) -> None:
    payload = dict(event)
    payload["updated_at"] = datetime.now().astimezone().isoformat()
    _write_json_atomic(status_path(root, journal), payload)


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", choices=("msom", "poms"), required=True)
    parser.add_argument(
        "--phase",
        choices=("primary", "ebsco-fallback"),
        default="primary",
    )
    parser.add_argument(
        "--start", type=date.fromisoformat, default=date(2015, 1, 1)
    )
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-attempts", type=_positive_int, default=3)
    return parser


def _inventory_payload(args, config, route, inventory) -> dict:
    return {
        "journal": config.key,
        "route": route,
        "phase": args.phase,
        "date_range": [args.start.isoformat(), args.end.isoformat()],
        "month_range": [
            f"{args.start.year:04d}-{args.start.month:02d}",
            f"{args.end.year:04d}-{args.end.month:02d}",
        ],
        "month_semantics": (
            "inclusive publication months; day components select boundary months"
        ),
        **inventory,
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    metadata_loader: MetadataLoader | None = None,
    inventory_fn: InventoryFunction | None = None,
    downloader_fn: DownloaderFunction | None = None,
    session_factory_resolver: SessionFactoryResolver | None = None,
    lock_factory: LockFactory | None = None,
) -> int:
    args = _parser().parse_args(argv)
    config = get_journal_config(args.journal)
    route = route_for_phase(config, args.phase)

    load_metadata = metadata_loader or ensure_journal_metadata
    build_inventory = inventory_fn or inventory_journal_sources
    download = downloader_fn or download_journal_pdfs
    resolve_session_factory = session_factory_resolver or session_factory_for
    acquire_lock = lock_factory or exclusive_lock

    def load_and_print_inventory() -> list[MonthSource]:
        sources = load_metadata(config, args.start, args.end, args.root)
        inventory = build_inventory(sources, config, args.root)
        print(
            json.dumps(
                _inventory_payload(args, config, route, inventory),
                ensure_ascii=False,
                indent=2,
            )
        )
        return sources

    if args.dry_run:
        load_and_print_inventory()
        return 0

    def emit_status(event: dict) -> None:
        payload = dict(event)
        payload.setdefault("journal", config.key)
        payload.setdefault("stage", "download")
        payload.setdefault("route", route)
        payload.setdefault("phase", args.phase)
        write_status(args.root, config.key, payload)

    def run_download(sources: list[MonthSource]) -> DownloadSummary:
        session_factory = resolve_session_factory(config, args.phase)
        return download(
            sources,
            config,
            args.phase,
            args.root,
            session_factory=session_factory,
            status_callback=emit_status,
            max_attempts=args.max_attempts,
            failure_checkpoint=failure_path(args.root, config.key),
            resume=args.resume,
        )

    with acquire_lock(journal_lock_path(args.root, config.key)):
        sources = load_and_print_inventory()
        if route == "ebsco":
            with acquire_lock(ebsco_lock_path(args.root)):
                summary = run_download(sources)
        else:
            summary = run_download(sources)
        state = "incomplete" if summary.failed else "completed"
        final_status = {
            "state": state,
            "journal": config.key,
            "stage": "download",
            "done": summary.total,
            "total": summary.total,
            "valid_existing": summary.valid_existing,
            "downloaded": summary.downloaded,
            "failed": len(summary.failed),
            "route": route,
            "phase": args.phase,
        }
        write_status(args.root, config.key, final_status)

    print(json.dumps(final_status, ensure_ascii=False, indent=2))
    return 2 if summary.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
