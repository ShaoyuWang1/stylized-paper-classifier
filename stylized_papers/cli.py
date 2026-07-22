"""Unified command-line entry point for the paper pipeline."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path


COMMANDS = {
    "download": "Download and validate journal PDFs",
    "classify": "Run the active Management Science v2 classifier",
    "monitor": "Serve the read-only local dashboard",
    "legacy-classify": "Run the isolated v1 classifier for a legacy journal",
}


def _bootstrap_dependencies() -> None:
    """Expose the sibling downloader project and its managed dependencies."""
    projects_dir = Path(__file__).resolve().parents[2]
    downloader_dir = projects_dir / "paper-downloader"
    candidates = [downloader_dir]
    candidates.extend(sorted((downloader_dir / "venv" / "lib").glob("python*/site-packages")))
    for candidate in reversed(candidates):
        value = str(candidate)
        if candidate.exists() and value not in sys.path:
            sys.path.insert(0, value)


def _usage() -> str:
    commands = "\n".join(f"  {name:<17} {help_text}" for name, help_text in COMMANDS.items())
    return f"""usage: python -m stylized_papers <command> [options]

commands:
{commands}

Run `python -m stylized_papers <command> --help` for command-specific options.
"""


def _invoke(main_fn: Callable[[], int | None], command: str, args: Sequence[str]) -> int:
    previous = sys.argv
    try:
        sys.argv = [f"python -m stylized_papers {command}", *args]
        return int(main_fn() or 0)
    finally:
        sys.argv = previous


def _legacy_journal(args: list[str]) -> tuple[str, list[str]]:
    try:
        index = args.index("--journal")
        journal = args[index + 1].upper()
    except (ValueError, IndexError):
        raise SystemExit("legacy-classify requires --journal {msom,poms,mkt,isr}")
    if journal not in {"MSOM", "POMS", "MKT", "ISR"}:
        raise SystemExit("legacy-classify supports only msom, poms, mkt, and isr")
    return journal, [*args[:index], *args[index + 2 :]]


def _option_value(args: list[str], option: str) -> tuple[str | None, list[str]]:
    try:
        index = args.index(option)
    except ValueError:
        return None, args
    try:
        value = args[index + 1]
    except IndexError:
        raise SystemExit(f"{option} requires a value")
    return value, [*args[:index], *args[index + 2 :]]


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        print(_usage())
        return 0

    command, command_args = args[0], args[1:]
    _bootstrap_dependencies()
    if command == "download":
        journal, remaining = _option_value(command_args, "--journal")
        if journal and journal.casefold() == "ms":
            from .classification.full_runner import main as classify_main

            if "--download-only" not in remaining:
                remaining.append("--download-only")
            return _invoke(classify_main, command, remaining)
        from .download.cli import main as download_main

        return _invoke(download_main, command, command_args)
    if command == "classify":
        from .classification.full_runner import main as classify_main

        return _invoke(classify_main, command, command_args)
    if command == "monitor":
        from .monitoring.server import main as monitor_main

        return _invoke(monitor_main, command, command_args)
    if command == "legacy-classify":
        from .legacy.runner import run_year

        journal, legacy_args = _legacy_journal(command_args)
        return _invoke(lambda: run_year(journal), command, legacy_args)

    raise SystemExit(f"unknown command: {command!r}\n\n{_usage()}")
