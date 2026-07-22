"""Durable all-PDF Management Science v2 corpus runner."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable

from .batch_judge import BATCH_RESPONSE_SCHEMA, judge_batch
from .models import (
    CLASSIFIER_VERSION,
    PARSER_VERSION,
    RUBRIC_VERSION,
    SCHEMA_VERSION,
    EvidencePacket,
    FinalDecision,
    V2Label,
)
from .supervisor import Account, ClaudeSupervisor
from stylized_papers.download.ms_corpus_v2 import (
    DownloadSummary,
    MonthSource,
    download_missing_pdfs,
    ensure_metadata,
)
from stylized_papers.download.ms_source_v2 import TERMINAL_FAILURE_REASONS
from stylized_papers.download.pdf_locator import resolve_valid_pdf
from stylized_papers.download.runtime import exclusive_lock
from .signals import Signal, extract_signals


JUDGE_CONFIG = {
    "transport": "claude-cli",
    "mode": "batched-dual-plus-adjudication",
    "model": "claude-sonnet-5",
    "effort": "medium",
}

_TERMINATION_SIGNALS = tuple(
    getattr(signal, name)
    for name in ("SIGTERM", "SIGHUP", "SIGINT")
    if hasattr(signal, name)
)

BatchClassifier = Callable[
    [list[tuple[EvidencePacket, list[Signal]]]], dict[str, FinalDecision]
]


def downloader_python() -> Path:
    """Return the Playwright runtime without binding the project to one host."""
    configured = os.environ.get("STYLIZED_DOWNLOADER_PYTHON")
    if configured:
        return Path(configured).expanduser()
    projects_dir = Path(__file__).resolve().parents[3]
    return projects_dir / "paper-downloader" / "venv" / "bin" / "python"


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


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


def _build_claude_supervisor(
    project: Path,
    *,
    poll_seconds: int | None = None,
) -> ClaudeSupervisor:
    kwargs: dict[str, Any] = {
        "accounts": (Account("primary", {}),),
        "state_path": project / "status/ms_full_v2_accounts.json",
    }
    if poll_seconds is not None:
        kwargs["poll_seconds"] = poll_seconds
    return ClaudeSupervisor(**kwargs)


def write_status(
    root: str | Path, event: dict, *, lane: str | None = None
) -> None:
    payload = dict(event)
    payload["updated_at"] = datetime.now().astimezone().isoformat()
    suffix = f"_{lane}" if lane else ""
    _write_json_atomic(
        Path(root) / "status" / f"ms_full_v2{suffix}.json", payload
    )


def result_path(root: str | Path, source: MonthSource) -> Path:
    return (
        Path(root)
        / "results_v2"
        / CLASSIFIER_VERSION
        / "ms"
        / f"{source.year:04d}-{source.month:02d}.json"
    )


def inventory_sources(
    sources: Iterable[MonthSource], root: str | Path = "."
) -> dict[str, int]:
    materialized = list(sources)
    records = [
        (source, entry)
        for source in materialized
        for entry in source.entries
    ]
    valid = sum(
        resolve_valid_pdf(
            entry, "ms", source.year, source.month, root=root
        )
        is not None
        for source, entry in records
    )
    dois = {
        str(entry.get("doi", "")).strip().casefold()
        for _, entry in records
        if str(entry.get("doi", "")).strip()
    }
    return {
        "months": len(materialized),
        "records": len(records),
        "unique_dois": len(dois),
        "valid_pdfs": valid,
        "missing_or_invalid_pdfs": len(records) - valid,
        "estimated_judge_calls_min": 2,
        "estimated_judge_calls_max": 3,
    }


def _blank_result(source: MonthSource) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "classifier_version": CLASSIFIER_VERSION,
        "parser_version": PARSER_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "judge_config": JUDGE_CONFIG,
        "metadata_source": str(source.path),
        "journal": "Management Science",
        "journal_abbr": "MS",
        "year": source.year,
        "month": source.month,
        "total_metadata": len(source.entries),
        "counts": {label.value: 0 for label in V2Label},
        "all": [],
    }


def _compatible(payload: dict) -> bool:
    return all(
        payload.get(key) == value
        for key, value in {
            "schema_version": SCHEMA_VERSION,
            "classifier_version": CLASSIFIER_VERSION,
            "parser_version": PARSER_VERSION,
            "rubric_version": RUBRIC_VERSION,
            "judge_config": JUDGE_CONFIG,
        }.items()
    )


def _refresh_counts(payload: dict) -> None:
    counts = Counter(record["label"] for record in payload["all"])
    payload["counts"] = {
        label.value: counts.get(label.value, 0) for label in V2Label
    }


def classify_sources(
    sources: Iterable[MonthSource],
    root: str | Path = ".",
    *,
    batch_classifier: BatchClassifier | None = None,
    batch_size: int = 8,
    resume: bool = False,
    supervisor: ClaudeSupervisor | None = None,
) -> dict[str, int]:
    from .evidence import extract_evidence

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    project = Path(root)
    if batch_classifier is None:
        active_supervisor = supervisor or _build_claude_supervisor(project)

        def batch_classifier(items):
            return judge_batch(
                items,
                lambda prompt, _role: active_supervisor.run(
                    prompt, BATCH_RESPONSE_SCHEMA
                ),
                max_items=batch_size,
            )

    skipped_pdf = 0
    for source in sources:
        output = result_path(project, source)
        if output.exists():
            if not resume:
                raise FileExistsError(f"v2 output already exists: {output}")
            payload = json.loads(output.read_text(encoding="utf-8"))
            if not _compatible(payload):
                raise ValueError(f"version-incompatible v2 output: {output}")
        else:
            payload = _blank_result(source)

        completed = {
            str(record.get("doi", "")).strip().casefold()
            for record in payload["all"]
        }
        pending: list[tuple[dict, Path]] = []
        for entry in source.entries:
            doi_key = str(entry.get("doi", "")).strip().casefold()
            if doi_key in completed:
                continue
            pdf = resolve_valid_pdf(
                entry, "ms", source.year, source.month, root=project
            )
            if pdf is None:
                skipped_pdf += 1
                continue
            pending.append((entry, pdf))

        for offset in range(0, len(pending), batch_size):
            raw_batch = pending[offset : offset + batch_size]
            prepared: list[tuple[EvidencePacket, list[Signal]]] = []
            entries_by_doi: dict[str, tuple[dict, Path]] = {}
            for entry, pdf in raw_batch:
                packet = extract_evidence(
                    pdf,
                    str(entry.get("doi", "")),
                    str(entry.get("title", "")),
                    str(entry.get("abstract", "")),
                    list(entry.get("keywords") or []),
                )
                prepared.append((packet, extract_signals(packet)))
                entries_by_doi[packet.doi] = (entry, pdf)

            decisions = batch_classifier(prepared)
            expected = {packet.doi for packet, _ in prepared}
            if set(decisions) != expected:
                raise RuntimeError(
                    f"batch result DOI mismatch: expected {sorted(expected)}, "
                    f"got {sorted(decisions)}"
                )
            for packet, _signals in prepared:
                entry, pdf = entries_by_doi[packet.doi]
                decision = decisions[packet.doi]
                payload["all"].append(
                    {
                        "doi": entry.get("doi"),
                        "title": entry.get("title"),
                        "abstract": entry.get("abstract"),
                        "keywords": list(entry.get("keywords") or []),
                        "pdf_path": str(pdf),
                        "label": decision.label.value,
                        "evidence": packet.to_dict(),
                        "decision": _jsonable(decision),
                    }
                )
            _refresh_counts(payload)
            _write_json_atomic(output, payload)
            write_status(
                project,
                {
                    "state": "classifying",
                    "year": source.year,
                    "month": source.month,
                    "completed_month": len(payload["all"]),
                    "total_month": len(source.entries),
                },
                lane="classification",
            )

        _refresh_counts(payload)
        _write_json_atomic(output, payload)

    outputs = [
        json.loads(result_path(project, source).read_text(encoding="utf-8"))
        for source in sources
        if result_path(project, source).is_file()
    ]
    classified = sum(len(output["all"]) for output in outputs)
    label_counts = Counter(
        record["label"] for output in outputs for record in output["all"]
    )
    return {
        "classified": classified,
        "skipped_missing_or_invalid_pdf": skipped_pdf,
        **{label.value: label_counts[label.value] for label in V2Label},
    }


def run_full_pipeline(
    start: date,
    end: date,
    root: str | Path = ".",
    *,
    sources: list[MonthSource] | None = None,
    metadata_loader: Callable[..., list[MonthSource]] = ensure_metadata,
    downloader_fn: Callable[..., DownloadSummary] = download_missing_pdfs,
    classifier_fn: Callable[..., dict] = classify_sources,
    download: bool = True,
    classify: bool = True,
    resume: bool = True,
    batch_size: int = 8,
    poll_seconds: int = 900,
) -> dict[str, Any]:
    project = Path(root)
    active_sources = sources or metadata_loader(start, end, project)
    result: dict[str, Any] = {"inventory_before": inventory_sources(active_sources, project)}

    if download:
        failure_path = (
            project / "status" / "ms_full_v2_download_failures.json"
        )
        result["download"] = downloader_fn(
            active_sources,
            project,
            status_callback=lambda event: write_status(
                project, event, lane="download"
            ),
            failure_checkpoint=failure_path,
        )
        _write_json_atomic(
            failure_path,
            {"failed": result["download"].failed},
        )
    if classify:
        supervisor = _build_claude_supervisor(
            project,
            poll_seconds=poll_seconds,
        )
        result["classification"] = classifier_fn(
            active_sources,
            project,
            batch_size=batch_size,
            resume=resume,
            supervisor=supervisor,
        )
    result["inventory_after"] = inventory_sources(active_sources, project)
    if download and not classify:
        unresolved_failures = [
            record
            for record in result["download"].failed
            if not (
                record.get("transient") is False
                and record.get("reason") in TERMINAL_FAILURE_REASONS
            )
        ]
        result["state"] = (
            "incomplete" if unresolved_failures else "completed"
        )
        result["exit_code"] = 2 if unresolved_failures else 0
    return result


def downloader_command(start: date, end: date, root: str | Path) -> list[str]:
    return [
        str(downloader_python()),
        "-m",
        "stylized_papers.classification.full_runner",
        "--start",
        start.isoformat(),
        "--end",
        end.isoformat(),
        "--root",
        str(Path(root).resolve()),
        "--download-only",
        "--resume",
    ]


def _download_done(path: Path) -> int:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return int(payload.get("done", 0))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return 0


def wait_for_download_progress(
    process,
    status_path: Path,
    previous_done: int,
    poll_seconds: float,
) -> None:
    delay = max(float(poll_seconds), 0.1)
    while process.poll() is None:
        if _download_done(status_path) > previous_done:
            return
        time.sleep(delay)


def corpus_coverage(
    sources: Iterable[MonthSource], root: str | Path
) -> dict[str, Any]:
    project = Path(root)
    materialized = list(sources)
    all_dois: set[str] = set()
    valid_pdf_dois: set[str] = set()
    for source in materialized:
        for entry in source.entries:
            doi = str(entry.get("doi", "")).strip().casefold()
            if not doi:
                continue
            all_dois.add(doi)
            if resolve_valid_pdf(
                entry, "ms", source.year, source.month, root=project
            ) is not None:
                valid_pdf_dois.add(doi)

    classified_dois: set[str] = set()
    for source in materialized:
        path = result_path(project, source)
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        classified_dois.update(
            str(record.get("doi", "")).strip().casefold()
            for record in payload.get("all", [])
            if str(record.get("doi", "")).strip()
        )
    classified_dois &= all_dois & valid_pdf_dois

    failure_path = project / "status" / "ms_full_v2_download_failures.json"
    failures: list[dict] = []
    if failure_path.is_file():
        failures = json.loads(failure_path.read_text(encoding="utf-8")).get(
            "failed", []
        )
    saved_terminal_dois = {
        str(record.get("doi", "")).strip().casefold()
        for record in failures
        if record.get("transient") is False
        and record.get("reason") in TERMINAL_FAILURE_REASONS
        and str(record.get("doi", "")).strip()
    }
    saved_transient_dois = {
        str(record.get("doi", "")).strip().casefold()
        for record in failures
        if record.get("transient") is True
        and str(record.get("doi", "")).strip()
    }
    failure_eligible_dois = all_dois - classified_dois - valid_pdf_dois
    terminal_dois = saved_terminal_dois & failure_eligible_dois
    transient_dois = (
        saved_transient_dois & failure_eligible_dois
    ) - terminal_dois
    uncovered = sorted(all_dois - classified_dois - terminal_dois)
    return {
        "total_dois": len(all_dois),
        "classified_dois": len(classified_dois),
        "terminal_download_failures": len(terminal_dois),
        "transient_failure_dois": sorted(transient_dois),
        "uncovered_dois": uncovered,
    }


def _terminate_owned_process(process) -> None:
    if process.poll() is not None:
        return
    pid = getattr(process, "pid", None)
    if pid is not None:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    elif hasattr(process, "terminate"):
        process.terminate()
    try:
        process.wait(timeout=10)
    except TypeError:
        process.wait()
    except subprocess.TimeoutExpired:
        if pid is not None:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif hasattr(process, "kill"):
            process.kill()
        process.wait()


@contextmanager
def _blocked_termination_signals_during_spawn():
    pthread_sigmask = getattr(signal, "pthread_sigmask", None)
    sig_block = getattr(signal, "SIG_BLOCK", None)
    sig_setmask = getattr(signal, "SIG_SETMASK", None)
    if (
        not callable(pthread_sigmask)
        or sig_block is None
        or sig_setmask is None
        or not _TERMINATION_SIGNALS
    ):
        yield None
        return

    previous_mask = pthread_sigmask(sig_block, _TERMINATION_SIGNALS)
    try:
        yield previous_mask
    finally:
        pthread_sigmask(sig_setmask, previous_mask)


@contextmanager
def _termination_signals_as_interrupts():
    previous = {}

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    for signum in _TERMINATION_SIGNALS:
        previous[signum] = signal.getsignal(signum)
        signal.signal(signum, interrupt)
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def run_integrated_pipeline(
    start: date,
    end: date,
    root: str | Path = ".",
    *,
    sources: list[MonthSource] | None = None,
    metadata_loader: Callable[..., list[MonthSource]] = ensure_metadata,
    classifier_fn: Callable[..., dict] = classify_sources,
    process_factory: Callable[[list[str]], Any] | None = None,
    progress_waiter: Callable[..., None] = wait_for_download_progress,
    batch_size: int = 8,
    poll_seconds: int = 900,
    progress_poll_seconds: float = 5.0,
) -> dict[str, Any]:
    """Run the EBSCO producer and resumable Claude consumer concurrently."""
    project = Path(root)
    run_id = uuid.uuid4().hex
    pipeline_pid = os.getpid()
    active_sources = sources or metadata_loader(start, end, project)
    write_status(
        project,
        {
            "state": "starting",
            "run_id": run_id,
            "pipeline_pid": pipeline_pid,
        },
        lane="orchestrator",
    )
    command = downloader_command(start, end, project)
    write_status(
        project, {"state": "starting", "done": 0}, lane="download"
    )
    status_path = project / "status" / "ms_full_v2_download.json"
    supervisor = _build_claude_supervisor(
        project,
        poll_seconds=poll_seconds,
    )
    result: dict[str, Any] = {
        "inventory_before": inventory_sources(active_sources, project),
        "download_command": command,
    }
    producer = None
    with _termination_signals_as_interrupts():
        try:
            with _blocked_termination_signals_during_spawn() as previous_mask:
                if process_factory is not None:
                    producer = process_factory(command)
                else:
                    popen_kwargs: dict[str, Any] = {
                        "cwd": project,
                        "start_new_session": True,
                    }
                    if previous_mask is not None:
                        popen_kwargs["preexec_fn"] = lambda: signal.pthread_sigmask(
                            signal.SIG_SETMASK, previous_mask
                        )
                    producer = subprocess.Popen(command, **popen_kwargs)
            write_status(
                project,
                {
                    "state": "running",
                    "run_id": run_id,
                    "pipeline_pid": pipeline_pid,
                    "download_pid": getattr(producer, "pid", None),
                },
                lane="orchestrator",
            )
            while True:
                result["classification"] = classifier_fn(
                    active_sources,
                    project,
                    batch_size=batch_size,
                    resume=True,
                    supervisor=supervisor,
                )
                returncode = producer.poll()
                if returncode is not None:
                    break
                previous_done = _download_done(status_path)
                progress_waiter(
                    producer,
                    status_path,
                    previous_done,
                    progress_poll_seconds,
                )

            returncode = producer.wait()
            result["classification"] = classifier_fn(
                active_sources,
                project,
                batch_size=batch_size,
                resume=True,
                supervisor=supervisor,
            )

            result["download_returncode"] = returncode
            result["inventory_after"] = inventory_sources(
                active_sources, project
            )
            result["coverage"] = corpus_coverage(active_sources, project)
            if returncode != 0:
                state = "download_failed"
                exit_code = int(returncode or 1)
            elif (
                result["coverage"]["uncovered_dois"]
                or result["coverage"]["transient_failure_dois"]
            ):
                state = "incomplete"
                exit_code = 2
            else:
                state = "completed"
                exit_code = 0
            result["state"] = state
            result["exit_code"] = exit_code
            write_status(
                project,
                {
                    "state": state,
                    "run_id": run_id,
                    "pipeline_pid": pipeline_pid,
                    "download_returncode": returncode,
                    "exit_code": exit_code,
                    "coverage": result["coverage"],
                },
                lane="orchestrator",
            )
            return result
        except KeyboardInterrupt:
            write_status(
                project,
                {
                    "state": "interrupted",
                    "run_id": run_id,
                    "pipeline_pid": pipeline_pid,
                },
                lane="orchestrator",
            )
            raise
        except Exception as error:
            write_status(
                project,
                {
                    "state": "classification_failed",
                    "run_id": run_id,
                    "pipeline_pid": pipeline_pid,
                    "error": str(error),
                },
                lane="orchestrator",
            )
            raise
        finally:
            if producer is not None:
                _terminate_owned_process(producer)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2015, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--poll-seconds", type=int, default=900)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download-only", action="store_true")
    mode.add_argument("--classify-only", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    sources = ensure_metadata(args.start, args.end, args.root)
    before = inventory_sources(sources, args.root)
    print(json.dumps({"date_range": [str(args.start), str(args.end)], **before}, indent=2))
    if args.dry_run:
        return 0
    lock_root = args.root / "status"
    if not args.download_only and not args.classify_only:
        with exclusive_lock(
            lock_root / "ms_full_v2_orchestrator.lock"
        ), exclusive_lock(lock_root / "ms_full_v2_classification.lock"):
            result = run_integrated_pipeline(
                args.start,
                args.end,
                args.root,
                sources=sources,
                batch_size=args.batch_size,
                poll_seconds=args.poll_seconds,
            )
    else:
        lane = "download" if args.download_only else "classification"
        with exclusive_lock(lock_root / f"ms_full_v2_{lane}.lock"):
            result = run_full_pipeline(
                args.start,
                args.end,
                args.root,
                sources=sources,
                download=args.download_only,
                classify=args.classify_only,
                resume=args.resume,
                batch_size=args.batch_size,
                poll_seconds=args.poll_seconds,
            )
    print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2))
    return int(result.get("exit_code", 0) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
