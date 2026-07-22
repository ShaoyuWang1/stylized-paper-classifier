"""Management Science metadata inventory and all-PDF EBSCO download."""

from __future__ import annotations

import json
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Iterable, Iterator, Protocol

from .pdf_validator import validate_pdf
from .pdf_locator import canonical_pdf_path, resolve_valid_pdf
from .ms_source_v2 import (
    TERMINAL_FAILURE_REASONS,
    DownloadOutcome,
    download_one,
    fetch_papers,
    login,
)
from stylized_papers.classification.reference_set import is_research_record


MS_ISSN = "0025-1909"


@dataclass(frozen=True)
class MonthSource:
    year: int
    month: int
    path: Path
    entries: list[dict]


@dataclass(frozen=True)
class DownloadSummary:
    total: int
    valid_existing: int
    downloaded: int
    failed: list[dict]


class DownloadSession(Protocol):
    def download(self, entry: dict, output_path: Path) -> DownloadOutcome: ...


StatusCallback = Callable[[dict], None]
SessionFactory = Callable[[], AbstractContextManager[DownloadSession]]


def iter_months(start: date, end: date) -> Iterator[tuple[int, int]]:
    if end < start:
        raise ValueError("end date must not precede start date")
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield year, month
        if month == 12:
            year, month = year + 1, 1
        else:
            month += 1


def deduplicate_sources(sources: Iterable[MonthSource]) -> list[MonthSource]:
    """Keep the first chronological occurrence of each nonempty DOI."""
    seen: set[str] = set()
    deduplicated: list[MonthSource] = []
    for source in sources:
        entries: list[dict] = []
        for entry in source.entries:
            if not is_research_record(entry):
                continue
            doi = str(entry.get("doi", "")).strip().casefold()
            if doi and doi in seen:
                continue
            if doi:
                seen.add(doi)
            entries.append(entry)
        deduplicated.append(
            MonthSource(
                year=source.year,
                month=source.month,
                path=source.path,
                entries=entries,
            )
        )
    return deduplicated


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def ensure_metadata(
    start: date,
    end: date,
    root: str | Path = ".",
    *,
    fetcher: Callable[[int, int, str], list[dict]] = fetch_papers,
) -> list[MonthSource]:
    project = Path(root)
    sources: list[MonthSource] = []
    for year, month in iter_months(start, end):
        legacy = project / "results" / "ms" / f"{year:04d}-{month:02d}.json"
        generated = (
            project / "metadata_v2" / "ms" / f"{year:04d}-{month:02d}.json"
        )
        path = legacy if legacy.is_file() else generated
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
        else:
            entries = fetcher(year, month, MS_ISSN)
            payload = {
                "schema_version": "metadata-v2.0.0",
                "journal": "Management Science",
                "journal_abbr": "MS",
                "issn": MS_ISSN,
                "year": year,
                "month": month,
                "all": entries,
            }
            _write_json_atomic(path, payload)
        sources.append(
            MonthSource(
                year=year,
                month=month,
                path=path,
                entries=list(payload.get("all", [])),
            )
        )
    return deduplicate_sources(sources)


def pdf_output_path(
    entry: dict, year: int, month: int, root: str | Path = "."
) -> Path:
    return canonical_pdf_path(
        entry,
        "ms",
        year,
        month,
        root,
        journal_name="Management Science",
        journal_abbr="MS",
    )


class _EbscoSession(AbstractContextManager):
    def __init__(self) -> None:
        self._playwright = None
        self._browser = None
        self.page = None

    def __enter__(self) -> "_EbscoSession":
        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=True)
        self.page = self._browser.new_page()
        if not login(self.page):
            self.__exit__(None, None, None)
            raise RuntimeError("EBSCO login failed")
        return self

    def download(self, entry: dict, output_path: Path) -> DownloadOutcome:
        if self.page is None:
            raise RuntimeError("EBSCO session is not open")
        outcome = download_one(
            self.page,
            str(entry.get("doi", "")),
            str(entry.get("title", "")),
            output_path,
        )
        if outcome.success or not outcome.transient:
            return outcome
        if outcome.reason in {
            "session_expired",
            "search_unavailable",
            "search_navigation_error",
        } and not login(self.page):
            return DownloadOutcome(False, "ebsco_relogin_failed", True)
        return outcome

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._playwright is not None:
            self._playwright.stop()
            self._playwright = None
        self.page = None
        return False


def download_missing_pdfs(
    sources: Iterable[MonthSource],
    root: str | Path = ".",
    *,
    session_factory: SessionFactory = _EbscoSession,
    status_callback: StatusCallback | None = None,
    max_attempts: int = 3,
    failure_checkpoint: str | Path | None = None,
) -> DownloadSummary:
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    project = Path(root)
    emit = status_callback or (lambda event: None)
    materialized = list(sources)
    total = sum(len(source.entries) for source in materialized)
    valid_existing = 0
    pending: list[tuple[MonthSource, dict, Path, str]] = []
    checkpoint = Path(failure_checkpoint) if failure_checkpoint else None

    def failure_key(entry: dict, year: int, month: int) -> str:
        doi = str(entry.get("doi", "")).strip().casefold()
        return doi or f"{year:04d}-{month:02d}:{entry.get('title', '')}"

    failed_by_key: dict[str, dict] = {}
    if checkpoint is not None and checkpoint.is_file():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        for record in saved.get("failed", []):
            if (
                record.get("transient") is False
                and record.get("reason") in TERMINAL_FAILURE_REASONS
            ):
                key = failure_key(
                    record,
                    int(record.get("year", 0)),
                    int(record.get("month", 0)),
                )
                failed_by_key[key] = dict(record)

    def persist_failures() -> None:
        if checkpoint is not None:
            _write_json_atomic(
                checkpoint, {"failed": list(failed_by_key.values())}
            )

    for source in materialized:
        for entry in source.entries:
            key = failure_key(entry, source.year, source.month)
            if resolve_valid_pdf(
                entry, "ms", source.year, source.month, root=project
            ) is not None:
                valid_existing += 1
                failed_by_key.pop(key, None)
            elif key in failed_by_key:
                continue
            else:
                pending.append(
                    (
                        source,
                        entry,
                        pdf_output_path(entry, source.year, source.month, project),
                        key,
                    )
                )

    if not pending:
        persist_failures()
        return DownloadSummary(
            total, valid_existing, 0, list(failed_by_key.values())
        )

    downloaded = 0
    with session_factory() as session:
        for index, (source, entry, output, key) in enumerate(pending, start=1):
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(output.suffix + ".download")
            success = False
            attempts = 0
            outcome = DownloadOutcome(False, "not_attempted", False)
            for attempt in range(1, max_attempts + 1):
                attempts = attempt
                if temporary.exists():
                    temporary.unlink()
                outcome = session.download(entry, temporary)
                if outcome.success and validate_pdf(temporary).valid:
                    temporary.replace(output)
                    success = True
                    downloaded += 1
                    failed_by_key.pop(key, None)
                    break
                if outcome.success:
                    outcome = DownloadOutcome(False, "invalid_pdf", True)
                if not outcome.transient:
                    break
            if temporary.exists():
                temporary.unlink()
            if not success:
                failed_by_key[key] = {
                    "doi": entry.get("doi"),
                    "title": entry.get("title"),
                    "year": source.year,
                    "month": source.month,
                    "reason": outcome.reason,
                    "transient": outcome.transient,
                    "attempts": attempts,
                }
            persist_failures()
            emit(
                {
                    "stage": "download",
                    "done": index,
                    "total": len(pending),
                    "doi": entry.get("doi"),
                    "title": entry.get("title"),
                    "year": source.year,
                    "month": source.month,
                    "success": success,
                    "reason": outcome.reason,
                    "transient": outcome.transient,
                    "attempts": attempts,
                }
            )

    return DownloadSummary(
        total, valid_existing, downloaded, list(failed_by_key.values())
    )
