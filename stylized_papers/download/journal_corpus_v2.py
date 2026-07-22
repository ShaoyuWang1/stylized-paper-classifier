"""Journal-aware metadata, path, and PDF inventory helpers."""

from __future__ import annotations

import json
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Literal

from downloader.sources import sage

from .ms_corpus_v2 import (
    DownloadSummary,
    MonthSource,
    SessionFactory,
    StatusCallback,
    deduplicate_sources,
    iter_months,
)
from .ms_source_v2 import (
    BOUNDED_REPAIR_REJECTED_REASON,
    MSOM_IDENTITY,
    POMS_IDENTITY,
    DownloadOutcome,
    JournalIdentity,
    download_one,
    fetch_papers,
    login,
)
from .pdf_locator import (
    candidate_pdf_paths,
    canonical_pdf_path,
    stable_record_key,
)
from .pdf_validator import validate_pdf


Route = Literal["ebsco", "sage"]
Phase = Literal["primary", "ebsco-fallback"]


@dataclass(frozen=True)
class JournalConfig:
    key: str
    name: str
    abbr: str
    crossref_issn: str
    identity: JournalIdentity
    primary_route: Route
    fallback_route: Literal["ebsco"] | None = None


JOURNALS = {
    "msom": JournalConfig(
        "msom",
        "Manufacturing & Service Operations Management",
        "MSOM",
        "1523-4614",
        MSOM_IDENTITY,
        "ebsco",
    ),
    "poms": JournalConfig(
        "poms",
        "Production and Operations Management",
        "POMS",
        "1059-1478",
        POMS_IDENTITY,
        "sage",
        "ebsco",
    ),
}


def get_journal_config(key: str) -> JournalConfig:
    try:
        return JOURNALS[str(key).casefold()]
    except KeyError as error:
        raise ValueError(f"unsupported journal: {key}") from error


def route_for_phase(config: JournalConfig, phase: str) -> Route:
    if phase == "primary":
        return config.primary_route
    if phase == "ebsco-fallback" and config.fallback_route is not None:
        return config.fallback_route
    raise ValueError(f"unsupported phase {phase!r} for {config.key}")


class _EbscoSession(AbstractContextManager):
    _RELOGIN_REASONS = frozenset(
        {
            "session_expired",
            "search_unavailable",
            "search_navigation_error",
        }
    )

    def __init__(self, config: JournalConfig) -> None:
        self.config = config
        self._resources: ExitStack | None = None
        self._playwright = None
        self._browser = None
        self.page = None

    def __enter__(self) -> "_EbscoSession":
        from playwright.sync_api import sync_playwright

        resources = ExitStack()
        self._resources = resources
        try:
            self._playwright = sync_playwright().start()
            resources.callback(self._playwright.stop)
            self._browser = self._playwright.chromium.launch(headless=True)
            resources.callback(self._browser.close)
            self.page = self._browser.new_page()
            if not login(self.page):
                raise RuntimeError("EBSCO login failed")
            return self
        except BaseException:
            try:
                resources.close()
            except Exception:
                pass
            finally:
                self._clear_resources()
            raise

    def download(self, entry: dict, output_path: Path) -> DownloadOutcome:
        if self.page is None:
            raise RuntimeError("EBSCO session is not open")
        outcome = download_one(
            self.page,
            str(entry.get("doi", "")),
            str(entry.get("title", "")),
            output_path,
            identity=self.config.identity,
        )
        if outcome.success or not outcome.transient:
            return outcome
        if outcome.reason in self._RELOGIN_REASONS and not login(self.page):
            return DownloadOutcome(False, "ebsco_relogin_failed", True)
        return outcome

    def _clear_resources(self) -> None:
        self._resources = None
        self._browser = None
        self._playwright = None
        self.page = None

    def __exit__(self, exc_type, exc, traceback) -> bool:
        resources = self._resources
        try:
            if resources is not None:
                resources.__exit__(exc_type, exc, traceback)
        finally:
            self._clear_resources()
        return False


class _SageSession(AbstractContextManager):
    def __enter__(self) -> "_SageSession":
        return self

    def download(self, entry: dict, output_path: Path) -> DownloadOutcome:
        result = sage.download_with_result(
            str(entry.get("doi", "")), output_path
        )
        reason = result.reason_code or (
            "downloaded" if result.success else "sage_download_failed"
        )
        return DownloadOutcome(result.success, reason, result.transient)

    def __exit__(self, exc_type, exc, traceback) -> bool:
        return False


def session_factory_for(
    config: JournalConfig, phase: str
) -> SessionFactory:
    route = route_for_phase(config, phase)
    if config.key == "poms" and phase == "primary" and route == "sage":
        return _SageSession
    if route == "ebsco" and (config.key, phase) in {
        ("msom", "primary"),
        ("poms", "ebsco-fallback"),
    }:
        return lambda: _EbscoSession(config)
    raise ValueError(f"unsupported phase {phase!r} for {config.key}")


def _read_metadata(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("all"), list):
        return None
    return payload


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def ensure_journal_metadata(
    config: JournalConfig,
    start: date,
    end: date,
    root: str | Path = ".",
    *,
    fetcher: Callable[[int, int, str], list[dict]] = fetch_papers,
) -> list[MonthSource]:
    project = Path(root)
    sources: list[MonthSource] = []
    for year, month in iter_months(start, end):
        legacy = (
            project / "results" / config.key / f"{year:04d}-{month:02d}.json"
        )
        generated = (
            project
            / "metadata_v2"
            / config.key
            / f"{year:04d}-{month:02d}.json"
        )

        path: Path | None = None
        payload: dict | None = None
        if legacy.is_file():
            payload = _read_metadata(legacy)
            if payload is not None:
                path = legacy

        if path is None and generated.is_file():
            payload = _read_metadata(generated)
            if payload is None:
                raise ValueError(f"malformed generated metadata: {generated}")
            path = generated

        if path is None:
            entries = list(fetcher(year, month, config.crossref_issn))
            payload = {
                "schema_version": "metadata-v2.0.0",
                "journal": config.name,
                "journal_abbr": config.abbr,
                "issn": config.crossref_issn,
                "year": year,
                "month": month,
                "all": entries,
            }
            _write_json_atomic(generated, payload)
            path = generated

        sources.append(
            MonthSource(
                year=year,
                month=month,
                path=path,
                entries=list(payload["all"]),
            )
        )
    return deduplicate_sources(sources)


def journal_pdf_output_path(
    entry: dict,
    config: JournalConfig,
    year: int,
    month: int,
    root: str | Path = ".",
) -> Path:
    return canonical_pdf_path(
        entry,
        config.key,
        year,
        month,
        root,
        journal_name=config.name,
        journal_abbr=config.abbr,
    )


@dataclass(frozen=True)
class _CanonicalRecord:
    source: MonthSource
    entry: dict
    key: str
    output: Path
    candidates: tuple[Path, ...]


def _validate_period(year: object, month: object, context: str) -> None:
    if isinstance(year, bool) or not isinstance(year, int) or year < 1:
        raise ValueError(f"{context} has invalid year")
    if (
        isinstance(month, bool)
        or not isinstance(month, int)
        or not 1 <= month <= 12
    ):
        raise ValueError(f"{context} has invalid month")


def _canonical_stable_key(entry: dict, year: int, month: int) -> str:
    _validate_period(year, month, "canonical record identity")
    if not isinstance(entry, dict):
        raise ValueError("canonical record identity must be an object")
    if entry.get("doi") is not None and not isinstance(
        entry.get("doi"), str
    ):
        raise ValueError("canonical record identity DOI must be a string")
    if entry.get("title") is not None and not isinstance(
        entry.get("title"), str
    ):
        raise ValueError("canonical record identity title must be a string")
    try:
        return stable_record_key(entry, year, month)
    except ValueError as error:
        raise ValueError(
            "canonical record identity requires DOI or nonempty title"
        ) from error


def _path_token(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def _prepare_inventory(
    sources: Iterable[MonthSource],
    config: JournalConfig,
    root: str | Path,
) -> tuple[list[MonthSource], list[_CanonicalRecord], dict[Path, set[str]]]:
    project = Path(root)
    materialized = list(sources)
    for source in materialized:
        _validate_period(source.year, source.month, "canonical source")
        if not isinstance(source.entries, list):
            raise ValueError("canonical source entries must be a list")
        if not all(isinstance(entry, dict) for entry in source.entries):
            raise ValueError("canonical record identity must be an object")
        for entry in source.entries:
            _canonical_stable_key(entry, source.year, source.month)

    canonical_sources = deduplicate_sources(materialized)
    records: list[_CanonicalRecord] = []
    stable_keys: set[str] = set()
    output_claims: dict[Path, str] = {}
    candidate_claimants: dict[Path, set[str]] = {}
    for source in canonical_sources:
        for entry in source.entries:
            key = _canonical_stable_key(entry, source.year, source.month)
            if key in stable_keys:
                raise ValueError(f"duplicate canonical stable key: {key}")
            stable_keys.add(key)

            output = journal_pdf_output_path(
                entry, config, source.year, source.month, project
            )
            output_token = _path_token(output)
            prior_key = output_claims.get(output_token)
            if prior_key is not None and prior_key != key:
                raise ValueError(
                    f"output path collision: {output} claimed by "
                    f"{prior_key} and {key}"
                )
            output_claims[output_token] = key

            candidates: list[Path] = []
            seen_paths: set[Path] = set()
            for candidate in [
                output,
                *candidate_pdf_paths(
                    entry,
                    config.key,
                    source.year,
                    source.month,
                    root=project,
                ),
            ]:
                token = _path_token(candidate)
                if token in seen_paths:
                    continue
                seen_paths.add(token)
                candidates.append(candidate)
                candidate_claimants.setdefault(token, set()).add(key)
            records.append(
                _CanonicalRecord(
                    source,
                    entry,
                    key,
                    output,
                    tuple(candidates),
                )
            )
    return canonical_sources, records, candidate_claimants


def _resolve_record_pdf(
    record: _CanonicalRecord, candidate_claimants: dict[Path, set[str]]
) -> Path | None:
    for candidate in record.candidates:
        if candidate_claimants[_path_token(candidate)] != {record.key}:
            continue
        if candidate.is_file() and validate_pdf(candidate).valid:
            return candidate
    return None


def inventory_journal_sources(
    sources: Iterable[MonthSource],
    config: JournalConfig,
    root: str | Path = ".",
) -> dict[str, int]:
    canonical_sources, records, claimants = _prepare_inventory(
        sources, config, root
    )
    valid = sum(
        _resolve_record_pdf(record, claimants) is not None
        for record in records
    )
    return {
        "months": len(canonical_sources),
        "records": len(records),
        "unique_dois": sum(record.key.startswith("doi:") for record in records),
        "valid_pdfs": valid,
        "missing_or_invalid_pdfs": len(records) - valid,
    }


def _updated_at() -> str:
    return datetime.now(timezone.utc).isoformat()


_DOWNLOAD_SCHEMA_VERSION = "download-v2.0.0"
_FINAL_CLEANUP_ATTEMPTS = 3
_CURRENT_FAILURE_FIELDS = frozenset(
    {
        "doi",
        "title",
        "year",
        "month",
        "route",
        "phase",
        "reason",
        "transient",
        "attempts",
        "updated_at",
    }
)


def _malformed_checkpoint(path: Path, detail: str) -> ValueError:
    return ValueError(f"malformed download checkpoint {path}: {detail}")


def _validate_current_failure(
    row: dict, config: JournalConfig, checkpoint: Path
) -> str:
    missing = _CURRENT_FAILURE_FIELDS - row.keys()
    if missing:
        raise _malformed_checkpoint(
            checkpoint, f"current row missing {sorted(missing)}"
        )
    if row["doi"] is not None and not isinstance(row["doi"], str):
        raise _malformed_checkpoint(checkpoint, "current DOI must be a string")
    if row["title"] is not None and not isinstance(row["title"], str):
        raise _malformed_checkpoint(
            checkpoint, "current title must be a string"
        )
    try:
        _validate_period(row["year"], row["month"], "current row")
        key = stable_record_key(row, row["year"], row["month"])
    except ValueError as error:
        raise _malformed_checkpoint(
            checkpoint, f"invalid current identity: {error}"
        ) from error

    is_bounded_repair_tombstone = (
        row.get("reason") == BOUNDED_REPAIR_REJECTED_REASON
    )
    if is_bounded_repair_tombstone:
        if row["route"] != "paper-dl" or row["phase"] != "bounded-repair":
            raise _malformed_checkpoint(
                checkpoint, "bounded repair tombstone has invalid route/phase"
            )
    else:
        if row["route"] not in {"ebsco", "sage"}:
            raise _malformed_checkpoint(checkpoint, "invalid current route")
        if not isinstance(row["phase"], str):
            raise _malformed_checkpoint(checkpoint, "invalid current phase")
        try:
            expected_route = route_for_phase(config, row["phase"])
        except ValueError as error:
            raise _malformed_checkpoint(
                checkpoint, "invalid current phase"
            ) from error
        if row["route"] != expected_route:
            raise _malformed_checkpoint(
                checkpoint, "current route does not match phase"
            )
    if not isinstance(row["reason"], str) or not row["reason"].strip():
        raise _malformed_checkpoint(checkpoint, "invalid current reason")
    if not isinstance(row["transient"], bool):
        raise _malformed_checkpoint(
            checkpoint, "current transient must be boolean"
        )
    if is_bounded_repair_tombstone and row["transient"]:
        raise _malformed_checkpoint(
            checkpoint, "bounded repair tombstone must be terminal"
        )
    if (
        isinstance(row["attempts"], bool)
        or not isinstance(row["attempts"], int)
        or row["attempts"] < 1
    ):
        raise _malformed_checkpoint(checkpoint, "invalid current attempts")
    if not isinstance(row["updated_at"], str):
        raise _malformed_checkpoint(checkpoint, "invalid current updated_at")
    try:
        updated = datetime.fromisoformat(
            row["updated_at"].replace("Z", "+00:00")
        )
    except ValueError as error:
        raise _malformed_checkpoint(
            checkpoint, "invalid current updated_at"
        ) from error
    if updated.tzinfo is None:
        raise _malformed_checkpoint(
            checkpoint, "current updated_at must include timezone"
        )
    return key


def _exception_outcome(stage: str, error: Exception) -> DownloadOutcome:
    raw_message = "".join(
        character if character.isprintable() else " "
        for character in str(error)
    )
    message = " ".join(raw_message.split()) or "no message"
    message = message[:240]
    return DownloadOutcome(
        False,
        f"{stage}_exception:{type(error).__name__}:{message}",
        True,
    )


def _remove_temporary(
    path: Path, *, attempts: int = 1
) -> Exception | None:
    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            path.unlink(missing_ok=True)
        except Exception as error:
            last_error = error
            continue
        return None
    return last_error


def download_journal_pdfs(
    sources: Iterable[MonthSource],
    config: JournalConfig,
    phase: str,
    root: str | Path = ".",
    *,
    session_factory: SessionFactory | None = None,
    status_callback: StatusCallback | None = None,
    max_attempts: int = 3,
    failure_checkpoint: str | Path | None = None,
    resume: bool = False,
) -> DownloadSummary:
    route = route_for_phase(config, phase)
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")

    project = Path(root)
    emit = status_callback or (lambda event: None)
    _, records, candidate_claimants = _prepare_inventory(
        sources, config, project
    )
    checkpoint = Path(failure_checkpoint) if failure_checkpoint else None

    failed_by_key: dict[str, dict] = {}
    attempt_history: list[dict] = []
    if checkpoint is not None and checkpoint.is_file():
        try:
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise _malformed_checkpoint(
                checkpoint, f"unreadable JSON: {type(error).__name__}"
            ) from error
        if not isinstance(saved, dict):
            raise _malformed_checkpoint(checkpoint, "root must be an object")
        required_top_level = {
            "schema_version",
            "journal",
            "failed",
            "attempt_history",
        }
        missing_top_level = required_top_level - saved.keys()
        if missing_top_level:
            raise _malformed_checkpoint(
                checkpoint,
                f"missing top-level fields {sorted(missing_top_level)}",
            )
        if saved.get("schema_version") != _DOWNLOAD_SCHEMA_VERSION:
            raise _malformed_checkpoint(
                checkpoint, "unsupported schema_version"
            )
        if saved.get("journal") != config.key:
            raise _malformed_checkpoint(
                checkpoint, "journal does not match configuration"
            )
        saved_failed = saved.get("failed", [])
        saved_history = saved.get("attempt_history", [])
        if not isinstance(saved_failed, list) or not all(
            isinstance(row, dict) for row in saved_failed
        ):
            raise _malformed_checkpoint(
                checkpoint, "failed must be a list of objects"
            )
        if not isinstance(saved_history, list) or not all(
            isinstance(row, dict) for row in saved_history
        ):
            raise _malformed_checkpoint(
                checkpoint, "attempt_history must be a list of objects"
            )
        attempt_history = [dict(row) for row in saved_history]
        for row in saved_failed:
            key = _validate_current_failure(row, config, checkpoint)
            if key in failed_by_key:
                raise ValueError(f"duplicate current stable key: {key}")
            failed_by_key[key] = dict(row)

    canonical_keys = {record.key for record in records}
    for key in list(failed_by_key):
        if key in canonical_keys:
            continue
        archived = failed_by_key.pop(key)
        archived["history_reason"] = "inventory_superseded"
        archived["updated_at"] = _updated_at()
        attempt_history.append(archived)

    def persist_ledger() -> None:
        if checkpoint is None:
            return
        _write_json_atomic(
            checkpoint,
            {
                "schema_version": _DOWNLOAD_SCHEMA_VERSION,
                "journal": config.key,
                "failed": list(failed_by_key.values()),
                "attempt_history": attempt_history,
            },
        )

    valid_existing = 0
    pending: list[_CanonicalRecord] = []
    for record in records:
        if _resolve_record_pdf(record, candidate_claimants) is not None:
            valid_existing += 1
            recovered = failed_by_key.pop(record.key, None)
            if recovered is not None:
                attempt_history.append(recovered)
            continue

        previous = failed_by_key.get(record.key)
        closeout_tombstone = (
            previous is not None
            and previous.get("reason") == BOUNDED_REPAIR_REJECTED_REASON
            and previous.get("transient") is False
        )
        same_terminal_attempt = closeout_tombstone or (
            resume
            and previous is not None
            and previous.get("route") == route
            and previous.get("phase") == phase
            and previous.get("transient") is False
        )
        if same_terminal_attempt:
            continue
        pending.append(record)

    persist_ledger()
    if not pending:
        return DownloadSummary(
            len(records),
            valid_existing,
            0,
            list(failed_by_key.values()),
        )

    factory = session_factory or session_factory_for(config, phase)
    downloaded = 0
    with factory() as session:
        for index, record in enumerate(pending, start=1):
            temporary = record.output.with_suffix(
                record.output.suffix + ".download"
            )
            success = False
            attempts = 0
            outcome = DownloadOutcome(False, "not_attempted", False)
            try:
                for attempt in range(1, max_attempts + 1):
                    attempts = attempt
                    try:
                        record.output.parent.mkdir(
                            parents=True, exist_ok=True
                        )
                    except Exception as error:
                        outcome = _exception_outcome("prepare", error)
                        continue

                    cleanup_error = _remove_temporary(temporary)
                    if cleanup_error is not None:
                        outcome = _exception_outcome(
                            "cleanup", cleanup_error
                        )
                        continue
                    try:
                        outcome = session.download(record.entry, temporary)
                    except Exception as error:
                        outcome = _exception_outcome("download", error)
                        continue
                    if not outcome.success:
                        if not outcome.transient:
                            break
                        continue

                    try:
                        validation = validate_pdf(temporary)
                    except Exception as error:
                        outcome = _exception_outcome("validate", error)
                        continue
                    if not validation.valid:
                        outcome = DownloadOutcome(
                            False,
                            f"invalid_pdf:{validation.reason}",
                            False,
                        )
                        break
                    try:
                        temporary.replace(record.output)
                    except Exception as error:
                        outcome = _exception_outcome("install", error)
                        continue
                    success = True
                    break
            finally:
                cleanup_error = _remove_temporary(
                    temporary, attempts=_FINAL_CLEANUP_ATTEMPTS
                )
                if cleanup_error is not None:
                    cleanup_outcome = _exception_outcome(
                        "cleanup", cleanup_error
                    )
                    if outcome.reason != "not_attempted":
                        cleanup_outcome = DownloadOutcome(
                            False,
                            f"{cleanup_outcome.reason};"
                            f"original_reason={outcome.reason}",
                            True,
                        )
                    outcome = cleanup_outcome
                    success = False

            if success:
                downloaded += 1

            previous = failed_by_key.pop(record.key, None)
            if previous is not None:
                attempt_history.append(previous)
            updated_at = _updated_at()
            if not success:
                failed_by_key[record.key] = {
                    "doi": record.entry.get("doi"),
                    "title": record.entry.get("title"),
                    "year": record.source.year,
                    "month": record.source.month,
                    "route": route,
                    "phase": phase,
                    "reason": outcome.reason,
                    "transient": outcome.transient,
                    "attempts": attempts,
                    "updated_at": updated_at,
                }
            persist_ledger()
            emit(
                {
                    "state": "running",
                    "journal": config.key,
                    "stage": "download",
                    "done": index,
                    "total": len(pending),
                    "doi": record.entry.get("doi"),
                    "title": record.entry.get("title"),
                    "year": record.source.year,
                    "month": record.source.month,
                    "valid_existing": valid_existing,
                    "downloaded": downloaded,
                    "failed": len(failed_by_key),
                    "route": route,
                    "phase": phase,
                    "success": success,
                    "reason": outcome.reason,
                    "transient": outcome.transient,
                    "attempts": attempts,
                    "updated_at": updated_at,
                }
            )

    return DownloadSummary(
        len(records),
        valid_existing,
        downloaded,
        list(failed_by_key.values()),
    )
