"""Canonical, read-only catalog projection for dashboard consumers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import threading
from collections import OrderedDict, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode

from stylized_papers.classification.models import CLASSIFIER_VERSION, SCHEMA_VERSION, V2Label
from stylized_papers.classification.reference_set import is_research_record
from stylized_papers.download.pdf_locator import candidate_pdf_paths
from stylized_papers.download.pdf_validator import validate_pdf


JOURNAL_KEY = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
MONTH_FILE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])\.json$")
FAILURE_LEDGER_FILE = re.compile(
    r"^[a-z0-9][a-z0-9_-]*_full_v2_download_failures\.json$"
)
V2_LABELS = {label.value for label in V2Label}
OVERVIEW_LABELS = (
    "stylized_core",
    "hybrid",
    "legacy_stylized",
    "not_stylized",
    "uncertain",
)
V2_MONTH_CACHE_LIMIT = 8
REASON_SENTENCE = re.compile(r"^.*?(?:[。！？]|[.!?](?=\s|$))")
DOWNLOAD_STATES = (
    "downloaded",
    "terminal_failure",
    "transient_failure",
    "pending",
    "recovered",
)
DOWNLOAD_FILTERS = {*DOWNLOAD_STATES, "unresolved"}
DOWNLOAD_REASON_LABELS = {
    "download_failed": "下载失败",
    "download_timeout": "下载超时",
    "ebsco_exact_not_found": "EBSCO 未找到精确 DOI 或标题匹配",
    "invalid_pdf": "下载结果不是有效 PDF",
    "legacy_ebsco_failed": "Legacy EBSCO 下载失败",
    "missing_download_button": "EBSCO 未提供下载入口",
    "session_expired": "EBSCO session 已过期",
}


class PdfValidationCache:
    """Cache strict PDF validity by resolved path and file signature."""

    def __init__(self):
        self._lock = threading.Lock()
        self._entries: dict[Path, tuple[int, int, int, int, bool]] = {}

    def valid(self, path: Path) -> bool:
        try:
            resolved = path.resolve(strict=True)
            before = resolved.stat()
        except (OSError, RuntimeError):
            return False
        signature = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        )

        with self._lock:
            cached = self._entries.get(resolved)
            if cached is not None and cached[:4] == signature:
                return cached[4]

        try:
            value = bool(validate_pdf(resolved).valid)
            after_resolved = resolved.resolve(strict=True)
            after = after_resolved.stat()
        except (OSError, RuntimeError):
            return False
        if after_resolved != resolved:
            return False
        if (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ) != signature:
            return False

        with self._lock:
            self._entries[resolved] = (*signature, value)
        return value

    def validated_signature(self, path: Path) -> tuple[int, int, int, int] | None:
        """Return the last strictly validated identity without following path again."""
        with self._lock:
            cached = self._entries.get(Path(path))
            if cached is None or cached[4] is not True:
                return None
            return cached[:4]


def _compatible_v2(payload: dict) -> bool:
    return (
        payload.get("classifier_version") == CLASSIFIER_VERSION
        and payload.get("schema_version") == SCHEMA_VERSION
        and isinstance(payload.get("all"), list)
    )


def _project_spans(value: object) -> list[dict]:
    if not isinstance(value, list):
        return []
    spans = []
    for span in value:
        if not isinstance(span, dict):
            continue
        spans.append(
            {
                "kind": span.get("kind"),
                "page": span.get("page"),
                "text": span.get("text"),
                "heading": span.get("heading"),
            }
        )
    return spans


def _project_string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def project_judge(value: object) -> dict | None:
    """Project a judge decision without exposing extracted-page corpora."""
    if not isinstance(value, dict):
        return None
    return {
        "label": value.get("label"),
        "rationale": value.get("rationale"),
        "primary_contribution": value.get("primary_contribution"),
        "actors": _project_string_list(value.get("actors")),
        "decisions": _project_string_list(value.get("decisions")),
        "analytical_tools": _project_string_list(value.get("analytical_tools")),
        "empirical_role": value.get("empirical_role"),
        "missing_evidence": _project_string_list(value.get("missing_evidence")),
        "supporting_evidence": _project_spans(value.get("supporting_evidence")),
        "opposing_evidence": _project_spans(value.get("opposing_evidence")),
    }


def normalize_doi(value: object) -> str:
    """Return the DOI identity used for cross-month deduplication."""
    return " ".join(str(value or "").split()).casefold()


def normalize_title(value: object) -> str:
    """Return a stable title identity while preserving meaningful punctuation."""
    return " ".join(str(value or "").split()).casefold()


def summarize_reason(value: object, limit: int = 180) -> str | None:
    """Return one normalized sentence capped at a stable word boundary."""
    text = " ".join(str(value or "").split())
    if not text:
        return None
    match = REASON_SENTENCE.match(text)
    sentence = match.group(0).strip() if match else text
    if len(sentence) <= limit:
        return sentence
    prefix = sentence[: limit + 1]
    shortened = prefix.rsplit(" ", 1)[0] if " " in prefix else prefix[:limit]
    return shortened.rstrip(".,;:!?。！？；： ") + "…"


def make_record_id(
    journal: str,
    year: int,
    month: int,
    doi: str,
    title: str,
    same_title_ordinal: int,
) -> str:
    """Build an opaque identifier without exposing paths to the browser."""
    identity = doi or f"{normalize_title(title)}\0{same_title_ordinal}"
    raw = f"{journal}\0{year:04d}-{month:02d}\0{identity}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


@dataclass(frozen=True)
class _MonthPayload:
    year: int
    month: int
    payload: dict


@dataclass(frozen=True)
class _CatalogSnapshot:
    journals: dict[str, dict]
    warnings: list[str]


@dataclass(frozen=True)
class _V2Context:
    enabled: bool
    selected_records: tuple[dict, ...]
    warnings: list[str]


@dataclass(frozen=True)
class _V2FileProjection:
    compatible: bool
    records: tuple[dict, ...]
    error: str | None = None


@dataclass(frozen=True)
class _V2Sentinel:
    path: Path
    signature: tuple[int, int]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class _V2NegativeSentinel:
    directory_signature: tuple[int, int]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class _FailureContext:
    records: tuple[dict, ...]
    available: bool
    warnings: tuple[str, ...]
    complete: bool = False


@dataclass(frozen=True)
class _ClassificationRecord:
    doi: str
    title: str
    record_id: str | None
    state: str
    label: str | None


@dataclass(frozen=True)
class _ClassificationProjection:
    available: bool
    classified: int | None
    pending: int | None
    labels: dict[str, int | None]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class _ClassificationFileSummary:
    compatible: bool
    records: tuple[_ClassificationRecord, ...]
    stable: bool
    error: str | None = None


class CatalogRepository:
    """Read existing result files and expose one canonical corpus projection."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self._lock = threading.RLock()
        self._v2_month_cache: OrderedDict[
            Path,
            tuple[tuple[int, int], _V2FileProjection],
        ] = OrderedDict()
        self._v2_sentinels: dict[str, _V2Sentinel] = {}
        self._v2_negative_sentinels: dict[str, _V2NegativeSentinel] = {}
        self._classification_summary_cache: dict[
            Path,
            tuple[tuple[int, int, int, int], _ClassificationFileSummary],
        ] = {}
        self._pdf_cache = PdfValidationCache()

    def catalog(self) -> dict:
        """Return journals and their readable year/month hierarchy."""
        with self._lock:
            snapshot = self._build_snapshot()

        journals = []
        for key in sorted(snapshot.journals):
            journal = snapshot.journals[key]
            years = []
            by_year: dict[int, list[tuple[int, list[dict]]]] = defaultdict(list)
            for (year, month), records in journal["months"].items():
                by_year[year].append((month, records))

            for year in sorted(by_year):
                month_entries = [
                    {
                        "month": month,
                        "period": f"{year:04d}-{month:02d}",
                        "canonical_papers": len(records),
                    }
                    for month, records in sorted(by_year[year])
                ]
                years.append(
                    {
                        "year": year,
                        "canonical_papers": sum(
                            item["canonical_papers"] for item in month_entries
                        ),
                        "months": month_entries,
                    }
                )

            canonical_papers = sum(year["canonical_papers"] for year in years)
            classified_papers, pending_papers = self._classification_counts(
                key,
                journal,
                canonical_papers,
            )
            journals.append(
                {
                    "key": key,
                    "name": journal["name"],
                    "canonical_papers": canonical_papers,
                    "classified_papers": classified_papers,
                    "pending_papers": pending_papers,
                    "local_files": self._physical_pdf_count(key),
                    "local_files_validated": False,
                    **self._failure_summary(key),
                    "years": years,
                }
            )

        return {
            "journals": journals,
            "data_warnings": list(snapshot.warnings),
        }

    def overview_projection(self, *, include_full_text: bool) -> dict:
        with self._lock:
            snapshot = self._build_snapshot()

        journals = []
        warnings = list(snapshot.warnings)
        for key in sorted(snapshot.journals):
            journal = snapshot.journals[key]
            records = [
                record
                for month_records in journal["months"].values()
                for record in month_records
            ]
            classification = self._classification_projection(
                key,
                journal,
                len(records),
            )
            warnings.extend(classification.warnings)
            full_text = None
            unresolved = None
            failure_context = self._read_download_failures(key)
            warnings.extend(failure_context.warnings)

            if include_full_text:
                roots_available, root_warnings = self._preflight_pdf_roots(key)
                warnings.extend(root_warnings)
                if roots_available:
                    ambiguous = self._ambiguous_candidate_paths(records)
                    failures = {
                        record["_identity"]: record
                        for record in failure_context.records
                    }
                    resolved_by_id = {
                        record["record_id"]: self._resolve_record_pdf(
                            record,
                            ambiguous,
                        )
                        for record in records
                    }
                    full_text = sum(
                        path is not None for path in resolved_by_id.values()
                    )
                    if failure_context.complete:
                        unresolved = sum(
                            resolved_by_id[record["record_id"]] is None
                            and self._download_identity(record) in failures
                            for record in records
                        )

            journals.append(
                {
                    "key": key,
                    "name": journal["name"],
                    "papers": len(records),
                    "full_text": full_text,
                    "classified": classification.classified,
                    "pending": classification.pending,
                    "labels": dict(classification.labels),
                    "download_unresolved": unresolved,
                }
            )

        return {
            "aggregate": self._aggregate_overview(journals),
            "journals": journals,
            "data_warnings": self._deduplicate_warnings(warnings),
        }

    @staticmethod
    def _aggregate_overview(journals: list[dict]) -> dict:
        def complete_sum(key: str) -> int | None:
            values = [journal.get(key) for journal in journals]
            if any(not isinstance(value, int) for value in values):
                return None
            return sum(values)

        labels: dict[str, int | None]
        if any(journal.get("classified") is None for journal in journals):
            labels = dict.fromkeys(OVERVIEW_LABELS)
        else:
            labels = {}
            for label in OVERVIEW_LABELS:
                values = [journal["labels"].get(label) for journal in journals]
                exact = [value for value in values if isinstance(value, int)]
                labels[label] = sum(exact) if exact else None
        return {
            "papers": sum(journal["papers"] for journal in journals),
            "full_text": complete_sum("full_text"),
            "classified": complete_sum("classified"),
            "pending": complete_sum("pending"),
            "labels": labels,
            "download_unresolved": complete_sum("download_unresolved"),
        }

    def overview_signature(self) -> str:
        digest = hashlib.sha256()
        sources = (
            (self.root / "results", {".json"}, None),
            (self.root / "metadata_v2", {".json"}, None),
            (
                self.root / "results_v2" / CLASSIFIER_VERSION,
                {".json"},
                None,
            ),
            (self.root / "status", set(), FAILURE_LEDGER_FILE),
            (self.root / "work", {".pdf"}, None),
            (self.root / "papers", {".pdf"}, None),
        )

        def fail(error: OSError) -> None:
            raise OSError("overview source cannot be enumerated") from error

        def source_metadata(base: Path):
            try:
                relative = base.relative_to(self.root)
            except ValueError:
                fail(OSError("source is outside project root"))
            current = self.root
            metadata = None
            for part in relative.parts:
                current = current / part
                try:
                    metadata = current.lstat()
                except FileNotFoundError:
                    return None
                except OSError as error:
                    fail(error)
                if stat.S_ISLNK(metadata.st_mode):
                    raise OSError("overview source is not a local directory")
                if current != base and not stat.S_ISDIR(metadata.st_mode):
                    raise OSError("overview source is not a local directory")
            return metadata

        def hash_identity(path: Path, metadata) -> None:
            relative = path.relative_to(self.root).as_posix()
            identity = (
                metadata.st_dev,
                metadata.st_ino,
                metadata.st_size,
                metadata.st_mtime_ns,
            )
            digest.update(relative.encode("utf-8", "surrogateescape"))
            digest.update(repr(identity).encode("ascii"))

        for base, suffixes, filename_pattern in sources:
            metadata = source_metadata(base)
            if metadata is None:
                continue
            if not stat.S_ISDIR(metadata.st_mode):
                raise OSError("overview source is not a local directory")

            def matches_file(path: Path) -> bool:
                if filename_pattern is not None:
                    return (
                        path.parent == base
                        and filename_pattern.fullmatch(path.name) is not None
                    )
                return path.suffix.casefold() in suffixes

            for directory, names, filenames in os.walk(
                base,
                topdown=True,
                onerror=fail,
                followlinks=False,
            ):
                current = Path(directory)
                local_names = []
                for name in sorted(names):
                    try:
                        child_metadata = (current / name).lstat()
                    except OSError as error:
                        fail(error)
                    if stat.S_ISLNK(child_metadata.st_mode):
                        if filename_pattern is None or matches_file(current / name):
                            hash_identity(current / name, child_metadata)
                        continue
                    local_names.append(name)
                names[:] = local_names
                for filename in sorted(filenames):
                    path = current / filename
                    try:
                        metadata = path.lstat()
                    except OSError as error:
                        fail(error)
                    if stat.S_ISLNK(metadata.st_mode):
                        if filename_pattern is None or matches_file(path):
                            hash_identity(path, metadata)
                        continue
                    if not matches_file(path):
                        continue
                    if not stat.S_ISREG(metadata.st_mode):
                        continue
                    hash_identity(path, metadata)
        return digest.hexdigest()

    def has_journal(self, journal: str) -> bool:
        """Check for one readable month without building corpus summaries."""
        if not isinstance(journal, str) or JOURNAL_KEY.fullmatch(journal) is None:
            return False
        with self._lock:
            for source_name in ("results", "metadata_v2"):
                directory = self._safe_journal_directory(source_name, journal)
                if directory is None:
                    continue
                try:
                    resolved_directory = directory.resolve()
                    paths = sorted(directory.iterdir())
                except OSError:
                    continue
                for path in paths:
                    if MONTH_FILE.fullmatch(path.name) is None:
                        continue
                    try:
                        metadata = path.lstat()
                    except OSError:
                        continue
                    if not stat.S_ISREG(metadata.st_mode):
                        continue
                    try:
                        resolved = path.resolve(strict=True)
                    except (OSError, RuntimeError):
                        continue
                    if (
                        resolved != path
                        or not resolved.is_relative_to(resolved_directory)
                    ):
                        continue
                    payload, error = self._load_month(resolved)
                    if error is None and payload is not None:
                        return True
        return False

    def _classification_counts(
        self,
        journal: str,
        journal_data: dict,
        canonical_papers: int,
    ) -> tuple[int, int]:
        projection = self._classification_projection(
            journal,
            journal_data,
            canonical_papers,
        )
        if not projection.available:
            return 0, canonical_papers
        return int(projection.classified or 0), int(projection.pending or 0)

    def _authoritative_v2_probe(
        self,
        journal: str,
    ) -> tuple[Path | None, str | None]:
        candidate = self.root / "results_v2" / CLASSIFIER_VERSION / journal
        current = self.root
        for part in candidate.relative_to(self.root).parts:
            current = current / part
            try:
                metadata = current.lstat()
            except FileNotFoundError:
                return None, None
            except OSError as error:
                return None, self._sanitize_warning_reason(
                    f"authoritative v2 source cannot be inspected: {error}"
                )
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
                return None, "authoritative v2 source is not a local directory"
        return candidate, None

    def _classification_projection(
        self,
        journal: str,
        journal_data: dict,
        canonical_papers: int,
    ) -> _ClassificationProjection:
        directory, source_error = self._authoritative_v2_probe(journal)
        if source_error is not None:
            return _ClassificationProjection(
                available=False,
                classified=None,
                pending=None,
                labels=dict.fromkeys(OVERVIEW_LABELS),
                warnings=(f"{journal}: {source_error}",),
            )
        summaries: list[tuple[Path, _ClassificationFileSummary]] = []
        path_warnings: list[str] = []
        if directory is not None:
            paths, path_warnings = self._v2_month_paths(directory)
            summaries = [
                (path, self._load_classification_summary(path))
                for path in paths
            ]
        summary_warnings = [
            self._warning(path, summary.error)
            for path, summary in summaries
            if summary.error is not None
        ]
        if path_warnings or any(
            not summary.stable or not summary.compatible
            for _path, summary in summaries
        ):
            warnings = self._deduplicate_warnings(
                [*path_warnings, *summary_warnings]
            )
            if not warnings:
                warnings = [f"{journal}: classification summary is unstable"]
            return _ClassificationProjection(
                available=False,
                classified=None,
                pending=None,
                labels=dict.fromkeys(OVERVIEW_LABELS),
                warnings=tuple(warnings),
            )

        compatible = [
            (path, summary)
            for path, summary in summaries
            if summary.compatible
        ]
        if compatible:
            classified_by_id: dict[str, str] = {}
            for path, summary in compatible:
                match = MONTH_FILE.fullmatch(path.name)
                if match is None:
                    continue
                period = int(match.group(1)), int(match.group(2))
                canonical_records = journal_data["months"].get(period, [])
                minimal_records = tuple(
                    {
                        "doi": record.doi,
                        "title": record.title,
                        "record_id": record.record_id,
                        "_classification": {
                            "state": record.state,
                            "label": record.label,
                        },
                    }
                    for record in summary.records
                )
                indexed = self._index_v2_records(
                    canonical_records,
                    minimal_records,
                )
                for record_id, record in indexed.items():
                    classification = record["_classification"]
                    label = classification.get("label")
                    if (
                        classification.get("state") == "classified"
                        and label in V2_LABELS
                    ):
                        classified_by_id.setdefault(record_id, label)
            labels = dict.fromkeys(OVERVIEW_LABELS, 0)
            for label in classified_by_id.values():
                labels[label] += 1
            classified = len(classified_by_id)
            return _ClassificationProjection(
                available=True,
                classified=classified,
                pending=max(0, canonical_papers - classified),
                labels=labels,
                warnings=(),
            )

        legacy_labels = [
            record["_baseline"].get("label")
            for records in journal_data["months"].values()
            for record in records
            if isinstance(record["_baseline"].get("label"), str)
            and record["_baseline"]["label"].strip()
        ]
        labels = dict.fromkeys(OVERVIEW_LABELS, 0)
        has_binary_positive = "stylized" in legacy_labels
        if has_binary_positive:
            labels["stylized_core"] = None
            labels["hybrid"] = None
        labels["legacy_stylized"] = legacy_labels.count("stylized")
        for label in ("stylized_core", "hybrid", "not_stylized", "uncertain"):
            if labels[label] is not None:
                labels[label] = legacy_labels.count(label)
        classified = len(legacy_labels)
        warning = (
            (f"{journal}: legacy stylized cannot distinguish core from hybrid",)
            if has_binary_positive
            else ()
        )
        return _ClassificationProjection(
            available=True,
            classified=classified,
            pending=max(0, canonical_papers - classified),
            labels=labels,
            warnings=warning,
        )

    def _load_classification_summary(
        self,
        path: Path,
    ) -> _ClassificationFileSummary:
        summary = _ClassificationFileSummary(
            False,
            (),
            False,
            "classification summary is unstable",
        )
        for _attempt in range(2):
            try:
                resolved = path.resolve(strict=True)
                authoritative = (
                    self.root / "results_v2" / CLASSIFIER_VERSION
                ).resolve(strict=True)
                if not resolved.is_relative_to(authoritative):
                    return summary
                signature = self._identity_signature(resolved)
            except (OSError, RuntimeError):
                return summary

            with self._lock:
                cached = self._classification_summary_cache.get(resolved)
                if cached is not None and cached[0] == signature:
                    return cached[1]

            payload, error = self._load_json_object(resolved)
            if error is not None:
                summary = _ClassificationFileSummary(False, (), True, error)
            elif not _compatible_v2(payload):
                summary = _ClassificationFileSummary(
                    False,
                    (),
                    True,
                    "incompatible v2 classification payload "
                    f"(classifier_version={self._safe_header_value(payload.get('classifier_version'))}, "
                    f"schema_version={self._safe_header_value(payload.get('schema_version'))})",
                )
            else:
                records = []
                for entry in payload["all"]:
                    if not isinstance(entry, dict) or not is_research_record(entry):
                        continue
                    classification = self._project_v2_classification(entry)
                    records.append(
                        _ClassificationRecord(
                            doi=normalize_doi(entry.get("doi")),
                            title=" ".join(str(entry.get("title") or "").split()),
                            record_id=(
                                entry["record_id"]
                                if isinstance(entry.get("record_id"), str)
                                else None
                            ),
                            state=classification["state"],
                            label=(
                                classification["label"]
                                if classification["label"] in V2_LABELS
                                else None
                            ),
                        )
                    )
                summary = _ClassificationFileSummary(True, tuple(records), True)

            try:
                after_signature = self._identity_signature(resolved)
            except OSError:
                continue
            if after_signature != signature:
                continue
            with self._lock:
                self._classification_summary_cache[resolved] = (
                    signature,
                    summary,
                )
            return summary
        return _ClassificationFileSummary(
            False,
            (),
            False,
            "classification summary is unstable",
        )

    def _physical_pdf_count(self, journal: str) -> int:
        count = 0
        for root in self._allowed_pdf_roots(journal):
            if not root.is_dir():
                continue
            try:
                paths = root.rglob("*.pdf")
                for path in paths:
                    metadata = path.lstat()
                    if not stat.S_ISREG(metadata.st_mode):
                        continue
                    resolved = path.resolve(strict=True)
                    if resolved == path and resolved.is_relative_to(root):
                        count += 1
            except (OSError, RuntimeError):
                continue
        return count

    def _preflight_pdf_roots(
        self,
        journal: str,
    ) -> tuple[bool, tuple[str, ...]]:
        def fail(error: OSError) -> None:
            raise error

        def unavailable(reason: str) -> tuple[bool, tuple[str, ...]]:
            warning = self._sanitize_warning_reason(reason)
            return False, (f"{journal}: {warning}",)

        for source_name in ("work", "papers"):
            top_level = self.root / source_name
            root = top_level / journal
            missing = False
            for component in (top_level, root):
                try:
                    metadata = component.lstat()
                except FileNotFoundError:
                    missing = True
                    break
                except OSError as error:
                    return unavailable(
                        f"PDF source cannot be enumerated: {error}"
                    )
                if not stat.S_ISDIR(metadata.st_mode):
                    return unavailable("PDF source is not a local directory")
            if missing:
                continue
            try:
                for directory, names, _filenames in os.walk(
                    root,
                    topdown=True,
                    onerror=fail,
                    followlinks=False,
                ):
                    current = Path(directory)
                    local_names = []
                    for name in sorted(names):
                        metadata = (current / name).lstat()
                        if not stat.S_ISLNK(metadata.st_mode):
                            local_names.append(name)
                    names[:] = local_names
            except OSError as error:
                return unavailable(
                    f"PDF source cannot be enumerated: {error}"
                )
        return True, ()

    def _failure_summary(self, journal: str) -> dict:
        payload = self.download_rows(journal, state="unresolved")
        available = payload["ledger_available"] is True
        return {
            "unresolved_failures": len(payload["rows"]) if available else None,
            "ledger_available": available,
        }

    def month_records(self, journal: str, year: int, month: int) -> list[dict]:
        """Return canonical research records for one journal-month."""
        self._validate_period(journal, year, month)
        with self._lock:
            snapshot = self._build_snapshot()
        journal_data = snapshot.journals.get(journal)
        if journal_data is None:
            return []
        return list(journal_data["months"].get((year, month), []))

    @staticmethod
    def _compact_classification(classification: dict) -> dict:
        return {
            "state": classification.get("state"),
            "label": classification.get("label"),
            "display_label": classification.get("display_label"),
        }

    def paper_rows(self, journal: str, year: int, month: int) -> dict:
        """Return compact classification rows for one canonical month."""
        projections, warnings = self._project_month(journal, year, month)
        failure_context = self._read_download_failures(journal)
        failures = {
            record["_identity"]: record for record in failure_context.records
        }
        canonical_records = [record for record, _, _ in projections]
        ambiguous_candidates = self._ambiguous_candidate_paths(canonical_records)
        rows = []
        for record, _, classification in projections:
            resolved = self._resolve_record_pdf(record, ambiguous_candidates)
            failure = failures.get(self._download_identity(record))
            rows.append(
                {
                    "record_id": record["record_id"],
                    "title": record["title"],
                    "classification": self._compact_classification(classification),
                    "download": self._paper_download_projection(
                        record,
                        failure,
                        resolved,
                    ),
                    "reason_summary": summarize_reason(classification.get("reason")),
                }
            )
        return {
            "journal": journal,
            "year": year,
            "month": month,
            "period": f"{year:04d}-{month:02d}",
            "rows": rows,
            "data_warnings": self._deduplicate_warnings(
                [*warnings, *failure_context.warnings]
            ),
        }

    def paper_detail(
        self,
        journal: str,
        year: int,
        month: int,
        record_id: str,
    ) -> dict | None:
        """Return one allowlisted decision projection by opaque record ID."""
        projections, _ = self._project_month(journal, year, month)
        if not isinstance(record_id, str):
            return None

        for record, v2_record, classification in projections:
            if record["record_id"] != record_id:
                continue
            projected_detail = (
                deepcopy(v2_record["_detail"])
                if isinstance(v2_record, dict)
                and isinstance(v2_record.get("_detail"), dict)
                else {
                    "judge_a": None,
                    "judge_b": None,
                    "adjudication": None,
                    "evidence_valid": None,
                    "abstained": None,
                    "attempt_errors": {},
                }
            )
            return {
                "record_id": record_id,
                "title": record["title"],
                "doi": record["doi"],
                "classification": classification,
                "final_reason": classification.get("reason"),
                **projected_detail,
            }
        return None

    def resolve_pdf(
        self,
        journal: str,
        year: int,
        month: int,
        record_id: str,
    ) -> Path | None:
        """Resolve one canonical record to a strictly valid allowlisted PDF."""
        self._validate_period(journal, year, month)
        if not isinstance(record_id, str):
            return None
        records = self.month_records(journal, year, month)
        ambiguous_candidates = self._ambiguous_candidate_paths(records)
        for record in records:
            if record["record_id"] == record_id:
                return self._resolve_record_pdf(record, ambiguous_candidates)
        return None

    def open_validated_pdf(self, journal: str, path: Path | None):
        """Open the already validated PDF without following a replacement link."""
        if (
            not isinstance(journal, str)
            or JOURNAL_KEY.fullmatch(journal) is None
            or not isinstance(path, Path)
        ):
            return None
        expected = self._pdf_cache.validated_signature(path)
        allowed_roots = self._allowed_pdf_roots(journal)
        if expected is None or not allowed_roots:
            return None
        if not path.is_absolute() or not path.is_relative_to(self.root):
            return None
        if not any(path.is_relative_to(root) for root in allowed_roots):
            return None

        descriptor = -1
        try:
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(path, flags)
            opened = os.fstat(descriptor)
            opened_signature = (
                opened.st_dev,
                opened.st_ino,
                opened.st_size,
                opened.st_mtime_ns,
            )
            if not stat.S_ISREG(opened.st_mode) or opened_signature != expected:
                return None

            current = os.stat(path, follow_symlinks=False)
            current_signature = (
                current.st_dev,
                current.st_ino,
                current.st_size,
                current.st_mtime_ns,
            )
            if not stat.S_ISREG(current.st_mode) or current_signature != expected:
                return None

            resolved = path.resolve(strict=True)
            if resolved != path or not resolved.is_relative_to(self.root):
                return None
            if not any(resolved.is_relative_to(root) for root in allowed_roots):
                return None
            if os.read(descriptor, 5) != b"%PDF-":
                return None
            os.lseek(descriptor, 0, os.SEEK_SET)
            handle = os.fdopen(descriptor, "rb")
            descriptor = -1
            return handle
        except (OSError, RuntimeError):
            return None
        finally:
            if descriptor >= 0:
                try:
                    os.close(descriptor)
                except OSError:
                    pass

    def download_rows(
        self,
        journal: str,
        year: int | None = None,
        month: int | None = None,
        state: str | None = None,
    ) -> dict:
        """Return ledger-backed or selected-month download state rows."""
        self._validate_download_scope(journal, year, month, state)
        selected_period = year is not None and month is not None
        failure_context = self._read_download_failures(journal)
        scoped_failures = [
            failure
            for failure in failure_context.records
            if not selected_period
            or (failure["year"], failure["month"]) == (year, month)
        ]
        failures_by_identity = {
            failure["_identity"]: failure for failure in scoped_failures
        }
        matched_failures: set[tuple] = set()
        row_specs: list[tuple[dict, dict | None, bool]] = []
        canonical_months: dict[tuple[int, int], list[dict]] = {}

        if selected_period:
            canonical_records = self.month_records(journal, year, month)
            canonical_months[(year, month)] = canonical_records
            for record in canonical_records:
                identity = self._download_identity(record)
                failure = failures_by_identity.get(identity)
                if failure is not None:
                    matched_failures.add(identity)
                row_specs.append((record, failure, True))
        elif scoped_failures:
            with self._lock:
                snapshot = self._build_snapshot()
            journal_data = snapshot.journals.get(journal)
            if journal_data is not None:
                canonical_months = journal_data["months"]

        orphan_title_ordinals: dict[str, int] = defaultdict(int)
        for failure in scoped_failures:
            if failure["_identity"] in matched_failures:
                continue
            period_records = canonical_months.get(
                (failure["year"], failure["month"]),
                [],
            )
            canonical_record = next(
                (
                    record
                    for record in period_records
                    if self._download_identity(record) == failure["_identity"]
                ),
                None,
            )
            if canonical_record is not None:
                row_specs.append((canonical_record, failure, True))
                continue
            title_key = normalize_title(failure["title"])
            ordinal = orphan_title_ordinals[title_key]
            orphan_title_ordinals[title_key] += 1
            record = {
                "record_id": make_record_id(
                    journal,
                    failure["year"],
                    failure["month"],
                    failure["doi"],
                    failure["title"],
                    ordinal,
                ),
                "journal": journal,
                "year": failure["year"],
                "month": failure["month"],
                "doi": failure["doi"],
                "title": failure["title"],
                "_baseline": dict(failure["_entry"]),
            }
            row_specs.append((record, failure, False))

        records_by_period: dict[tuple[int, int], dict[str, dict]] = defaultdict(
            dict
        )
        spec_periods = {
            (record["year"], record["month"])
            for record, _, _ in row_specs
        }
        for period in spec_periods:
            for record in canonical_months.get(period, []):
                records_by_period[period][record["record_id"]] = record
        for record, _, _ in row_specs:
            period = (record["year"], record["month"])
            records_by_period[period][record["record_id"]] = record
        ambiguous_by_period = {
            period: self._ambiguous_candidate_paths(list(records.values()))
            for period, records in records_by_period.items()
        }

        rows = [
            self._download_center_projection(
                record,
                failure,
                canonical=canonical,
                ambiguous_candidates=ambiguous_by_period.get(
                    (record["year"], record["month"]),
                    set(),
                ),
            )
            for record, failure, canonical in row_specs
        ]

        rows.sort(
            key=lambda row: (
                row["year"],
                row["month"],
                normalize_title(row["title"]),
                row["doi"],
            )
        )
        counts = {name: 0 for name in DOWNLOAD_STATES}
        for row in rows:
            counts[row["state"]] += 1

        pending_requires_period = state == "pending" and not selected_period
        if pending_requires_period:
            filtered_rows = []
        elif state == "unresolved":
            filtered_rows = [
                row
                for row in rows
                if row["state"] in {"terminal_failure", "transient_failure"}
            ]
        elif state is not None:
            filtered_rows = [row for row in rows if row["state"] == state]
        else:
            filtered_rows = rows

        return {
            "journal": journal,
            "year": year,
            "month": month,
            "period": (
                f"{year:04d}-{month:02d}" if selected_period else None
            ),
            "state": state,
            "ledger_available": failure_context.available,
            "pending_requires_period": pending_requires_period,
            "counts": counts,
            "rows": filtered_rows,
            "data_warnings": list(failure_context.warnings),
        }

    def _resolve_record_pdf(
        self,
        record: dict,
        ambiguous_candidates: set[Path] | None = None,
    ) -> Path | None:
        entry = self._pdf_entry(record)
        return self._resolve_pdf_entry(
            entry,
            record["journal"],
            record["year"],
            record["month"],
            ambiguous_candidates or set(),
        )

    def _resolve_pdf_entry(
        self,
        entry: dict,
        journal: str,
        year: int,
        month: int,
        ambiguous_candidates: set[Path],
    ) -> Path | None:
        allowed_roots = self._allowed_pdf_roots(journal)
        if not allowed_roots:
            return None
        try:
            candidates = candidate_pdf_paths(
                entry,
                journal,
                year,
                month,
                root=self.root,
            )
        except (OSError, TypeError, ValueError):
            return None

        for candidate in candidates:
            candidate = Path(os.path.abspath(candidate))
            if not candidate.is_relative_to(self.root):
                continue
            if candidate in ambiguous_candidates:
                continue
            if self._path_has_symlink_component(candidate):
                continue
            try:
                metadata = candidate.lstat()
                resolved = candidate.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if not stat.S_ISREG(metadata.st_mode) or resolved != candidate:
                continue
            if not resolved.is_relative_to(self.root):
                continue
            if not any(resolved.is_relative_to(root) for root in allowed_roots):
                continue
            if not resolved.is_file() or not self._pdf_cache.valid(resolved):
                continue
            try:
                final_resolved = candidate.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if final_resolved != resolved:
                continue
            if self._path_has_symlink_component(candidate):
                continue
            if not final_resolved.is_relative_to(self.root):
                continue
            if not any(
                final_resolved.is_relative_to(root) for root in allowed_roots
            ):
                continue
            return final_resolved
        return None

    def _path_has_symlink_component(self, path: Path) -> bool:
        try:
            relative = path.relative_to(self.root)
        except ValueError:
            return True
        current = self.root
        for part in relative.parts:
            current = current / part
            try:
                metadata = current.lstat()
            except FileNotFoundError:
                return False
            except OSError:
                return True
            if stat.S_ISLNK(metadata.st_mode):
                return True
        return False

    def _allowed_pdf_roots(self, journal: str) -> tuple[Path, ...]:
        roots: list[Path] = []
        for source_name in ("work", "papers"):
            top_level = self.root / source_name
            journal_root = top_level / journal
            rejected = False
            for component in (top_level, journal_root):
                try:
                    metadata = component.lstat()
                except FileNotFoundError:
                    break
                except OSError:
                    rejected = True
                    break
                if not stat.S_ISDIR(metadata.st_mode):
                    rejected = True
                    break
            if rejected:
                continue
            roots.append(journal_root)
        return tuple(roots)

    def _ambiguous_candidate_paths(self, records: list[dict]) -> set[Path]:
        owners: dict[Path, set[str]] = defaultdict(set)
        for record in records:
            entry = self._pdf_entry(record)
            try:
                candidates = candidate_pdf_paths(
                    entry,
                    record["journal"],
                    record["year"],
                    record["month"],
                    root=self.root,
                )
            except (OSError, TypeError, ValueError):
                continue
            for candidate in candidates:
                key = Path(os.path.abspath(candidate))
                if not key.is_relative_to(self.root):
                    continue
                owners[key].add(record["record_id"])
        return {path for path, record_ids in owners.items() if len(record_ids) > 1}

    @staticmethod
    def _pdf_entry(record: dict) -> dict:
        baseline = record.get("_baseline")
        entry = dict(baseline) if isinstance(baseline, dict) else {}
        entry["doi"] = record["doi"]
        entry["title"] = record["title"]
        return entry

    def _paper_download_projection(
        self,
        record: dict,
        failure: dict | None,
        resolved: Path | None,
    ) -> dict:
        if resolved is not None:
            return {
                "state": "downloaded",
                "reason_code": None,
                "attempts": 0,
                "transient": False,
                "pdf_url": self._pdf_url(record),
            }
        if failure is None:
            return {
                "state": "pending",
                "reason_code": None,
                "attempts": 0,
                "transient": False,
                "pdf_url": None,
            }
        transient = failure["transient"] is True
        return {
            "state": "transient_failure" if transient else "terminal_failure",
            "reason_code": failure["reason_code"],
            "attempts": failure["attempts"],
            "transient": transient,
            "pdf_url": None,
        }

    def _download_center_projection(
        self,
        record: dict,
        failure: dict | None,
        *,
        canonical: bool,
        ambiguous_candidates: set[Path],
    ) -> dict:
        resolved = self._resolve_record_pdf(record, ambiguous_candidates)
        if resolved is not None:
            download_state = "recovered" if failure is not None else "downloaded"
        elif failure is None:
            download_state = "pending"
        elif failure["transient"] is True:
            download_state = "transient_failure"
        else:
            download_state = "terminal_failure"

        reason_code = failure["reason_code"] if failure is not None else None
        transient = failure["transient"] is True if failure is not None else False
        return {
            "record_id": record["record_id"],
            "journal": record["journal"],
            "year": record["year"],
            "month": record["month"],
            "period": f"{record['year']:04d}-{record['month']:02d}",
            "doi": record["doi"],
            "title": record["title"],
            "state": download_state,
            "reason": self._download_reason(reason_code),
            "reason_code": reason_code,
            "attempts": failure["attempts"] if failure is not None else 0,
            "transient": transient,
            "terminal": download_state == "terminal_failure",
            "route": failure["route"] if failure is not None else None,
            "telemetry_available": (
                failure["telemetry_available"] if failure is not None else False
            ),
            "pdf_url": (
                self._pdf_url(record)
                if canonical and resolved is not None
                else None
            ),
        }

    @staticmethod
    def _pdf_url(record: dict) -> str:
        return "/pdf?" + urlencode(
            {
                "journal": record["journal"],
                "year": record["year"],
                "month": record["month"],
                "id": record["record_id"],
            }
        )

    @staticmethod
    def _download_reason(reason_code: str | None) -> str | None:
        if reason_code is None:
            return None
        return DOWNLOAD_REASON_LABELS.get(
            reason_code,
            reason_code.replace("_", " "),
        )

    @staticmethod
    def _download_identity(record: dict) -> tuple:
        return CatalogRepository._download_identity_values(
            record.get("doi"),
            record["year"],
            record["month"],
            record.get("title"),
        )

    @staticmethod
    def _download_identity_values(
        doi: object,
        year: int,
        month: int,
        title: object,
    ) -> tuple:
        normalized_doi = normalize_doi(doi)
        if normalized_doi:
            return ("doi", normalized_doi)
        return ("title", year, month, normalize_title(title))

    def _read_download_failures(self, journal: str) -> _FailureContext:
        legacy_records, legacy_available, legacy_warnings = (
            self._read_legacy_download_failures(journal)
        )
        v2_records, v2_available, v2_warnings = self._read_v2_download_failures(
            journal
        )
        merged: dict[tuple, dict] = {}
        for record in [*legacy_records, *v2_records]:
            merged[record["_identity"]] = record
        records = tuple(
            sorted(
                merged.values(),
                key=lambda record: (
                    record["year"],
                    record["month"],
                    normalize_title(record["title"]),
                    record["doi"],
                ),
            )
        )
        warnings = tuple(
            self._deduplicate_warnings([*legacy_warnings, *v2_warnings])
        )
        available = legacy_available or v2_available
        return _FailureContext(
            records=records,
            available=available,
            warnings=warnings,
            complete=available and not warnings,
        )

    def _read_v2_download_failures(
        self,
        journal: str,
    ) -> tuple[list[dict], bool, list[str]]:
        status_root = self._safe_source_directory("status")
        if status_root is None:
            return [], False, []
        path = status_root / f"{journal}_full_v2_download_failures.json"
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            return [], False, []
        except OSError as error:
            return [], False, [
                self._warning(path, f"cannot inspect ledger: {error}")
            ]
        if not stat.S_ISREG(metadata.st_mode):
            return [], False, [
                self._warning(path, "ignored non-regular failure ledger")
            ]
        try:
            resolved_status = status_root.resolve()
            resolved_path = path.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            return [], False, [self._warning(path, f"cannot resolve ledger: {error}")]
        if resolved_path != path or not resolved_path.is_relative_to(resolved_status):
            return [], False, [
                self._warning(path, "ignored ledger outside status root")
            ]

        payload, error = self._load_json_object(path)
        if error is not None:
            return [], True, [self._warning(path, error)]
        failures = payload.get("failed")
        if not isinstance(failures, list):
            return [], True, [self._warning(path, "ledger has no failure list")]

        records: list[dict] = []
        warnings: list[str] = []
        for index, value in enumerate(failures):
            if not isinstance(value, dict):
                warnings.append(
                    self._warning(path, f"ignored non-object failure row {index}")
                )
                continue
            record = self._normalize_failure_record(
                value,
                journal=journal,
                default_year=None,
                default_month=None,
                default_reason="download_failed",
                default_route=None,
                telemetry_available=True,
            )
            if record is None:
                warnings.append(
                    self._warning(path, f"ignored malformed failure row {index}")
                )
                continue
            records.append(record)
        return records, True, warnings

    def _read_legacy_download_failures(
        self,
        journal: str,
    ) -> tuple[list[dict], bool, list[str]]:
        directory = self._safe_journal_directory("results", journal)
        if directory is None:
            return [], False, []
        try:
            paths = sorted(directory.iterdir())
            resolved_directory = directory.resolve()
        except OSError as error:
            return [], False, [
                self._warning(directory, f"cannot list legacy failures: {error}")
            ]

        records: list[dict] = []
        warnings: list[str] = []
        available = False
        for path in paths:
            match = MONTH_FILE.fullmatch(path.name)
            if match is None:
                continue
            try:
                metadata = path.lstat()
            except OSError as error:
                warnings.append(
                    self._warning(path, f"cannot inspect legacy ledger: {error}")
                )
                continue
            if not stat.S_ISREG(metadata.st_mode):
                warnings.append(
                    self._warning(path, "ignored non-regular legacy ledger source")
                )
                continue
            try:
                resolved = path.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                warnings.append(
                    self._warning(path, f"cannot inspect legacy ledger: {error}")
                )
                continue
            if resolved != path or not resolved.is_relative_to(resolved_directory):
                warnings.append(
                    self._warning(path, "ignored non-regular legacy ledger source")
                )
                continue
            payload, error = self._load_json_object(path)
            if error is not None:
                warnings.append(self._warning(path, error))
                continue
            if "ebsco_failed" not in payload:
                continue
            available = True
            failed = payload.get("ebsco_failed")
            if not isinstance(failed, list):
                warnings.append(self._warning(path, "ebsco_failed is not a list"))
                continue

            year, month = int(match.group(1)), int(match.group(2))
            entries = payload.get("all")
            entries = entries if isinstance(entries, list) else []
            by_doi = {
                normalize_doi(entry.get("doi")): entry
                for entry in entries
                if isinstance(entry, dict) and normalize_doi(entry.get("doi"))
            }
            for index, value in enumerate(failed):
                if isinstance(value, dict):
                    raw = dict(value)
                    doi = normalize_doi(raw.get("doi"))
                else:
                    doi = normalize_doi(value)
                    raw = {"doi": value}
                baseline = by_doi.get(doi)
                if isinstance(baseline, dict):
                    inherited = {
                        key: baseline[key]
                        for key in ("doi", "title", "pdf_path")
                        if key in baseline
                    }
                    raw = {**inherited, **raw}
                record = self._normalize_failure_record(
                    raw,
                    journal=journal,
                    default_year=year,
                    default_month=month,
                    default_reason="legacy_ebsco_failed",
                    default_route="ebsco",
                    telemetry_available=False,
                )
                if record is None:
                    warnings.append(
                        self._warning(
                            path,
                            f"ignored malformed legacy failure row {index}",
                        )
                    )
                    continue
                records.append(record)
        return records, available, warnings

    def _normalize_failure_record(
        self,
        value: dict,
        *,
        journal: str,
        default_year: int | None,
        default_month: int | None,
        default_reason: str,
        default_route: str | None,
        telemetry_available: bool,
    ) -> dict | None:
        year = value.get("year", default_year)
        month = value.get("month", default_month)
        if (
            isinstance(year, bool)
            or not isinstance(year, int)
            or isinstance(month, bool)
            or not isinstance(month, int)
            or not 1 <= month <= 12
        ):
            return None
        doi = normalize_doi(value.get("doi"))
        title = " ".join(str(value.get("title") or "").split())
        reason = value.get("reason")
        reason_code = (
            reason.strip()
            if isinstance(reason, str) and reason.strip()
            else default_reason
        )
        attempts = value.get("attempts")
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
            attempts = 0
        route = value.get("route", default_route)
        if not isinstance(route, str) or not route.strip():
            route = default_route
        entry = {
            key: value[key]
            for key in ("doi", "title", "pdf_path")
            if key in value
        }
        entry["doi"] = doi
        entry["title"] = title
        identity = self._download_identity_values(doi, year, month, title)
        return {
            "_identity": identity,
            "_entry": entry,
            "journal": journal,
            "year": year,
            "month": month,
            "doi": doi,
            "title": title,
            "reason_code": reason_code,
            "attempts": attempts,
            "transient": value.get("transient") is True,
            "route": route,
            "telemetry_available": telemetry_available,
        }

    @classmethod
    def _validate_download_scope(
        cls,
        journal: str,
        year: int | None,
        month: int | None,
        state: str | None,
    ) -> None:
        if (year is None) != (month is None):
            raise ValueError("year and month must be supplied together")
        if year is None:
            if not isinstance(journal, str) or not JOURNAL_KEY.fullmatch(journal):
                raise ValueError("invalid journal key")
        else:
            cls._validate_period(journal, year, month)
        if state is not None and state not in DOWNLOAD_FILTERS:
            raise ValueError("unsupported download state")

    def _project_month(
        self,
        journal: str,
        year: int,
        month: int,
    ) -> tuple[list[tuple[dict, dict | None, dict]], list[str]]:
        self._validate_period(journal, year, month)
        with self._lock:
            snapshot = self._build_snapshot()
            v2_context = self._read_v2_context(journal, year, month)

        journal_data = snapshot.journals.get(journal)
        records = (
            list(journal_data["months"].get((year, month), []))
            if journal_data is not None
            else []
        )
        v2_by_record_id = self._index_v2_records(
            records,
            v2_context.selected_records,
        )

        projections = []
        for record in records:
            v2_record = v2_by_record_id.get(record["record_id"])
            if v2_context.enabled:
                classification = (
                    dict(v2_record["_classification"])
                    if v2_record is not None
                    else self._pending_v2_classification()
                )
            else:
                classification = self._project_legacy_classification(
                    record["_baseline"]
                )
            projections.append((record, v2_record, classification))

        return projections, [*snapshot.warnings, *v2_context.warnings]

    @staticmethod
    def _index_v2_records(
        canonical_records: list[dict],
        v2_records: tuple[dict, ...],
    ) -> dict[str, dict]:
        indexed: dict[str, dict] = {}
        canonical_by_doi = {
            record["doi"]: record
            for record in canonical_records
            if record["doi"]
        }
        canonical_doi_empty = {
            record["record_id"]: record
            for record in canonical_records
            if not record["doi"]
        }
        canonical_by_title: dict[str, list[dict]] = defaultdict(list)
        for record in canonical_doi_empty.values():
            canonical_by_title[normalize_title(record["title"])].append(record)

        implicit_by_title: dict[str, list[dict]] = defaultdict(list)
        claimed_ids: set[str] = set()
        for entry in v2_records:
            doi = entry["doi"]
            if doi:
                canonical = canonical_by_doi.get(doi)
                if canonical is not None:
                    indexed.setdefault(canonical["record_id"], entry)
                continue

            explicit_id = entry.get("record_id")
            if isinstance(explicit_id, str) and explicit_id:
                if (
                    explicit_id in canonical_doi_empty
                    and explicit_id not in claimed_ids
                ):
                    indexed[explicit_id] = entry
                    claimed_ids.add(explicit_id)
                continue
            implicit_by_title[normalize_title(entry["title"])].append(entry)

        for title_key, entries in implicit_by_title.items():
            candidates = [
                record
                for record in canonical_by_title.get(title_key, [])
                if record["record_id"] not in claimed_ids
            ]
            if not candidates or len(entries) != len(candidates):
                continue
            for canonical, entry in zip(candidates, entries, strict=True):
                indexed[canonical["record_id"]] = entry
                claimed_ids.add(canonical["record_id"])
        return indexed

    @classmethod
    def _project_v2_entry(cls, entry: dict) -> dict:
        decision = entry.get("decision")
        if not isinstance(decision, dict):
            decision = {}
        attempt_errors = decision.get("attempt_errors")
        projected_errors = (
            {
                key: value
                for key, value in attempt_errors.items()
                if isinstance(key, str) and isinstance(value, str)
            }
            if isinstance(attempt_errors, dict)
            else {}
        )
        explicit_record_id = entry.get("record_id")
        return {
            "doi": normalize_doi(entry.get("doi")),
            "title": " ".join(str(entry.get("title") or "").split()),
            "record_id": (
                explicit_record_id if isinstance(explicit_record_id, str) else None
            ),
            "_classification": cls._project_v2_classification(entry),
            "_detail": {
                "judge_a": project_judge(decision.get("judge_a")),
                "judge_b": project_judge(decision.get("judge_b")),
                "adjudication": project_judge(decision.get("adjudication")),
                "evidence_valid": decision.get("evidence_valid"),
                "abstained": decision.get("abstained"),
                "attempt_errors": projected_errors,
            },
        }

    @staticmethod
    def _pending_v2_classification() -> dict:
        return {
            "state": "pending",
            "label": None,
            "display_label": "待识别",
            "reason": None,
            "source": CLASSIFIER_VERSION,
        }

    @staticmethod
    def _project_v2_classification(record: dict | None) -> dict:
        if not isinstance(record, dict):
            return CatalogRepository._pending_v2_classification()
        decision = record.get("decision")
        if not isinstance(decision, dict):
            decision = {}
        label = decision.get("label")
        if label not in V2_LABELS:
            label = record.get("label")
        if label not in V2_LABELS:
            return CatalogRepository._pending_v2_classification()
        reason = decision.get("reason")
        if not isinstance(reason, str):
            reason = None
        return {
            "state": "classified",
            "label": label,
            "display_label": label,
            "reason": reason,
            "source": CLASSIFIER_VERSION,
        }

    @staticmethod
    def _project_legacy_classification(baseline: dict) -> dict:
        label = baseline.get("label")
        if not isinstance(label, str) or not label:
            return {
                "state": "pending",
                "label": None,
                "display_label": "待识别",
                "reason": None,
                "source": "legacy",
            }
        reason = baseline.get("reason")
        if not isinstance(reason, str):
            reason = None
        return {
            "state": "classified",
            "label": label,
            "display_label": "stylized (legacy)" if label == "stylized" else label,
            "reason": reason,
            "source": "legacy",
            "rule": baseline.get("rule"),
            "confidence": baseline.get("confidence"),
        }

    def _read_v2_context(
        self,
        journal: str,
        year: int,
        month: int,
    ) -> _V2Context:
        base = self._safe_source_directory("results_v2")
        if base is None:
            return _V2Context(enabled=False, selected_records=(), warnings=[])

        warnings = self._alternate_v2_warnings(base, journal)
        namespace = self._safe_child_directory(base, CLASSIFIER_VERSION)
        if namespace is None:
            return _V2Context(
                enabled=False,
                selected_records=(),
                warnings=warnings,
            )
        directory = self._safe_child_directory(namespace, journal)
        if directory is None:
            return _V2Context(
                enabled=False,
                selected_records=(),
                warnings=warnings,
            )

        paths, path_warnings = self._v2_month_paths(directory)
        warnings.extend(path_warnings)
        selected_name = f"{year:04d}-{month:02d}.json"
        selected_path = next(
            (path for path in paths if path.name == selected_name),
            None,
        )
        if selected_path is not None:
            selected = self._load_v2_file(selected_path)
            if selected.compatible:
                self._remember_v2_sentinel(journal, selected_path, ())
                return _V2Context(
                    enabled=True,
                    selected_records=selected.records,
                    warnings=self._deduplicate_warnings(warnings),
                )
            if selected.error:
                warnings.append(self._warning(selected_path, selected.error))

        enabled, sentinel_warnings = self._journal_v2_enabled(
            journal,
            directory,
            paths,
        )
        warnings.extend(sentinel_warnings)
        return _V2Context(
            enabled=enabled,
            selected_records=(),
            warnings=self._deduplicate_warnings(warnings),
        )

    def _v2_month_paths(self, directory: Path) -> tuple[list[Path], list[str]]:
        try:
            entries = sorted(directory.iterdir())
            resolved_directory = directory.resolve()
        except OSError as error:
            return [], [self._warning(directory, f"cannot list directory: {error}")]

        paths = []
        warnings = []
        for path in entries:
            if MONTH_FILE.fullmatch(path.name) is None:
                continue
            try:
                metadata = path.lstat()
            except OSError as error:
                warnings.append(self._warning(path, f"cannot resolve file: {error}"))
                continue
            if not stat.S_ISREG(metadata.st_mode):
                warnings.append(
                    self._warning(path, "ignored non-regular v2 month file")
                )
                continue
            try:
                resolved = path.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                warnings.append(self._warning(path, f"cannot resolve file: {error}"))
                continue
            if resolved != path:
                warnings.append(
                    self._warning(path, "ignored non-regular v2 month file")
                )
                continue
            if resolved.is_relative_to(resolved_directory):
                paths.append(path)
        return paths, warnings

    def _load_v2_file(self, path: Path) -> _V2FileProjection:
        try:
            resolved = path.resolve()
            authoritative = (
                self.root / "results_v2" / CLASSIFIER_VERSION
            ).resolve()
            if not resolved.is_relative_to(authoritative):
                return _V2FileProjection(
                    False,
                    (),
                    "ignored v2 file outside authoritative namespace",
                )
            signature = self._file_signature(resolved)
        except OSError as error:
            return _V2FileProjection(False, (), f"cannot stat file: {error}")

        cached = self._v2_month_cache.get(resolved)
        if cached is not None and cached[0] == signature:
            self._v2_month_cache.move_to_end(resolved)
            return cached[1]

        payload, error = self._load_json_object(path)
        if error is not None:
            projection = _V2FileProjection(False, (), error)
        elif not _compatible_v2(payload):
            projection = _V2FileProjection(
                False,
                (),
                "ignored incompatible v2 payload "
                f"(classifier_version={self._safe_header_value(payload.get('classifier_version'))}, "
                f"schema_version={self._safe_header_value(payload.get('schema_version'))})",
            )
        else:
            records = tuple(
                self._project_v2_entry(entry)
                for entry in payload["all"]
                if isinstance(entry, dict) and is_research_record(entry)
            )
            projection = _V2FileProjection(True, records)

        self._v2_month_cache[resolved] = (signature, projection)
        self._v2_month_cache.move_to_end(resolved)
        while len(self._v2_month_cache) > V2_MONTH_CACHE_LIMIT:
            self._v2_month_cache.popitem(last=False)
        return projection

    def _journal_v2_enabled(
        self,
        journal: str,
        directory: Path,
        paths: list[Path],
    ) -> tuple[bool, list[str]]:
        sentinel = self._v2_sentinels.get(journal)
        if sentinel is not None:
            try:
                current_path = sentinel.path.resolve()
                if (
                    current_path.is_relative_to(directory.resolve())
                    and self._file_signature(current_path) == sentinel.signature
                ):
                    return True, list(sentinel.warnings)
            except OSError:
                pass
            self._v2_sentinels.pop(journal, None)

        directory_signature = self._directory_signature(directory, paths)
        negative = self._v2_negative_sentinels.get(journal)
        if negative is not None and negative.directory_signature == directory_signature:
            return False, list(negative.warnings)

        warnings = []
        for path in paths:
            projection = self._load_v2_file(path)
            if projection.compatible:
                self._remember_v2_sentinel(journal, path, tuple(warnings))
                return True, warnings
            if projection.error:
                warnings.append(self._warning(path, projection.error))

        self._v2_negative_sentinels[journal] = _V2NegativeSentinel(
            directory_signature=directory_signature,
            warnings=tuple(warnings),
        )
        return False, warnings

    def _remember_v2_sentinel(
        self,
        journal: str,
        path: Path,
        warnings: tuple[str, ...],
    ) -> None:
        try:
            resolved = path.resolve()
            signature = self._file_signature(resolved)
        except OSError:
            return
        self._v2_sentinels[journal] = _V2Sentinel(
            path=resolved,
            signature=signature,
            warnings=warnings,
        )
        self._v2_negative_sentinels.pop(journal, None)

    @staticmethod
    def _file_signature(path: Path) -> tuple[int, int]:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size

    @staticmethod
    def _identity_signature(path: Path) -> tuple[int, int, int, int]:
        stat_result = path.stat()
        return (
            stat_result.st_dev,
            stat_result.st_ino,
            stat_result.st_mtime_ns,
            stat_result.st_size,
        )

    @staticmethod
    def _directory_signature(directory: Path, paths: list[Path]) -> tuple[int, int]:
        try:
            return directory.stat().st_mtime_ns, len(paths)
        except OSError:
            return 0, len(paths)

    @staticmethod
    def _safe_header_value(value: object) -> str:
        if value is None or isinstance(value, (str, int, float, bool)):
            return repr(value)[:160]
        return f"<{type(value).__name__}>"

    @staticmethod
    def _deduplicate_warnings(warnings: list[str]) -> list[str]:
        return list(dict.fromkeys(warnings))

    def _alternate_v2_warnings(self, base: Path, journal: str) -> list[str]:
        warnings: list[str] = []
        try:
            namespaces = sorted(base.iterdir())
        except OSError as error:
            return [self._warning(base, f"cannot list directory: {error}")]

        resolved_base = base.resolve()
        for namespace in namespaces:
            if namespace.name == CLASSIFIER_VERSION:
                continue
            try:
                metadata = namespace.lstat()
            except OSError:
                continue
            if not stat.S_ISDIR(metadata.st_mode):
                continue
            try:
                resolved_namespace = namespace.resolve(strict=True)
            except OSError:
                continue
            if resolved_namespace != namespace or not resolved_namespace.is_relative_to(
                resolved_base
            ):
                continue
            directory = self._safe_child_directory(namespace, journal)
            if directory is None or not self._contains_month_file(directory):
                continue
            warnings.append(
                self._warning(
                    directory,
                    f"ignored classifier namespace {namespace.name!r}; "
                    f"authoritative namespace is {CLASSIFIER_VERSION!r}",
                )
            )
        return warnings

    @staticmethod
    def _contains_month_file(directory: Path) -> bool:
        try:
            resolved_directory = directory.resolve()
            entries = directory.iterdir()
            for path in entries:
                if MONTH_FILE.fullmatch(path.name) is None:
                    continue
                try:
                    metadata = path.lstat()
                except OSError:
                    continue
                if not stat.S_ISREG(metadata.st_mode):
                    continue
                try:
                    resolved = path.resolve(strict=True)
                except OSError:
                    continue
                if resolved == path and resolved.is_relative_to(resolved_directory):
                    return True
        except OSError:
            return False
        return False

    @staticmethod
    def _safe_child_directory(parent: Path, child: str) -> Path | None:
        candidate = parent / child
        try:
            metadata = candidate.lstat()
        except OSError:
            return None
        if not stat.S_ISDIR(metadata.st_mode):
            return None
        try:
            resolved_parent = parent.resolve()
            resolved_candidate = candidate.resolve(strict=True)
        except OSError:
            return None
        if resolved_candidate != candidate or not resolved_candidate.is_relative_to(
            resolved_parent
        ):
            return None
        return candidate

    def _build_snapshot(self) -> _CatalogSnapshot:
        warnings: list[str] = []
        journal_keys = self._discover_journal_keys()
        journals: dict[str, dict] = {}

        for journal in sorted(journal_keys):
            readable, journal_warnings = self._read_journal_months(journal)
            warnings.extend(journal_warnings)
            if not readable:
                continue

            canonical = self._canonicalize_journal(journal, readable)
            journals[journal] = {
                "name": self._display_name(journal, readable),
                "months": canonical,
            }

        return _CatalogSnapshot(journals=journals, warnings=warnings)

    def _discover_journal_keys(self) -> set[str]:
        keys: set[str] = set()
        for source_name in ("results", "metadata_v2"):
            base = self._safe_source_directory(source_name)
            if base is None:
                continue
            resolved_base = base.resolve()
            try:
                entries = list(base.iterdir())
            except OSError:
                continue
            for entry in entries:
                if not JOURNAL_KEY.fullmatch(entry.name):
                    continue
                try:
                    metadata = entry.lstat()
                except OSError:
                    continue
                if not stat.S_ISDIR(metadata.st_mode):
                    continue
                try:
                    resolved = entry.resolve(strict=True)
                except OSError:
                    continue
                if resolved != entry or not resolved.is_relative_to(resolved_base):
                    continue
                keys.add(entry.name)
        return keys

    def _read_journal_months(
        self, journal: str
    ) -> tuple[list[_MonthPayload], list[str]]:
        candidates: dict[tuple[int, int], dict[str, Path]] = defaultdict(dict)
        warnings: list[str] = []

        for source_name in ("results", "metadata_v2"):
            directory = self._safe_journal_directory(source_name, journal)
            if directory is None:
                continue
            try:
                entries = list(directory.iterdir())
            except OSError as error:
                warnings.append(
                    self._warning(directory, f"cannot list directory: {error}")
                )
                continue
            for path in entries:
                match = MONTH_FILE.fullmatch(path.name)
                if match is None:
                    continue
                try:
                    metadata = path.lstat()
                except OSError as error:
                    warnings.append(self._warning(path, f"cannot resolve file: {error}"))
                    continue
                if not stat.S_ISREG(metadata.st_mode):
                    warnings.append(
                        self._warning(path, "ignored non-regular month file")
                    )
                    continue
                try:
                    resolved = path.resolve(strict=True)
                except (OSError, RuntimeError) as error:
                    warnings.append(self._warning(path, f"cannot resolve file: {error}"))
                    continue
                if resolved != path or not resolved.is_relative_to(directory.resolve()):
                    warnings.append(
                        self._warning(path, "ignored non-regular month file")
                    )
                    continue
                period = (int(match.group(1)), int(match.group(2)))
                candidates[period][source_name] = path

        readable: list[_MonthPayload] = []
        for (year, month), sources in sorted(candidates.items()):
            payload = None
            for source_name in ("results", "metadata_v2"):
                path = sources.get(source_name)
                if path is None:
                    continue
                payload, error = self._load_month(path)
                if error is not None:
                    warnings.append(self._warning(path, error))
                    continue
                break
            if payload is not None:
                readable.append(_MonthPayload(year, month, payload))

        return readable, warnings

    def _safe_journal_directory(self, source_name: str, journal: str) -> Path | None:
        base = self._safe_source_directory(source_name)
        if base is None:
            return None
        candidate = base / journal
        try:
            metadata = candidate.lstat()
        except OSError:
            return None
        if not stat.S_ISDIR(metadata.st_mode):
            return None
        try:
            resolved_base = base.resolve()
            resolved_candidate = candidate.resolve(strict=True)
        except OSError:
            return None
        if resolved_candidate != candidate or not resolved_candidate.is_relative_to(
            resolved_base
        ):
            return None
        return candidate

    def _safe_source_directory(self, source_name: str) -> Path | None:
        base = self.root / source_name
        try:
            metadata = base.lstat()
        except OSError:
            return None
        if not stat.S_ISDIR(metadata.st_mode):
            return None
        try:
            resolved_base = base.resolve(strict=True)
        except OSError:
            return None
        if resolved_base != base or not resolved_base.is_relative_to(self.root):
            return None
        return base

    @staticmethod
    def _load_month(path: Path) -> tuple[dict | None, str | None]:
        payload, error = CatalogRepository._load_json_object(path)
        if error is not None:
            return None, error
        if not isinstance(payload.get("all"), list):
            return None, "month payload has no record list"
        return payload, None

    @staticmethod
    def _load_json_object(path: Path) -> tuple[dict | None, str | None]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            return None, f"cannot read JSON: {error}"
        if not isinstance(payload, dict):
            return None, "month payload is not an object"
        return payload, None

    @staticmethod
    def _display_name(journal: str, months: list[_MonthPayload]) -> str:
        for month in months:
            value = month.payload.get("journal")
            if isinstance(value, str):
                normalized = " ".join(value.split())
                if normalized:
                    return normalized
        return journal.upper()

    @staticmethod
    def _canonicalize_journal(
        journal: str, months: list[_MonthPayload]
    ) -> dict[tuple[int, int], list[dict]]:
        seen_dois: set[str] = set()
        canonical: dict[tuple[int, int], list[dict]] = {}

        for month_payload in months:
            period = (month_payload.year, month_payload.month)
            records: list[dict] = []
            title_ordinals: dict[str, int] = defaultdict(int)
            for entry in month_payload.payload["all"]:
                if not isinstance(entry, dict) or not is_research_record(entry):
                    continue
                doi = normalize_doi(entry.get("doi"))
                if doi:
                    if doi in seen_dois:
                        continue
                    seen_dois.add(doi)

                title = " ".join(str(entry.get("title") or "").split())
                title_key = normalize_title(title)
                ordinal = 0
                if not doi:
                    ordinal = title_ordinals[title_key]
                    title_ordinals[title_key] += 1
                records.append(
                    {
                        "record_id": make_record_id(
                            journal,
                            month_payload.year,
                            month_payload.month,
                            doi,
                            title,
                            ordinal,
                        ),
                        "journal": journal,
                        "year": month_payload.year,
                        "month": month_payload.month,
                        "doi": doi,
                        "title": title,
                        "_baseline": dict(entry),
                        "_classification": None,
                    }
                )
            canonical[period] = records

        return canonical

    def _warning(self, path: Path, reason: str) -> str:
        try:
            display_path = path.resolve().relative_to(self.root).as_posix()
        except (OSError, ValueError):
            display_path = path.name
        return f"{display_path}: {self._sanitize_warning_reason(reason)}"

    def _sanitize_warning_reason(self, reason: str) -> str:
        sanitized = str(reason)
        project_roots = {str(self.root)}
        try:
            project_roots.add(str(self.root.resolve()))
        except OSError:
            pass
        for root in sorted(project_roots, key=len, reverse=True):
            if root:
                sanitized = sanitized.replace(root, "<project>")
        sanitized = re.sub(
            r"(?P<quote>['\"])/[^'\"]*(?P=quote)",
            r"\g<quote><absolute-path>\g<quote>",
            sanitized,
        )
        return re.sub(
            r"(?<![:/\w])/(?:[^\s,;)\]}]+)",
            "<absolute-path>",
            sanitized,
        )

    @staticmethod
    def _validate_period(journal: str, year: int, month: int) -> None:
        if not isinstance(journal, str) or not JOURNAL_KEY.fullmatch(journal):
            raise ValueError("invalid journal key")
        if (
            isinstance(year, bool)
            or not isinstance(year, int)
            or isinstance(month, bool)
            or not isinstance(month, int)
        ):
            raise ValueError("year and month must be integers")
        if not 1 <= month <= 12:
            raise ValueError("month must be between 1 and 12")
