"""Read-only helpers for versioned v2 corpus classification."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from .models import (
    CLASSIFIER_VERSION,
    PARSER_VERSION,
    RUBRIC_VERSION,
    SCHEMA_VERSION,
    EvidencePacket,
    FinalDecision,
    V2Label,
)
from .evidence import extract_evidence
from .judge import claude_transport, judge_packet
from stylized_papers.download.pdf_locator import resolve_existing_pdf, resolve_valid_pdf
from .signals import Signal, extract_signals


DEFAULT_JUDGE_CONFIG = {"transport": "claude-cli", "mode": "dual-plus-adjudication"}
Classifier = Callable[[EvidencePacket, list[Signal]], FinalDecision]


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


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _keywords(entry: dict) -> list[str]:
    raw = entry.get("keywords") or []
    if isinstance(raw, str):
        return [part.strip() for part in raw.replace(";", ",").split(",") if part.strip()]
    return [str(value) for value in raw]


def _blank_result(legacy: dict, source: Path, judge_config: dict) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "classifier_version": CLASSIFIER_VERSION,
        "parser_version": PARSER_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "judge_config": judge_config,
        "legacy_source": str(source),
        "journal": legacy.get("journal"),
        "journal_abbr": legacy.get("journal_abbr"),
        "year": legacy.get("year"),
        "month": legacy.get("month"),
        "counts": {label.value: 0 for label in V2Label},
        "total_legacy": len(legacy.get("all", [])),
        "all": [],
    }


def _compatible_output(payload: dict, judge_config: dict) -> bool:
    expected = {
        "schema_version": SCHEMA_VERSION,
        "classifier_version": CLASSIFIER_VERSION,
        "parser_version": PARSER_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "judge_config": judge_config,
    }
    return all(payload.get(key) == value for key, value in expected.items())


def _refresh_counts(result: dict[str, Any]) -> None:
    counts = Counter(record.get("label", "uncertain") for record in result["all"])
    result["counts"] = {label.value: counts[label.value] for label in V2Label}


def inspect_month(
    legacy_path: str | Path,
    *,
    root: str | Path = ".",
    limit: int | None = None,
) -> dict[str, int]:
    """Resolve a month and estimate calls without extracting or writing files."""
    legacy = json.loads(Path(legacy_path).read_text(encoding="utf-8"))
    entries = list(legacy.get("all", []))
    selected = entries if limit is None else entries[: max(0, limit)]
    journal = str(legacy.get("journal_abbr") or "").lower()
    year = int(legacy["year"])
    month = int(legacy["month"])
    existing = sum(
        resolve_existing_pdf(entry, journal, year, month, root=root) is not None
        for entry in selected
    )
    return {
        "total": len(entries),
        "selected": len(selected),
        "existing_pdf": existing,
        "missing_pdf": len(selected) - existing,
        "estimated_judge_calls_min": 2 * len(selected),
        "estimated_judge_calls_max": 3 * len(selected),
    }


def reclassify_month(
    legacy_path: str | Path,
    output_path: str | Path,
    classifier: Classifier | None = None,
    *,
    root: str | Path = ".",
    limit: int | None = None,
    resume: bool = False,
    judge_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify legacy metadata into an isolated v2 file, checkpointing each row."""
    source = Path(legacy_path)
    destination = Path(output_path)
    config = judge_config or DEFAULT_JUDGE_CONFIG
    legacy = json.loads(source.read_text(encoding="utf-8"))

    if destination.exists():
        if not resume:
            raise FileExistsError(f"v2 output already exists: {destination}")
        result = json.loads(destination.read_text(encoding="utf-8"))
        if not _compatible_output(result, config):
            raise ValueError("existing v2 output is version-incompatible")
    else:
        result = _blank_result(legacy, source, config)

    if classifier is None:
        classifier = lambda packet, signals: judge_packet(
            packet,
            signals,
            claude_transport,
            config,
        )

    journal = str(legacy.get("journal_abbr") or "").lower()
    year = int(legacy["year"])
    month = int(legacy["month"])
    completed = {
        str(record.get("doi", "")).strip().lower() for record in result["all"]
    }
    remaining = [
        entry
        for entry in legacy.get("all", [])
        if str(entry.get("doi", "")).strip().lower() not in completed
    ]
    if limit is not None:
        remaining = remaining[: max(0, limit)]

    for entry in remaining:
        resolved = resolve_existing_pdf(entry, journal, year, month, root=root)
        missing_path = Path(root) / "__missing_pdf__" / f"{entry.get('doi', 'unknown')}.pdf"
        packet = extract_evidence(
            resolved or missing_path,
            str(entry.get("doi", "")),
            str(entry.get("title", "")),
            str(entry.get("abstract", "")),
            _keywords(entry),
        )
        error = None
        try:
            decision = classifier(packet, extract_signals(packet))
            label = decision.label.value
            serialized_decision = _jsonable(decision)
        except Exception as exc:  # failure is an abstention, never a semantic negative
            label = V2Label.UNCERTAIN.value
            error = str(exc)
            serialized_decision = _jsonable(
                FinalDecision(
                    label=V2Label.UNCERTAIN,
                    reason="Classification failed; evidence remains unclassified.",
                    judge_a=None,
                    judge_b=None,
                    adjudication=None,
                    evidence_valid=False,
                    abstained=True,
                )
            )
        result["all"].append(
            {
                "doi": entry.get("doi"),
                "title": entry.get("title"),
                "abstract": entry.get("abstract"),
                "keywords": _keywords(entry),
                "pdf_path": str(resolved) if resolved else None,
                "legacy_label": entry.get("label"),
                "legacy_rule": entry.get("rule"),
                "label": label,
                "error": error,
                "evidence": packet.to_dict(),
                "decision": serialized_decision,
            }
        )
        _refresh_counts(result)
        _write_json_atomic(destination, result)

    _refresh_counts(result)
    _write_json_atomic(destination, result)
    return result
