"""Build and checkpoint the independently audited v2 reference sample."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

from stylized_papers.classification.models import (
    CLASSIFIER_VERSION,
    PARSER_VERSION,
    RUBRIC_VERSION,
    SCHEMA_VERSION,
)
from stylized_papers.classification.evidence import extract_evidence
from stylized_papers.classification.judge import claude_transport, judge_packet
from stylized_papers.classification.pipeline import resolve_existing_pdf
from stylized_papers.classification.reference_set import (
    ANCHOR_DOIS,
    audit_record_is_complete,
    load_jsonl,
    load_legacy_records,
    sample_reference_records,
    write_jsonl_atomic,
)
from stylized_papers.classification.signals import extract_signals


REFERENCE_VERSION = "reference-v1"
DEFAULT_OUTPUT = Path("audit/reference_set_v1.jsonl")
DEFAULT_CHECKPOINT = Path("audit/reference_set_v1_checkpoint.json")
DEFAULT_JUDGE_CONFIG = {"transport": "claude-cli", "mode": "dual-plus-adjudication"}


def attach_codex_audits(
    records: list[dict],
    audits: Iterable[dict],
) -> int:
    """Attach independently produced audits only when order and DOI agree."""
    by_order = {int(record["sample_order"]): record for record in records}
    attached = 0
    seen_orders: set[int] = set()
    for source in audits:
        audit = dict(source)
        order = int(audit.get("pilot_order", 0))
        if order in seen_orders:
            raise ValueError(f"duplicate pilot_order: {order}")
        seen_orders.add(order)
        record = by_order.get(order)
        expected_doi = str(record.get("doi", "")).strip().lower() if record else ""
        audit_doi = str(audit.get("doi", "")).strip().lower()
        if record is None or expected_doi != audit_doi:
            raise ValueError(
                f"order/DOI mismatch at pilot_order {order}: "
                f"reference={expected_doi!r}, audit={audit_doi!r}"
            )
        if not audit_record_is_complete({"codex_audit": audit}):
            raise ValueError(f"incomplete Codex audit at pilot_order {order}")
        record["codex_audit"] = audit
        attached += 1
    return attached


def _version_tuple(judge_config: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "parser_version": PARSER_VERSION,
        "classifier_version": CLASSIFIER_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "judge_config": judge_config or DEFAULT_JUDGE_CONFIG,
    }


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


def build_reference_records(
    records: Iterable[dict],
    n: int,
    seed: int,
    existing: Iterable[dict] = (),
) -> list[dict]:
    """Sample records and retain prior audit work for matching DOIs."""
    prior = {
        str(record.get("doi", "")).strip().lower(): record
        for record in existing
        if record.get("doi")
    }
    built: list[dict] = []
    for order, sampled in enumerate(
        sample_reference_records(records, n=n, seed=seed),
        start=1,
    ):
        record = dict(sampled)
        old = prior.get(str(record.get("doi", "")).strip().lower(), {})
        record.update(
            {
                "reference_version": REFERENCE_VERSION,
                "sample_seed": seed,
                "sample_order": order,
                "candidate_judging": old.get("candidate_judging"),
                "codex_audit": old.get("codex_audit"),
            }
        )
        built.append(record)
    return built


def resolve_reference_pdfs(
    records: Iterable[dict],
    root: str | Path = ".",
) -> list[dict]:
    """Refresh legacy PDF status using exact current project paths."""
    resolved_records: list[dict] = []
    for source in records:
        record = dict(source)
        record["_recorded_pdf_path"] = record.get("pdf_path")
        resolved = resolve_existing_pdf(
            record,
            str(record.get("_journal", "")),
            int(record.get("_year")),
            int(record.get("_month")),
            root=root,
        )
        record["pdf_path"] = str(resolved) if resolved else None
        record["_pdf_available"] = resolved is not None
        resolved_records.append(record)
    return resolved_records


def candidate_is_current(
    record: dict,
    input_fingerprint: str,
    versions: dict[str, Any] | None = None,
) -> bool:
    candidate = record.get("candidate_judging")
    expected = versions or _version_tuple()
    if not isinstance(candidate, dict) or not candidate.get("decision"):
        return False
    return candidate.get("input_fingerprint") == input_fingerprint and all(
        candidate.get(key) == value for key, value in expected.items()
    )


def candidate_versions_are_current(
    record: dict,
    versions: dict[str, Any] | None = None,
) -> bool:
    candidate = record.get("candidate_judging")
    expected = versions or _version_tuple()
    if not isinstance(candidate, dict) or not candidate.get("decision"):
        return False
    return all(candidate.get(key) == value for key, value in expected.items())


def select_pending_candidates(
    records: Iterable[dict],
    limit: int | None,
    rate: int | None,
) -> list[dict]:
    """Limit work conservatively so adjudication cannot exceed call budget."""
    selected = list(records)
    if limit is not None:
        selected = selected[: max(0, limit)]
    if rate is not None:
        selected = selected[: max(0, rate // 3)]
    return selected


def estimated_judge_calls(records: Iterable[dict]) -> tuple[int, int]:
    count = sum(1 for _ in records)
    return 2 * count, 3 * count


def summarize_records(records: Iterable[dict]) -> dict[str, Any]:
    rows = list(records)
    strata = Counter(
        "|".join(
            [
                str(row.get("_journal", "unknown")),
                str(row.get("_rule_family", "legacy")),
                str(row.get("label", "unknown")),
                "pdf" if row.get("_pdf_available") else "missing_pdf",
            ]
        )
        for row in rows
    )
    dois = {str(row.get("doi", "")).lower() for row in rows}
    return {
        "total": len(rows),
        "missing_pdf": sum(not row.get("_pdf_available") for row in rows),
        "anchors_present": [doi for doi in ANCHOR_DOIS if doi.lower() in dois],
        "strata": dict(sorted(strata.items())),
    }


def write_checkpoint_atomic(path: str | Path, checkpoint: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(destination) + ".tmp")
    temporary.write_text(
        json.dumps(checkpoint, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(destination)


def _keywords(record: dict) -> list[str]:
    raw = record.get("keywords") or []
    if isinstance(raw, str):
        return [part.strip() for part in raw.replace(";", ",").split(",") if part.strip()]
    return [str(value) for value in raw]


def run_candidates(
    records: list[dict],
    output: Path,
    checkpoint_path: Path,
    limit: int,
    rate: int | None,
    transport=claude_transport,
) -> dict[str, int]:
    """Run candidate judges only; independent Codex audit remains separate."""
    paper_budget = max(0, limit)
    if rate is not None:
        paper_budget = min(paper_budget, max(0, rate // 3))
    stats = {"papers": 0, "judge_calls": 0}

    for record in records:
        if stats["papers"] >= paper_budget:
            break
        path = Path(str(record.get("pdf_path") or ""))
        packet = extract_evidence(
            path,
            str(record.get("doi", "")),
            str(record.get("title", "")),
            str(record.get("abstract", "")),
            _keywords(record),
        )
        versions = _version_tuple()
        if candidate_is_current(record, packet.input_fingerprint, versions):
            continue

        def checkpointing_transport(prompt: str, judge_id: str) -> str:
            stats["judge_calls"] += 1
            write_checkpoint_atomic(
                checkpoint_path,
                {
                    "pending_doi": record.get("doi"),
                    "input_fingerprint": packet.input_fingerprint,
                    "next_judge": judge_id,
                    "judge_calls": stats["judge_calls"],
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            result = transport(prompt, judge_id)
            return result

        decision = judge_packet(
            packet,
            extract_signals(packet),
            checkpointing_transport,
            DEFAULT_JUDGE_CONFIG,
        )
        if (
            decision.judge_a is None
            and decision.judge_b is None
            and decision.adjudication is None
        ):
            write_checkpoint_atomic(
                checkpoint_path,
                {
                    "status": "transport_failed",
                    "pending_doi": record.get("doi"),
                    "input_fingerprint": packet.input_fingerprint,
                    "judge_calls": stats["judge_calls"],
                    "attempt_errors": decision.attempt_errors,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            raise RuntimeError(
                "all judge attempts failed; previous candidate was preserved"
            )
        record["candidate_judging"] = {
            "input_fingerprint": packet.input_fingerprint,
            **versions,
            "evidence_packet": packet.to_dict(),
            "decision": _jsonable(decision),
        }
        stats["papers"] += 1
        write_jsonl_atomic(output, records)
        write_checkpoint_atomic(
            checkpoint_path,
            {
                "pending_doi": None,
                "last_completed_doi": record.get("doi"),
                "judge_calls": stats["judge_calls"],
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )
    return stats


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-candidates", action="store_true")
    parser.add_argument("--attach-audit", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rate", type=int)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--results", type=Path, default=Path("results"))
    return parser


def main() -> int:
    args = _parser().parse_args()
    existing = load_jsonl(args.output)
    if args.build:
        result_files = sorted(args.results.glob("*/*.json"))
        legacy_records = resolve_reference_pdfs(
            load_legacy_records(result_files),
            root=Path.cwd(),
        )
        records = build_reference_records(
            legacy_records,
            n=args.size,
            seed=args.seed,
            existing=existing,
        )
        write_jsonl_atomic(args.output, records)
    else:
        records = existing

    if not records:
        raise SystemExit("No reference records found; run with --build first.")

    if args.attach_audit:
        attached = attach_codex_audits(records, load_jsonl(args.attach_audit))
        write_jsonl_atomic(args.output, records)
        print(json.dumps({"attached_codex_audits": attached}))

    summary = summarize_records(records)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    pending = [
        record
        for record in records
        if not candidate_versions_are_current(record)
    ]
    prospective = select_pending_candidates(pending, args.limit, args.rate)
    minimum, maximum = estimated_judge_calls(prospective)
    print(f"Estimated candidate judge calls: {minimum}-{maximum}")

    if args.dry_run or not args.run_candidates:
        return 0
    if args.limit is None:
        raise SystemExit("--run-candidates requires an explicit --limit.")
    stats = run_candidates(
        records,
        args.output,
        args.checkpoint,
        args.limit,
        args.rate,
    )
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
