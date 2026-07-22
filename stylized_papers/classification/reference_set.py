"""Deterministic reference-set sampling and audit record helpers."""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable


ANCHOR_DOIS = [
    "10.1287/mnsc.2021.4063",  # empirical paper mislabeled by department
    "10.1287/mnsc.2017.2826",  # principal-agent paper rejected by arrival rate
    "10.1287/mnsc.2021.4125",  # duopoly paper rejected by queueing extension
    "10.1287/msom.2023.0583",  # real Model section missed by legacy parser
    "10.1177/10591478261428908",  # explicitly stylized POMS paper missed
    "10.1287/mnsc.2023.02555",  # empirical paper matched on screening keyword
    "10.1287/mnsc.2022.4438",  # analytical plus field-experiment hybrid
]

VALID_AUDIT_LABELS = {
    "stylized_core",
    "hybrid",
    "not_stylized",
    "uncertain",
}

NON_RESEARCH_TITLES = {
    "editorial board",
    "issue information",
    "table of contents",
    "masthead",
    "front matter",
    "management insights",
    "research and management insights",
    "call for papers",
    "in memoriam",
}


def is_research_record(record: dict) -> bool:
    """Exclude unambiguous front matter while retaining research about editing."""
    title = " ".join(str(record.get("title", "")).split()).casefold()
    if not title or title in NON_RESEARCH_TITLES:
        return False
    if re.fullmatch(
        r"\d{4} reviewers(?: and (?:guest )?(?:associate )?editors)?", title
    ):
        return False
    if re.fullmatch(
        r"acknowledg(?:e)?ments? to editors and reviewers(?: \(\d{4}\))?",
        title,
    ):
        return False
    if re.fullmatch(
        r"\d{4} (?:<i>)?management science(?:</i>)? service awards",
        title,
    ):
        return False
    if re.match(r"^call for papers\s*[:\-–—]", title):
        return False
    if re.match(r"^in memoriam\s*:", title):
        return False
    return not title.startswith(
        (
            "editorial statement",
            "editorial statements",
            "from the editor",
            "erratum",
            "correction to ",
            "retraction",
        )
    )


def rule_family(rule: str | None) -> str:
    value = rule or ""
    if value == "S1_abstract_positive":
        return "S1_positive"
    if value == "S1_abstract_negative":
        return "S1_negative"
    if value.startswith("S2"):
        return "S2"
    if value.startswith("S3"):
        return "S3"
    return "legacy"


def load_legacy_records(result_files: Iterable[str | Path]) -> list[dict]:
    records: list[dict] = []
    for result_path in sorted(Path(path) for path in result_files):
        data = json.loads(result_path.read_text(encoding="utf-8"))
        journal = str(
            data.get("journal_abbr") or result_path.parent.name
        ).lower()
        year = int(data.get("year") or result_path.stem.split("-")[0])
        month = int(data.get("month") or result_path.stem.split("-")[1])
        for entry in data.get("all", []):
            record = dict(entry)
            pdf_path = record.get("pdf_path")
            record.update(
                {
                    "_journal": journal,
                    "_year": year,
                    "_month": month,
                    "_pdf_available": bool(pdf_path and Path(pdf_path).exists()),
                    "_result_file": str(result_path),
                    "_rule_family": rule_family(record.get("rule")),
                }
            )
            records.append(record)
    return records


def _prepared_record(record: dict) -> dict:
    prepared = dict(record)
    prepared.setdefault("_rule_family", rule_family(prepared.get("rule")))
    prepared.setdefault(
        "_pdf_available",
        bool(
            prepared.get("pdf_path")
            and Path(str(prepared["pdf_path"])).exists()
        ),
    )
    return prepared


def sample_reference_records(
    records: Iterable[dict],
    n: int = 300,
    seed: int = 20260713,
) -> list[dict]:
    """Return an input-order-independent, DOI-deduplicated stratified sample."""
    if n < 1:
        return []
    unique: dict[str, dict] = {}
    ordered = sorted(
        (
            _prepared_record(record)
            for record in records
            if is_research_record(record)
        ),
        key=lambda item: (
            str(item.get("doi", "")),
            str(item.get("_result_file", "")),
            str(item.get("title", "")),
        ),
    )
    for record in ordered:
        doi = str(record.get("doi", "")).strip().lower()
        if doi and doi not in unique:
            unique[doi] = record

    selected: list[dict] = []
    selected_dois: set[str] = set()
    for anchor in ANCHOR_DOIS:
        key = anchor.lower()
        if key in unique and len(selected) < n:
            selected.append(unique[key])
            selected_dois.add(key)

    strata: dict[tuple, list[dict]] = defaultdict(list)
    for doi, record in unique.items():
        if doi in selected_dois:
            continue
        stratum = (
            record.get("_journal"),
            record.get("_rule_family"),
            record.get("label"),
            bool(record.get("_pdf_available")),
        )
        strata[stratum].append(record)

    rng = random.Random(seed)
    for key in sorted(strata, key=str):
        strata[key].sort(key=lambda item: str(item.get("doi", "")))
        rng.shuffle(strata[key])

    active = sorted(strata, key=str)
    for key in active:
        if strata[key] and len(selected) < n:
            selected.append(strata[key].pop())

    slots = n - len(selected)
    remaining_total = sum(len(strata[key]) for key in active)
    if slots > 0 and remaining_total > 0:
        raw_allocations = {
            key: slots * len(strata[key]) / remaining_total for key in active
        }
        allocations = {
            key: min(len(strata[key]), math.floor(raw_allocations[key]))
            for key in active
        }
        unallocated = slots - sum(allocations.values())
        remainder_order = sorted(
            active,
            key=lambda key: (
                -(raw_allocations[key] - allocations[key]),
                str(key),
            ),
        )
        while unallocated > 0:
            progressed = False
            for key in remainder_order:
                if allocations[key] < len(strata[key]) and unallocated > 0:
                    allocations[key] += 1
                    unallocated -= 1
                    progressed = True
            if not progressed:
                break
        for key in active:
            take = allocations[key]
            selected.extend(strata[key][-take:] if take else [])
    return selected


def audit_record_is_complete(record: dict) -> bool:
    audit = record.get("codex_audit")
    if not isinstance(audit, dict):
        return False
    return (
        audit.get("label") in VALID_AUDIT_LABELS
        and isinstance(audit.get("evidence"), list)
        and bool(audit["evidence"])
        and bool(str(audit.get("rationale", "")).strip())
    )


def load_jsonl(path: str | Path) -> list[dict]:
    source = Path(path)
    if not source.exists():
        return []
    return [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl_atomic(path: str | Path, records: Iterable[dict]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload = "".join(
        json.dumps(record, ensure_ascii=False, default=str) + "\n"
        for record in records
    )
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(destination)
