"""Token-efficient batched judging with per-paper evidence validation."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from typing import Callable, Iterable

from .models import EvidencePacket, FinalDecision, V2Label
from .judge import (
    _quote_options,
    _selected_spans,
    _span_is_quote_option,
    _span_is_supported,
    judge_packet,
    parse_decision,
    validate_decision,
)
from .signals import Signal


BatchItem = tuple[EvidencePacket, list[Signal]]
Transport = Callable[[str, str], str]


CITATION_SCHEMA = {
    "type": "object",
    "properties": {
        "quote_id": {"type": "string"},
    },
    "required": ["quote_id"],
    "additionalProperties": False,
}

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "primary_contribution": {"type": "string"},
        "has_substantive_analytical_model": {"type": "boolean"},
        "actors": {"type": "array", "items": {"type": "string"}},
        "decisions": {"type": "array", "items": {"type": "string"}},
        "analytical_tools": {"type": "array", "items": {"type": "string"}},
        "empirical_role": {"type": "string"},
        "technical_method_is_contribution": {"type": "boolean"},
        "label": {
            "type": "string",
            "enum": ["stylized_core", "hybrid", "not_stylized", "uncertain"],
        },
        "supporting_evidence": {
            "type": "array",
            "items": CITATION_SCHEMA,
        },
        "opposing_evidence": {
            "type": "array",
            "items": CITATION_SCHEMA,
        },
        "missing_evidence": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
    "required": [
        "primary_contribution",
        "has_substantive_analytical_model",
        "actors",
        "decisions",
        "analytical_tools",
        "empirical_role",
        "technical_method_is_contribution",
        "label",
        "supporting_evidence",
        "opposing_evidence",
        "missing_evidence",
        "rationale",
    ],
    "additionalProperties": False,
}

BATCH_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "doi": {"type": "string"},
                    "decision": DECISION_SCHEMA,
                },
                "required": ["doi", "decision"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["decisions"],
    "additionalProperties": False,
}


def _evidence(packet: EvidencePacket, signals: list[Signal]) -> dict:
    quote_options = [
        {"quote_id": f"q{index}", **option}
        for index, option in enumerate(_quote_options(packet))
    ]
    return {
        "doi": packet.doi,
        "title": packet.title,
        "abstract": packet.abstract,
        "keywords": packet.keywords,
        "spans": _selected_spans(packet),
        "quote_options": quote_options,
        "warnings": packet.warnings,
        "weak_signals": [asdict(signal) for signal in signals],
    }


def _prompt(
    items: list[BatchItem],
    role: str,
    prior: dict[str, tuple[str | Exception, str | Exception]] | None = None,
) -> str:
    role_instruction = {
        "judge_a": "Classify every paper independently from the rubric and evidence.",
        "judge_b": "Act as a skeptical independent reviewer and test inclusion and exclusion.",
        "adjudicator": "Resolve each listed disagreement independently from source evidence.",
    }[role]
    payload = []
    for packet, signals in items:
        row = {"doi": packet.doi, "evidence": _evidence(packet, signals)}
        if prior and packet.doi in prior:
            first, second = prior[packet.doi]
            row["prior_judgments"] = {
                "judge_a": first if isinstance(first, str) else str(first),
                "judge_b": second if isinstance(second, str) else str(second),
            }
            row["validation_feedback"] = {
                "judge_a": _validation_feedback(packet, first),
                "judge_b": _validation_feedback(packet, second),
            }
        payload.append(row)
    return f"""You classify academic papers by their primary contribution.
{role_instruction}

Labels:
- stylized_core: the primary contribution is a deliberately tractable analytical model yielding economic, managerial, or operational insight.
- hybrid: a substantive stylized analytical model exists, but empirical, experimental, or structural-estimation work is coequal or primary.
- not_stylized: there is no substantive stylized model, or the main contribution is empirical, experimental, structural, algorithmic, technical mathematical, queueing, machine learning, or simulation.
- uncertain: the supplied source evidence is insufficient or contradictory.

Rules:
1. A department, title, keyword, or weak signal is never decisive.
2. Positive labels require at least one quote_id whose quote option is a page-grounded model span.
3. supporting_evidence and opposing_evidence contain only objects of the form {{"quote_id": "qN"}}. Select IDs exactly; never copy or rewrite quote text.
4. A substantive model specifies actors, decisions, payoffs or assumptions and derives propositions or directional predictions.
5. Decide each DOI independently. Do not infer one paper's label from another.
6. For adjudication, correct every listed validation_feedback issue. A non-uncertain label requires at least one supporting quote_id. If no page-grounded model quote_id supports a positive label, change the label instead of asserting unsupported model evidence.

Papers:
{json.dumps(payload, ensure_ascii=False, indent=2)}

Return one JSON object matching the supplied schema. Include each input DOI exactly once."""


def _validation_feedback(
    packet: EvidencePacket, raw: str | Exception
) -> list[str]:
    if isinstance(raw, Exception):
        return [f"judge transport or batch failure: {raw}"]
    try:
        decision = parse_decision(raw)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return [f"judge decision could not be parsed: {exc}"]

    feedback: list[str] = []
    evidence = decision.supporting_evidence + decision.opposing_evidence
    if any(
        not _span_is_supported(packet, span)
        or not _span_is_quote_option(packet, span)
        for span in evidence
    ):
        feedback.append("one or more selected quote_ids are not source-grounded")
    if decision.label is not V2Label.UNCERTAIN and not decision.supporting_evidence:
        feedback.append("non-uncertain label requires a supporting quote_id")
    if decision.label in {V2Label.STYLIZED_CORE, V2Label.HYBRID} and not any(
        span.kind == "model" and span.page is not None
        for span in decision.supporting_evidence
    ):
        feedback.append(
            "positive label requires a page-grounded model quote_id"
        )
    return feedback or ["decision passed evidence validation"]


def _strip_fences(raw: str) -> str:
    clean = raw.strip()
    clean = re.sub(r"^```(?:json)?\s*", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s*```$", "", clean)
    return clean.strip()


def _parse_batch(
    raw: str,
    expected: set[str],
    packets: dict[str, EvidencePacket],
) -> dict[str, str]:
    payload = json.loads(_strip_fences(raw))
    rows = payload.get("decisions")
    if not isinstance(rows, list):
        raise ValueError("batch response has no decisions array")
    parsed: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("decision"), dict):
            raise ValueError("invalid batch decision row")
        doi = str(row.get("doi", ""))
        if doi in parsed:
            raise ValueError(f"duplicate DOI in batch response: {doi}")
        if doi not in packets:
            raise ValueError(f"unexpected DOI in batch response: {doi}")
        decision = dict(row["decision"])
        options = {
            f"q{index}": option
            for index, option in enumerate(_quote_options(packets[doi]))
        }
        for field in ("supporting_evidence", "opposing_evidence"):
            citations = decision.get(field)
            if not isinstance(citations, list):
                raise ValueError(f"{field} must be a list")
            resolved = []
            for citation in citations:
                quote_id = citation.get("quote_id") if isinstance(citation, dict) else None
                if quote_id not in options:
                    raise ValueError(f"unknown quote_id for {doi}: {quote_id}")
                resolved.append(options[quote_id])
            decision[field] = resolved
        parsed[doi] = json.dumps(decision, ensure_ascii=False)
    if set(parsed) != expected:
        raise ValueError(
            f"batch DOI mismatch: expected {sorted(expected)}, got {sorted(parsed)}"
        )
    return parsed


def _call_role(
    items: list[BatchItem],
    role: str,
    transport: Transport,
    prior: dict[str, tuple[str | Exception, str | Exception]] | None = None,
) -> dict[str, str | Exception]:
    raw = transport(_prompt(items, role, prior), role)
    try:
        return _parse_batch(
            raw,
            {packet.doi for packet, _ in items},
            {packet.doi: packet for packet, _ in items},
        )
    except Exception as exc:
        if len(items) == 1:
            return {items[0][0].doi: exc}
        midpoint = len(items) // 2
        left = _call_role(items[:midpoint], role, transport, prior)
        right = _call_role(items[midpoint:], role, transport, prior)
        return {**left, **right}


def _is_valid(packet: EvidencePacket, raw: str | Exception) -> bool:
    if isinstance(raw, Exception):
        return False
    try:
        return validate_decision(packet, parse_decision(raw))
    except (TypeError, ValueError, json.JSONDecodeError):
        return False


def _needs_adjudication(
    packet: EvidencePacket,
    first: str | Exception,
    second: str | Exception,
) -> bool:
    if not _is_valid(packet, first) or not _is_valid(packet, second):
        return True
    return parse_decision(first).label != parse_decision(second).label


def _chunks(
    items: list[BatchItem], max_items: int, max_chars: int
) -> Iterable[list[BatchItem]]:
    current: list[BatchItem] = []
    current_chars = 0
    for item in items:
        estimate = len(json.dumps(_evidence(*item), ensure_ascii=False))
        if current and (len(current) >= max_items or current_chars + estimate > max_chars):
            yield current
            current = []
            current_chars = 0
        current.append(item)
        current_chars += estimate
    if current:
        yield current


def judge_batch(
    items: list[BatchItem],
    transport: Transport,
    *,
    max_items: int = 8,
    max_chars: int = 480_000,
) -> dict[str, FinalDecision]:
    if max_items < 1 or max_chars < 1:
        raise ValueError("batch limits must be positive")
    dois = [packet.doi for packet, _ in items]
    if len(dois) != len(set(dois)):
        raise ValueError("batch DOI values must be unique")

    results: dict[str, FinalDecision] = {}
    for chunk in _chunks(items, max_items, max_chars):
        judge_a = _call_role(chunk, "judge_a", transport)
        reversed_chunk = list(reversed(chunk))
        judge_b = _call_role(reversed_chunk, "judge_b", transport)
        unresolved = [
            item
            for item in chunk
            if _needs_adjudication(
                item[0], judge_a[item[0].doi], judge_b[item[0].doi]
            )
        ]
        prior = {
            packet.doi: (judge_a[packet.doi], judge_b[packet.doi])
            for packet, _ in unresolved
        }
        adjudication = (
            _call_role(unresolved, "adjudicator", transport, prior)
            if unresolved
            else {}
        )

        for packet, signals in chunk:
            outputs = {
                "judge_a": judge_a[packet.doi],
                "judge_b": judge_b[packet.doi],
                "adjudicator": adjudication.get(packet.doi),
            }

            def local_transport(_prompt_text: str, role: str) -> str:
                output = outputs[role]
                if isinstance(output, Exception):
                    raise RuntimeError(str(output)) from output
                if output is None:
                    raise RuntimeError(f"missing {role} batch decision")
                return output

            results[packet.doi] = judge_packet(
                packet,
                signals,
                local_transport,
                {"transport": "claude-cli", "mode": "batched-dual-plus-adjudication"},
            )
    return {doi: results[doi] for doi in dois}
