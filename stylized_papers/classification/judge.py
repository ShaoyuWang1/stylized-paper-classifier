"""Blind, evidence-grounded judging for stylized-paper classification."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .models import (
    EvidencePacket,
    EvidenceSpan,
    FinalDecision,
    JudgeDecision,
    V2Label,
)
from .signals import Signal


Transport = Callable[[str, str], str]

REQUIRED_KEYS = {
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
}


def _selected_spans(packet: EvidencePacket) -> list[dict]:
    selected: list[dict] = []
    counts: dict[str, int] = {}
    for span in packet.spans:
        counts[span.kind] = counts.get(span.kind, 0) + 1
        if counts[span.kind] > 2:
            continue
        raw = asdict(span)
        raw["text"] = span.text[:2500]
        selected.append(raw)
    return selected


def _quote_options(packet: EvidencePacket) -> list[dict]:
    """Offer short, program-derived citations that remain grounded in source text."""
    options: list[dict] = []
    seen: set[tuple[str, int | None, str]] = set()

    def add(kind: str, page: int | None, text: str, heading: str | None) -> None:
        clean = re.sub(r"\s+", " ", text).strip()
        key = (kind, page, clean.casefold())
        if 8 <= len(clean) <= 500 and key not in seen:
            options.append(
                {"kind": kind, "page": page, "text": clean, "heading": heading}
            )
            seen.add(key)

    for sentence in re.split(r"(?<=[.!?])\s+", packet.abstract or ""):
        add("abstract", None, sentence, None)
    for keyword in packet.keywords:
        add("keyword", None, keyword, None)

    priority_terms = re.compile(
        r"\b(model|consider|assume|firm|consumer|platform|decision|choose|"
        r"profit|utility|equilibrium|experiment|data|estimate|result|"
        r"conclusion|algorithm|regression)\b",
        re.IGNORECASE,
    )
    for span in packet.spans:
        if span.heading:
            add(span.kind, span.page, span.heading, span.heading)
        candidates = []
        for index, line in enumerate(span.text.splitlines()):
            clean = re.sub(r"\s+", " ", line).strip()
            if 12 <= len(clean) <= 500:
                candidates.append((not bool(priority_terms.search(clean)), index, clean))
        for _, _, clean in sorted(candidates)[:30]:
            add(span.kind, span.page, clean, span.heading)
    return options


def build_judge_prompt(
    packet: EvidencePacket,
    signals: list[Signal],
    judge_id: str,
) -> str:
    """Build a blind prompt containing source evidence but no legacy decision."""
    role_instruction = (
        "Classify from the rubric and source evidence."
        if judge_id == "judge_a"
        else "Act as a skeptical reviewer: actively test both inclusion and exclusion."
    )
    evidence = {
        "doi": packet.doi,
        "title": packet.title,
        "abstract": packet.abstract,
        "keywords": packet.keywords,
        "spans": _selected_spans(packet),
        "quote_options": _quote_options(packet),
        "warnings": packet.warnings,
        "weak_signals": [asdict(signal) for signal in signals],
    }
    return f"""You classify academic papers by their primary contribution.
{role_instruction}

Labels:
- stylized_core: the primary contribution is a deliberately tractable analytical
  model yielding economic, managerial, or operational insight.
- hybrid: a substantive stylized analytical model exists, but empirical,
  experimental, or structural-estimation work is coequal or primary.
- not_stylized: no substantive stylized analytical model, or the main
  contribution is empirical identification, experimentation, structural
  estimation, algorithms, technical optimization, queueing/stochastic-process
  technique, machine learning, or simulation.
- uncertain: the available source evidence is insufficient or contradictory.

Rules:
1. A department, title, or single keyword is never decisive.
2. Missing PDF/model text is missing evidence, not negative evidence.
3. stylized_core and hybrid require a verbatim quote from a page-grounded model
   span. Do not cite the abstract as model evidence.
4. Quote only text present in the supplied evidence and preserve its page.
5. Weak signals are routing hints, not labels.
6. Every evidence item must copy the entire text of one quote_options item as a
   single contiguous substring and preserve that option's kind and page. Never
   invent a fragment, join options, repair hyphenation, or normalize missing
   spaces inside quoted evidence.
7. For hybrid, a substantive analytical model explicitly specifies actors,
   decisions, payoffs or assumptions and derives propositions or directional
   predictions; it need not be coequal with the empirical contribution. A
   verbal intuition or an estimating equation alone is not substantive.

Evidence packet:
{json.dumps(evidence, ensure_ascii=False)}

Return JSON only with exactly these fields:
{{
  "primary_contribution": "analytical_model|empirical|experimental|structural_estimation|algorithmic|technical_mathematical|other|uncertain",
  "has_substantive_analytical_model": true,
  "actors": ["actor"],
  "decisions": ["decision"],
  "analytical_tools": ["tool"],
  "empirical_role": "none|validation|coequal|primary|uncertain",
  "technical_method_is_contribution": false,
  "label": "stylized_core|hybrid|not_stylized|uncertain",
  "supporting_evidence": [
    {{"kind": "model|empirical|introduction|conclusion|abstract|keyword", "page": 6, "text": "verbatim quote", "heading": "3. Model"}}
  ],
  "opposing_evidence": [],
  "missing_evidence": [],
  "rationale": "concise explanation"
}}
Use null for page when citing abstract or keyword evidence."""


def _strip_fences(raw: str) -> str:
    clean = raw.strip()
    clean = re.sub(r"^```(?:json)?\s*", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s*```$", "", clean)
    return clean.strip()


def parse_decision(raw: str) -> JudgeDecision:
    data = json.loads(_strip_fences(raw))
    missing = REQUIRED_KEYS - data.keys()
    if missing:
        raise ValueError(f"judge output missing keys: {sorted(missing)}")
    try:
        label = V2Label(data["label"])
    except ValueError as exc:
        raise ValueError(f"unknown judge label: {data['label']}") from exc

    for key in ("actors", "decisions", "analytical_tools", "missing_evidence"):
        if not isinstance(data[key], list):
            raise ValueError(f"{key} must be a list")
    if not isinstance(data["has_substantive_analytical_model"], bool):
        raise ValueError("has_substantive_analytical_model must be boolean")
    if not isinstance(data["technical_method_is_contribution"], bool):
        raise ValueError("technical_method_is_contribution must be boolean")

    return JudgeDecision(
        primary_contribution=str(data["primary_contribution"]),
        has_substantive_analytical_model=data[
            "has_substantive_analytical_model"
        ],
        actors=[str(value) for value in data["actors"]],
        decisions=[str(value) for value in data["decisions"]],
        analytical_tools=[str(value) for value in data["analytical_tools"]],
        empirical_role=str(data["empirical_role"]),
        technical_method_is_contribution=data[
            "technical_method_is_contribution"
        ],
        label=label,
        supporting_evidence=[
            EvidenceSpan(**span) for span in data["supporting_evidence"]
        ],
        opposing_evidence=[
            EvidenceSpan(**span) for span in data["opposing_evidence"]
        ],
        missing_evidence=[str(value) for value in data["missing_evidence"]],
        rationale=str(data["rationale"]),
    )


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _span_is_supported(packet: EvidencePacket, span: EvidenceSpan) -> bool:
    if not span.text.strip():
        return False
    if span.page is None:
        if span.kind == "abstract":
            source = packet.abstract
        elif span.kind == "keyword":
            source = " | ".join(packet.keywords)
        else:
            return False
    else:
        source = packet.page_text.get(span.page, "")
    return _normalize(span.text) in _normalize(source)


def _span_is_quote_option(packet: EvidencePacket, span: EvidenceSpan) -> bool:
    key = (span.kind, span.page, _normalize(span.text))
    allowed = {
        (option["kind"], option["page"], _normalize(option["text"]))
        for option in _quote_options(packet)
    }
    return key in allowed


def validate_decision(packet: EvidencePacket, decision: JudgeDecision) -> bool:
    evidence = decision.supporting_evidence + decision.opposing_evidence
    if not all(
        _span_is_supported(packet, span) and _span_is_quote_option(packet, span)
        for span in evidence
    ):
        return False
    if decision.label is V2Label.UNCERTAIN:
        return True
    if not decision.supporting_evidence:
        return False
    if decision.label in {V2Label.STYLIZED_CORE, V2Label.HYBRID}:
        return any(
            span.kind == "model" and span.page is not None
            for span in decision.supporting_evidence
        )
    return True


def _attempt(
    packet: EvidencePacket,
    signals: list[Signal],
    transport: Transport,
    judge_id: str,
    prompt: str | None = None,
) -> tuple[JudgeDecision | None, bool, str | None]:
    try:
        raw = transport(
            prompt or build_judge_prompt(packet, signals, judge_id),
            judge_id,
        )
        decision = parse_decision(raw)
        valid = validate_decision(packet, decision)
        return decision, valid, None if valid else "evidence_validation_failed"
    except (
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        json.JSONDecodeError,
    ) as exc:
        return None, False, f"{type(exc).__name__}: {exc}"


def _adjudication_prompt(
    packet: EvidencePacket,
    signals: list[Signal],
    judge_a: JudgeDecision | None,
    judge_b: JudgeDecision | None,
) -> str:
    base = build_judge_prompt(packet, signals, "adjudicator")
    arguments = {
        "judge_a": asdict(judge_a) if judge_a else None,
        "judge_b": asdict(judge_b) if judge_b else None,
    }
    return (
        base
        + "\n\nIndependently adjudicate the disagreement or invalid evidence. "
        + "Do not defer to either label. Candidate arguments:\n"
        + json.dumps(arguments, ensure_ascii=False, default=str)
    )


def judge_packet(
    packet: EvidencePacket,
    signals: list[Signal],
    transport: Transport,
    judge_config: dict,
) -> FinalDecision:
    """Run blind judges, validate source grounding, and adjudicate conflicts."""
    del judge_config  # Recorded by the caller; it must not influence evidence.
    judge_a, valid_a, error_a = _attempt(packet, signals, transport, "judge_a")
    judge_b, valid_b, error_b = _attempt(packet, signals, transport, "judge_b")
    attempt_errors = {
        key: error
        for key, error in (("judge_a", error_a), ("judge_b", error_b))
        if error
    }

    if valid_a and valid_b and judge_a and judge_b and judge_a.label == judge_b.label:
        return FinalDecision(
            label=judge_a.label,
            reason=judge_a.rationale,
            judge_a=judge_a,
            judge_b=judge_b,
            adjudication=None,
            evidence_valid=True,
            abstained=judge_a.label is V2Label.UNCERTAIN,
            judge_a_valid=valid_a,
            judge_b_valid=valid_b,
            adjudication_valid=None,
            attempt_errors=attempt_errors,
        )

    adjudication, valid_adjudication, adjudication_error = _attempt(
        packet,
        signals,
        transport,
        "adjudicator",
        _adjudication_prompt(packet, signals, judge_a, judge_b),
    )
    if adjudication_error:
        attempt_errors["adjudicator"] = adjudication_error
    if valid_adjudication and adjudication:
        return FinalDecision(
            label=adjudication.label,
            reason=adjudication.rationale,
            judge_a=judge_a,
            judge_b=judge_b,
            adjudication=adjudication,
            evidence_valid=True,
            abstained=adjudication.label is V2Label.UNCERTAIN,
            judge_a_valid=valid_a,
            judge_b_valid=valid_b,
            adjudication_valid=valid_adjudication,
            attempt_errors=attempt_errors,
        )

    return FinalDecision(
        label=V2Label.UNCERTAIN,
        reason="Judges failed to produce a supported decision.",
        judge_a=judge_a,
        judge_b=judge_b,
        adjudication=adjudication,
        evidence_valid=False,
        abstained=True,
        judge_a_valid=valid_a,
        judge_b_valid=valid_b,
        adjudication_valid=valid_adjudication,
        attempt_errors=attempt_errors,
    )


def _run_claude(prompt: str) -> str:
    claude_bin = resolve_claude_bin()
    try:
        proc = subprocess.run(
            [claude_bin, "-p", prompt],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("claude CLI timed out after 120 seconds") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"claude CLI failed: {proc.stderr.strip()[:200]}")
    if not proc.stdout.strip():
        raise RuntimeError("claude CLI returned empty output")
    return proc.stdout.strip()


def resolve_claude_bin() -> str:
    """Resolve the current Claude CLI without pinning a stale Node version."""
    explicit = os.environ.get("STYLIZED_CLAUDE_BIN")
    if explicit:
        candidate = Path(explicit).expanduser()
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise RuntimeError(
                f"STYLIZED_CLAUDE_BIN is not executable: {candidate}"
            )
        return str(candidate)
    resolved = shutil.which("claude")
    if not resolved:
        raise RuntimeError(
            "Claude CLI not found on PATH; set STYLIZED_CLAUDE_BIN explicitly."
        )
    return resolved


def claude_transport(prompt: str, judge_id: str) -> str:
    """Call Claude and make one JSON-format repair attempt when necessary."""
    del judge_id
    raw = _run_claude(prompt)
    try:
        json.loads(_strip_fences(raw))
        return raw
    except json.JSONDecodeError:
        repair = (
            "Return the following content as one valid JSON object only. "
            "Preserve its semantic decision and evidence; add no commentary:\n"
            + raw
        )
        return _run_claude(repair)
