"""Typed contracts for the evidence-grounded stylized-paper classifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


SCHEMA_VERSION = "2.0.0"
CLASSIFIER_VERSION = "classifier-v2.0.0"
PARSER_VERSION = "parser-v2.0.3"
RUBRIC_VERSION = "rubric-v2.0.3"


class V2Label(str, Enum):
    STYLIZED_CORE = "stylized_core"
    HYBRID = "hybrid"
    NOT_STYLIZED = "not_stylized"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class EvidenceSpan:
    kind: str
    page: int | None
    text: str
    heading: str | None = None

    def __post_init__(self) -> None:
        if self.page is not None and self.page < 1:
            raise ValueError("page must be positive")


@dataclass
class EvidencePacket:
    doi: str
    title: str
    abstract: str
    keywords: list[str]
    pdf_path: str | None
    page_text: dict[int, str]
    spans: list[EvidenceSpan]
    headings: list[EvidenceSpan]
    warnings: list[str]
    input_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EvidencePacket":
        data = dict(raw)
        data["page_text"] = {
            int(page): text for page, text in data["page_text"].items()
        }
        data["spans"] = [EvidenceSpan(**span) for span in data["spans"]]
        data["headings"] = [
            EvidenceSpan(**heading) for heading in data["headings"]
        ]
        return cls(**data)


@dataclass
class JudgeDecision:
    primary_contribution: str
    has_substantive_analytical_model: bool
    actors: list[str]
    decisions: list[str]
    analytical_tools: list[str]
    empirical_role: str
    technical_method_is_contribution: bool
    label: V2Label
    supporting_evidence: list[EvidenceSpan] = field(default_factory=list)
    opposing_evidence: list[EvidenceSpan] = field(default_factory=list)
    missing_evidence: list[str] = field(default_factory=list)
    rationale: str = ""


@dataclass
class FinalDecision:
    label: V2Label
    reason: str
    judge_a: JudgeDecision | None
    judge_b: JudgeDecision | None
    adjudication: JudgeDecision | None
    evidence_valid: bool
    abstained: bool
    judge_a_valid: bool | None = None
    judge_b_valid: bool | None = None
    adjudication_valid: bool | None = None
    attempt_errors: dict[str, str] = field(default_factory=dict)
