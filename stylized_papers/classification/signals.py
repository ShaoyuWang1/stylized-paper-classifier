"""Nonbinding evidence signals for the v2 stylized-paper classifier."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import EvidencePacket


@dataclass(frozen=True)
class Signal:
    kind: str
    name: str
    source: str
    page: int | None
    excerpt: str


PATTERNS: dict[str, dict[str, str]] = {
    "analytical": {
        "stylized_model": r"\bstylized (?:analytical |analytic |theoretical )?model\b",
        "analytical_model": r"\banalyt(?:ic|ical) model\b",
        "theoretical_model": r"\btheoretical model\b",
        "game_theory": r"\bgame[- ]theoretic(?:al)?\b|\bgame theory\b",
        "nash_equilibrium": r"\bnash equilibrium\b",
        "stackelberg": r"\bstackelberg\b",
        "backward_induction": r"\bbackward induction\b",
        "principal_agent": r"\bprincipal[- ]agent\b|\bprincipal\b.{0,80}\bagent\b",
        "moral_hazard": r"\bmoral hazard\b",
        "adverse_selection": r"\badverse selection\b",
        "signaling": r"\bsignall?ing (?:game|model)\b",
        "screening": r"\bscreening model\b",
        "duopoly": r"\bduopol(?:y|istic)\b",
        "oligopoly": r"\boligopol(?:y|istic)\b",
        "two_period": r"\btwo[- ]period model\b",
        "two_stage": r"\btwo[- ]stage model\b",
        "mechanism_design": r"\bmechanism design\b",
        "comparative_statics": r"\bcomparative statics\b",
    },
    "empirical": {
        "empirical": r"\bempirical (?:study|analysis|evidence|research|operations?)\b",
        "field_experiment": r"\bfield experiments?\b",
        "randomized_experiment": r"\brandomi[sz]ed(?: controlled)? (?:trial|experiment)\b",
        "laboratory_experiment": r"\b(?:laboratory|lab) experiment\b",
        "regression": r"\bregressions?\b",
        "structural_estimation": r"\bstructural (?:econometric |regression )?estimation\b",
        "difference_in_differences": r"\bdifference[- ]in[- ]differences\b",
        "instrumental_variables": r"\binstrumental variables?\b",
        "survey": r"\bsurvey (?:data|evidence|study|experiment)\b",
        "participants": r"\bparticipants\b|\bhuman subjects\b",
        "using_data": r"\busing (?:a |an |the )?(?:data|dataset|panel|sample)\b",
    },
    "technical": {
        "queueing": r"\bqueue(?:ing|s)?\b",
        "arrival_rate": r"\barrival rate\b",
        "service_rate": r"\bservice rate\b",
        "heavy_traffic": r"\bheavy[- ]traffic\b",
        "regret": r"\b(?:cumulative )?regret\b",
        "bandit": r"\bmulti[- ]?armed bandit\b",
        "machine_learning": r"\bmachine learning\b|\bdeep learning\b|\bneural network\b",
        "reinforcement_learning": r"\breinforcement learning\b",
        "np_hard": r"\bNP[- ]hard\b",
        "approximation_algorithm": r"\bapproximation (?:ratio|algorithm|guarantee)\b",
        "integer_programming": r"\binteger (?:linear )?programming\b",
        "dynamic_programming": r"\bdynamic programming\b",
        "robust_optimization": r"\b(?:distributionally )?robust optimization\b",
        "monte_carlo": r"\bMonte Carlo\b",
    },
}


def _excerpt(text: str, match: re.Match[str], radius: int = 90) -> str:
    start = max(0, match.start() - radius)
    end = min(len(text), match.end() + radius)
    return re.sub(r"\s+", " ", text[start:end]).strip()


def extract_signals(packet: EvidencePacket) -> list[Signal]:
    """Extract coexisting weak signals without assigning a final label."""
    sources: list[tuple[str, int | None, str]] = [
        ("abstract", None, packet.abstract or "")
    ]
    sources.extend(("keyword", None, keyword) for keyword in packet.keywords)
    sources.extend((span.kind, span.page, span.text) for span in packet.spans)

    signals: list[Signal] = []
    seen: set[tuple[str, str, str, int | None]] = set()
    for source, page, text in sources:
        for kind, named_patterns in PATTERNS.items():
            for name, pattern in named_patterns.items():
                match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
                key = (kind, name, source, page)
                if match and key not in seen:
                    signals.append(
                        Signal(kind, name, source, page, _excerpt(text, match))
                    )
                    seen.add(key)
    return signals
