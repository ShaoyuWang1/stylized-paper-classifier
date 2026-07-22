import json
import subprocess

import pytest

from stylized_papers.classification.models import EvidencePacket, EvidenceSpan, V2Label
from stylized_papers.classification.judge import _run_claude, build_judge_prompt, judge_packet, resolve_claude_bin
from stylized_papers.classification.signals import Signal


MODEL_QUOTE = "A platform chooses price before a seller chooses quality."


def evidence_packet() -> EvidencePacket:
    return EvidencePacket(
        doi="doi",
        title="Model Paper",
        abstract="We study a platform and a seller.",
        keywords=["game theory"],
        pdf_path="paper.pdf",
        page_text={6: f"3. Model\n{MODEL_QUOTE}"},
        spans=[EvidenceSpan("model", 6, MODEL_QUOTE, "3. Model")],
        headings=[EvidenceSpan("model", 6, "3. Model", "3. Model")],
        warnings=[],
        input_fingerprint="fp",
    )


def raw(
    label: str,
    quote: str = MODEL_QUOTE,
    kind: str = "model",
    page: int | None = 6,
) -> str:
    return json.dumps(
        {
            "primary_contribution": "analytical_model",
            "has_substantive_analytical_model": True,
            "actors": ["platform", "seller"],
            "decisions": ["price", "quality"],
            "analytical_tools": ["backward induction"],
            "empirical_role": "none",
            "technical_method_is_contribution": False,
            "label": label,
            "supporting_evidence": [
                {
                    "kind": kind,
                    "page": page,
                    "text": quote,
                    "heading": "3. Model" if kind == "model" else None,
                }
            ],
            "opposing_evidence": [],
            "missing_evidence": [],
            "rationale": "The analytical model is the primary contribution.",
        }
    )


def test_prompt_defines_empirics_primary_with_substantive_model_as_hybrid():
    prompt = " ".join(build_judge_prompt(evidence_packet(), [], "judge_a").split())

    assert "it need not be coequal with the empirical contribution" in prompt
    assert "derives propositions or directional predictions" in prompt


def test_two_valid_agreeing_judges_are_accepted_without_adjudication():
    calls = []

    def transport(prompt, judge_id):
        calls.append(judge_id)
        return raw("stylized_core")

    result = judge_packet(evidence_packet(), [], transport, {"name": "fake"})

    assert result.label is V2Label.STYLIZED_CORE
    assert calls == ["judge_a", "judge_b"]
    assert result.adjudication is None
    assert result.evidence_valid
    assert result.judge_a_valid is True
    assert result.judge_b_valid is True
    assert result.adjudication_valid is None


def test_disagreement_triggers_adjudication():
    outputs = {
        "judge_a": raw("stylized_core"),
        "judge_b": raw("hybrid"),
        "adjudicator": raw("hybrid"),
    }

    result = judge_packet(
        evidence_packet(),
        [],
        lambda _, judge_id: outputs[judge_id],
        {"name": "fake"},
    )

    assert result.label is V2Label.HYBRID
    assert result.adjudication is not None


def test_unsupported_quote_forces_uncertain_when_adjudication_is_also_invalid():
    invalid = raw("stylized_core", quote="This quote does not exist.")

    result = judge_packet(
        evidence_packet(),
        [],
        lambda *_: invalid,
        {"name": "fake"},
    )

    assert result.label is V2Label.UNCERTAIN
    assert result.abstained
    assert not result.evidence_valid
    assert result.judge_a_valid is False
    assert result.judge_b_valid is False
    assert result.adjudication_valid is False


def test_positive_label_requires_page_grounded_model_evidence():
    abstract_only = raw(
        "stylized_core",
        quote="We study a platform and a seller.",
        kind="abstract",
        page=None,
    )

    result = judge_packet(
        evidence_packet(),
        [],
        lambda *_: abstract_only,
        {"name": "fake"},
    )

    assert result.label is V2Label.UNCERTAIN


def test_evidence_must_match_a_supplied_quote_option():
    fragment_only = raw(
        "not_stylized",
        quote="platform chooses price",
        kind="model",
        page=6,
    )

    result = judge_packet(
        evidence_packet(),
        [],
        lambda *_: fragment_only,
        {"name": "fake"},
    )

    assert result.label is V2Label.UNCERTAIN
    assert result.judge_a_valid is False


def test_abstract_evidence_can_support_clear_not_stylized_decision():
    packet = evidence_packet()
    packet.abstract = "We conduct a randomized field experiment."
    empirical = raw(
        "not_stylized",
        quote="We conduct a randomized field experiment.",
        kind="abstract",
        page=None,
    )

    result = judge_packet(packet, [], lambda *_: empirical, {"name": "fake"})

    assert result.label is V2Label.NOT_STYLIZED
    assert result.evidence_valid


def test_transport_failure_abstains_instead_of_becoming_negative():
    def failed_transport(*_):
        raise RuntimeError("provider unavailable")

    result = judge_packet(
        evidence_packet(), [], failed_transport, {"name": "fake"}
    )

    assert result.label is V2Label.UNCERTAIN
    assert result.abstained
    assert "provider unavailable" in result.attempt_errors["judge_a"]
    assert "provider unavailable" in result.attempt_errors["judge_b"]
    assert "provider unavailable" in result.attempt_errors["adjudicator"]


def test_prompt_excludes_historical_labels_and_rules():
    prompt = build_judge_prompt(
        evidence_packet(),
        [Signal("analytical", "stackelberg", "model", 6, MODEL_QUOTE)],
        "judge_a",
    )

    forbidden = [
        "S1_abstract_positive",
        "S2_department",
        "S3_llm",
        "historical label",
    ]
    assert all(term not in prompt for term in forbidden)
    assert MODEL_QUOTE in prompt
    assert "stylized_core" in prompt
    assert "single contiguous substring" in prompt
    assert '"quote_options"' in prompt


def test_claude_binary_resolves_from_current_path(monkeypatch):
    monkeypatch.delenv("STYLIZED_CLAUDE_BIN", raising=False)
    monkeypatch.setattr("stylized_papers.classification.judge.shutil.which", lambda name: "/current/bin/claude")

    assert resolve_claude_bin() == "/current/bin/claude"


def test_invalid_explicit_claude_binary_fails_before_subprocess(monkeypatch):
    monkeypatch.setenv("STYLIZED_CLAUDE_BIN", "/missing/claude")

    with pytest.raises(RuntimeError, match="STYLIZED_CLAUDE_BIN"):
        resolve_claude_bin()


def test_claude_timeout_becomes_transport_failure(monkeypatch):
    monkeypatch.setattr("stylized_papers.classification.judge.resolve_claude_bin", lambda: "/bin/claude")
    monkeypatch.setattr(
        "stylized_papers.classification.judge.subprocess.run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            subprocess.TimeoutExpired("claude", 120)
        ),
    )

    with pytest.raises(RuntimeError, match="timed out"):
        _run_claude("prompt")
