import json

import pytest

from stylized_papers.classification.batch_judge import BATCH_RESPONSE_SCHEMA, judge_batch
from stylized_papers.classification.models import EvidencePacket, EvidenceSpan, V2Label


QUOTE = "A platform chooses price before a seller chooses quality."


def packet(doi):
    return EvidencePacket(
        doi=doi,
        title=f"Paper {doi}",
        abstract="We study a platform and seller.",
        keywords=["game theory"],
        pdf_path=f"{doi}.pdf",
        page_text={6: f"3. Model\n{QUOTE}"},
        spans=[EvidenceSpan("model", 6, QUOTE, "3. Model")],
        headings=[EvidenceSpan("model", 6, "3. Model", "3. Model")],
        warnings=[],
        input_fingerprint=f"fp-{doi}",
    )


def decision(label, quote_id="q3"):
    return {
        "primary_contribution": "analytical_model",
        "has_substantive_analytical_model": True,
        "actors": ["platform", "seller"],
        "decisions": ["price", "quality"],
        "analytical_tools": ["backward induction"],
        "empirical_role": "none",
        "technical_method_is_contribution": False,
        "label": label,
        "supporting_evidence": [{"quote_id": quote_id}],
        "opposing_evidence": [],
        "missing_evidence": [],
        "rationale": "Evidence-grounded decision.",
    }


def response(labels, *, bad_quote_for=None, quote_ids=None):
    quote_ids = quote_ids or {}
    return json.dumps(
        {
            "decisions": [
                {
                    "doi": doi,
                    "decision": decision(
                        label,
                        quote_id=(
                            "missing"
                            if doi == bad_quote_for
                            else quote_ids.get(doi, "q3")
                        ),
                    ),
                }
                for doi, label in labels
            ]
        }
    )


def test_judges_are_separate_calls_and_judge_b_order_is_reversed():
    calls = []

    def transport(prompt, role):
        calls.append((role, prompt))
        labels = [("d1", "stylized_core"), ("d2", "stylized_core")]
        if role == "judge_b":
            labels.reverse()
        return response(labels)

    results = judge_batch([(packet("d1"), []), (packet("d2"), [])], transport)

    assert list(results) == ["d1", "d2"]
    assert [role for role, _ in calls] == ["judge_a", "judge_b"]
    assert calls[0][1].index('"doi": "d1"') < calls[0][1].index('"doi": "d2"')
    assert calls[1][1].index('"doi": "d2"') < calls[1][1].index('"doi": "d1"')


def test_agreement_skips_adjudication_and_preserves_labels():
    def transport(prompt, role):
        assert role in {"judge_a", "judge_b"}
        labels = [("d1", "stylized_core"), ("d2", "not_stylized")]
        if role == "judge_b":
            labels.reverse()
        return response(labels)

    results = judge_batch([(packet("d1"), []), (packet("d2"), [])], transport)

    assert results["d1"].label is V2Label.STYLIZED_CORE
    assert results["d2"].label is V2Label.NOT_STYLIZED
    assert all(result.adjudication is None for result in results.values())


def test_disagreement_is_adjudicated_in_a_separate_batch():
    roles = []

    def transport(prompt, role):
        roles.append(role)
        if role == "judge_a":
            return response([("d1", "stylized_core"), ("d2", "not_stylized")])
        if role == "judge_b":
            return response([("d2", "not_stylized"), ("d1", "hybrid")])
        return response([("d1", "hybrid")])

    results = judge_batch([(packet("d1"), []), (packet("d2"), [])], transport)

    assert roles == ["judge_a", "judge_b", "adjudicator"]
    assert results["d1"].label is V2Label.HYBRID
    assert results["d1"].adjudication is not None
    assert results["d2"].label is V2Label.NOT_STYLIZED


def test_invalid_evidence_abstains_only_that_row():
    def transport(prompt, role):
        labels = [("d1", "stylized_core"), ("d2", "stylized_core")]
        if role == "judge_b":
            labels.reverse()
        if role == "adjudicator":
            labels = [("d1", "stylized_core")]
        labels = [
            (doi, label)
            for doi, label in labels
            if f'"doi": "{doi}"' in prompt
        ]
        return response(labels, bad_quote_for="d1")

    results = judge_batch([(packet("d1"), []), (packet("d2"), [])], transport)

    assert results["d1"].label is V2Label.UNCERTAIN
    assert results["d1"].abstained
    assert results["d2"].label is V2Label.STYLIZED_CORE


def test_malformed_multirow_response_splits_until_each_doi_is_recovered():
    calls = []

    def transport(prompt, role):
        calls.append((role, prompt))
        contains_both = '"doi": "d1"' in prompt and '"doi": "d2"' in prompt
        if role == "judge_a" and contains_both:
            return "not json"
        labels = []
        for doi in ("d1", "d2"):
            if f'"doi": "{doi}"' in prompt:
                labels.append((doi, "stylized_core"))
        if role == "judge_b":
            labels.reverse()
        return response(labels)

    results = judge_batch([(packet("d1"), []), (packet("d2"), [])], transport)

    assert set(results) == {"d1", "d2"}
    assert all(result.label is V2Label.STYLIZED_CORE for result in results.values())
    assert sum(role == "judge_a" for role, _ in calls) == 3


def test_transport_failure_propagates_without_recursive_split():
    calls = []
    failure = RuntimeError("provider stopped")

    def transport(prompt, role):
        calls.append((role, prompt))
        raise failure

    with pytest.raises(RuntimeError, match="provider stopped") as caught:
        judge_batch([(packet("d1"), []), (packet("d2"), [])], transport)

    assert caught.value is failure
    assert [role for role, _ in calls] == ["judge_a"]


def test_structured_output_schema_uses_program_resolved_quote_ids():
    decision_schema = BATCH_RESPONSE_SCHEMA["properties"]["decisions"]["items"][
        "properties"
    ]["decision"]
    span_schema = decision_schema["properties"]["supporting_evidence"]["items"]

    assert span_schema["required"] == ["quote_id"]
    assert set(span_schema["properties"]) == {"quote_id"}
    assert span_schema["additionalProperties"] is False


def test_adjudicator_receives_specific_positive_model_evidence_feedback():
    adjudicator_prompts = []

    def transport(prompt, role):
        if role == "judge_a":
            return response([("d1", "stylized_core")])
        if role == "judge_b":
            return response(
                [("d1", "stylized_core")], quote_ids={"d1": "q0"}
            )
        adjudicator_prompts.append(prompt)
        return response([("d1", "stylized_core")])

    result = judge_batch([(packet("d1"), [])], transport)["d1"]

    assert result.label is V2Label.STYLIZED_CORE
    assert "positive label requires a page-grounded model quote_id" in adjudicator_prompts[0]
