import pytest

from stylized_papers.classification.models import (
    CLASSIFIER_VERSION,
    PARSER_VERSION,
    RUBRIC_VERSION,
    EvidencePacket,
    EvidenceSpan,
    V2Label,
)


def test_evidence_packet_round_trip_preserves_grounding():
    packet = EvidencePacket(
        doi="10.1287/example",
        title="Example",
        abstract="We analyze a two-period model.",
        keywords=["game theory"],
        pdf_path="work/example.pdf",
        page_text={1: "Abstract", 6: "3. Model\nConsider two products."},
        spans=[EvidenceSpan("model", 6, "Consider two products.", "3. Model")],
        headings=[EvidenceSpan("heading", 6, "3. Model", "3. Model")],
        warnings=[],
        input_fingerprint="abc123",
    )

    assert EvidencePacket.from_dict(packet.to_dict()) == packet


def test_v2_has_exactly_four_labels():
    assert {label.value for label in V2Label} == {
        "stylized_core",
        "hybrid",
        "not_stylized",
        "uncertain",
    }


def test_versions_are_nonempty_and_independent():
    assert CLASSIFIER_VERSION
    assert PARSER_VERSION
    assert RUBRIC_VERSION
    assert len({CLASSIFIER_VERSION, PARSER_VERSION, RUBRIC_VERSION}) == 3


def test_span_rejects_nonpositive_page():
    with pytest.raises(ValueError, match="page must be positive"):
        EvidenceSpan("model", 0, "text", "Model")


def test_abstract_evidence_can_have_no_page_number():
    span = EvidenceSpan("abstract", None, "We conduct a field experiment.")

    assert span.page is None
