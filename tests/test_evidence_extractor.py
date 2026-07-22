from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfWriter

import stylized_papers.classification.evidence as evidence_extractor
from stylized_papers.classification.evidence import detect_heading, extract_evidence


BESTSELLERS = Path(
    "work/msom/2026-02/"
    "26MSOM-The Economics of Bestsellers Consumer Search, Sales Ranking,.pdf"
)
NUDGING = Path(
    "work/ms/2022-06/"
    "22MS-Nudging Drivers to Safety Evidence from a Field Experiment.pdf"
)
DEX_MODEL = Path(
    "papers/ms/2025-02/"
    "25MS-An Economic Model of a Decentralized Exchange with Concentra.pdf"
)
IT_BANKING = Path(
    "papers/ms/2026-03/"
    "26MS-Information Technology in Banking and Entrepreneurship.pdf"
)
WAITING_TO_GIVE = Path(
    "work/ms/2017-11/"
    "17MS-Waiting To Give Stated and Revealed Preferences.pdf"
)


def test_detect_heading_accepts_real_model_headings():
    assert detect_heading("3. Model") == ("model", "3. Model")
    assert detect_heading("3.1 The Products") == ("model", "3.1 The Products")
    assert detect_heading("THEORETICAL FRAMEWORK") == (
        "model",
        "THEORETICAL FRAMEWORK",
    )
    assert detect_heading("4. Model Solution") == ("model", "4. Model Solution")
    assert detect_heading("3. Hypothesis Development") == (
        "model",
        "3. Hypothesis Development",
    )
    assert detect_heading("2.4.1. ConceptualFramework. Wemodelthedecision") == (
        "model",
        "2.4.1. ConceptualFramework",
    )


def test_detect_heading_rejects_incidental_model_mentions():
    assert detect_heading("Our model and analysis lead to three insights.") is None
    assert detect_heading("We review a learning framework from prior work.") is None
    assert (
        detect_heading("The first column is our base model and has been estimated.")
        is None
    )


def test_detect_heading_distinguishes_empirical_sections():
    assert detect_heading("5. The Field Experiment") == (
        "empirical",
        "5. The Field Experiment",
    )
    assert detect_heading("4. Empirical Analysis") == (
        "empirical",
        "4. Empirical Analysis",
    )


def test_detect_heading_identifies_introduction_and_conclusion():
    assert detect_heading("1. Introduction") == (
        "introduction",
        "1. Introduction",
    )
    assert detect_heading("8. Conclusions") == (
        "conclusion",
        "8. Conclusions",
    )


def test_bestsellers_extracts_page_six_model():
    packet = extract_evidence(
        BESTSELLERS,
        "10.1287/msom.2023.0583",
        "The Economics of Bestsellers",
        "We analyze a two-period Bayesian learning model.",
        ["sequential search", "social learning"],
    )

    model = [span for span in packet.spans if span.kind == "model"]
    assert model
    assert model[0].page == 6
    assert "Consider two new products" in model[0].text


def test_nudging_does_not_extract_related_literature_as_model():
    packet = extract_evidence(
        NUDGING,
        "10.1287/mnsc.2021.4063",
        "Nudging Drivers to Safety",
        "We conduct a field experiment.",
        ["field experiments", "empirical operations management"],
    )

    assert not [span for span in packet.spans if span.kind == "model"]
    empirical = [span for span in packet.spans if span.kind == "empirical"]
    assert empirical and empirical[0].page == 5


def test_every_page_grounded_span_contains_only_its_declared_page():
    packet = extract_evidence(
        NUDGING,
        "10.1287/mnsc.2021.4063",
        "Nudging Drivers to Safety",
        "We conduct a field experiment.",
        ["field experiments"],
    )

    for span in packet.spans:
        assert span.text in packet.page_text[span.page]


def test_model_solution_heading_recovers_dex_analytical_section():
    packet = extract_evidence(
        DEX_MODEL,
        "10.1287/mnsc.2024.04510",
        "An Economic Model of a Decentralized Exchange",
        "We develop an economic model.",
        [],
    )

    model_spans = [span for span in packet.spans if span.kind == "model"]
    assert model_spans
    assert model_spans[0].page == 7
    assert model_spans[0].heading == "4. Model Solution"


def test_hypothesis_development_recovers_banking_model():
    packet = extract_evidence(
        IT_BANKING,
        "10.1287/mnsc.2023.02555",
        "Information Technology in Banking and Entrepreneurship",
        "Guided by a parsimonious model.",
        [],
    )

    model_spans = [span for span in packet.spans if span.kind == "model"]
    assert model_spans
    assert model_spans[0].page == 5
    assert any("The agents in the economy are banks and firms" in span.text for span in model_spans)


def test_compact_conceptual_framework_recovers_donor_model():
    packet = extract_evidence(
        WAITING_TO_GIVE,
        "10.1287/mnsc.2016.2504",
        "Waiting To Give",
        "We estimate waiting-time effects.",
        [],
    )

    model_spans = [span for span in packet.spans if span.kind == "model"]
    assert model_spans
    assert model_spans[0].page == 8
    assert any("Wemodelthedecision" in span.text for span in model_spans)


def test_missing_pdf_is_warning_not_negative_evidence(tmp_path):
    missing = tmp_path / "missing.pdf"
    packet = extract_evidence(missing, "doi", "title", "abstract", [])
    changed = extract_evidence(
        missing,
        "doi",
        "title",
        "changed abstract",
        [],
    )

    assert packet.spans == []
    assert packet.page_text == {}
    assert packet.warnings == ["pdf_missing"]
    assert len(packet.input_fingerprint) == 64
    assert packet.input_fingerprint != changed.input_fingerprint


def test_html_saved_as_pdf_is_extraction_failure_not_batch_crash(tmp_path):
    corrupt = tmp_path / "not-really.pdf"
    corrupt.write_text("<!DOCTYPE html><title>Download page</title>")

    packet = extract_evidence(corrupt, "doi", "title", "abstract", [])

    assert packet.page_text == {}
    assert packet.spans == []
    assert packet.headings == []
    assert packet.warnings == ["pdf_parse_failed:PdfminerException"]
    assert len(packet.input_fingerprint) == 64


def test_missing_mediabox_and_close_error_are_extraction_failure(
    tmp_path,
    monkeypatch,
):
    malformed = tmp_path / "missing-mediabox.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    del page["/MediaBox"]
    with malformed.open("wb") as handle:
        writer.write(handle)
    opened = []
    original_open = evidence_extractor.pdfplumber.open

    def tracking_open(path):
        pdf = original_open(path)
        opened.append(pdf)
        return pdf

    monkeypatch.setattr(evidence_extractor.pdfplumber, "open", tracking_open)

    packet = extract_evidence(malformed, "doi", "title", "abstract", [])

    assert packet.page_text == {}
    assert packet.spans == []
    assert packet.headings == []
    assert packet.warnings == ["pdf_parse_failed:TypeError"]
    assert len(packet.input_fingerprint) == 64
    assert opened[0].stream.closed


def test_close_failure_does_not_mask_primary_parse_error(tmp_path, monkeypatch):
    malformed = tmp_path / "malformed.pdf"
    malformed.write_bytes(b"%PDF-1.4\nself-contained test fixture")
    owned_stream = BytesIO(b"owned pdf stream")

    class BrokenPdf:
        stream = owned_stream
        stream_is_external = False

        @property
        def pages(self):
            raise TypeError("primary malformed-page error")

        def close(self):
            raise RuntimeError("secondary close error")

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    monkeypatch.setattr(
        "stylized_papers.classification.evidence.pdfplumber.open",
        lambda _path: BrokenPdf(),
    )

    packet = extract_evidence(malformed, "doi", "title", "abstract", [])

    assert packet.warnings == ["pdf_parse_failed:TypeError"]
    assert owned_stream.closed


@pytest.mark.parametrize("mutation", ["replace", "unlink"])
def test_fingerprint_stays_with_open_pdf_when_path_changes(
    tmp_path,
    monkeypatch,
    mutation,
):
    target = tmp_path / "paper.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.add_metadata({"/Title": "original"})
    with target.open("wb") as handle:
        writer.write(handle)
    original_bytes = target.read_bytes()
    replacement = tmp_path / "replacement.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.add_metadata({"/Title": "replacement"})
    with replacement.open("wb") as handle:
        writer.write(handle)
    assert replacement.read_bytes() != original_bytes

    digest = evidence_extractor._metadata_digest(
        "doi",
        "title",
        "abstract",
        [],
    )
    digest.update(original_bytes)
    expected_fingerprint = digest.hexdigest()
    original_open = evidence_extractor.pdfplumber.open

    def racing_open(source):
        pdf = original_open(source)
        if mutation == "replace":
            replacement.replace(target)
        else:
            target.unlink()
        return pdf

    monkeypatch.setattr(evidence_extractor.pdfplumber, "open", racing_open)

    packet = extract_evidence(target, "doi", "title", "abstract", [])

    assert packet.input_fingerprint == expected_fingerprint
    assert packet.warnings == ["page_1_empty"]
