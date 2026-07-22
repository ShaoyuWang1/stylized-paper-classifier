import json
from pathlib import Path

import pytest
from pypdf import PdfWriter

from stylized_papers.classification.models import FinalDecision, V2Label
from stylized_papers.classification.pipeline import (
    inspect_month,
    reclassify_month,
    resolve_existing_pdf,
    resolve_valid_pdf,
)


def entry(title="A Paper", pdf_path=None):
    return {"doi": "10.1/a", "title": title, "pdf_path": pdf_path}


def test_resolver_prefers_existing_recorded_path(tmp_path):
    recorded = tmp_path / "recorded.pdf"
    recorded.write_bytes(b"pdf")
    root = tmp_path / "project"

    resolved = resolve_existing_pdf(
        entry(pdf_path=str(recorded)), "ms", 2024, 4, root=root
    )

    assert resolved == recorded


def test_resolver_rejects_stale_recorded_path_and_uses_work(tmp_path):
    root = tmp_path
    canonical = root / "work/ms/2024-04/24MS-A Paper.pdf"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(b"pdf")

    resolved = resolve_existing_pdf(
        entry(pdf_path="stale/paper.pdf"), "ms", 2024, 4, root=root
    )

    assert resolved == canonical


def test_resolver_uses_nested_legacy_selected_path(tmp_path):
    canonical = tmp_path / "papers/poms/2024/2024-04/24POMS-A Paper.pdf"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(b"pdf")

    assert resolve_existing_pdf(entry(), "poms", 2024, 4, root=tmp_path) == canonical


def test_resolver_supports_observed_flat_selected_path(tmp_path):
    canonical = tmp_path / "papers/ms/2024-04/24MS-A Paper.pdf"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(b"pdf")

    assert resolve_existing_pdf(entry(), "ms", 2024, 4, root=tmp_path) == canonical


def test_resolver_returns_none_when_candidates_are_missing(tmp_path):
    assert resolve_existing_pdf(entry(), "msom", 2024, 4, root=tmp_path) is None


def test_valid_resolver_rejects_non_pdf_existing_file(tmp_path):
    canonical = tmp_path / "work/ms/2024-04/24MS-A Paper.pdf"
    canonical.parent.mkdir(parents=True)
    canonical.write_text("EBSCO access denied")

    assert resolve_existing_pdf(entry(), "ms", 2024, 4, root=tmp_path) == canonical
    assert resolve_valid_pdf(entry(), "ms", 2024, 4, root=tmp_path) is None


def test_valid_resolver_skips_invalid_recorded_path_for_valid_canonical_pdf(tmp_path):
    recorded = tmp_path / "recorded.pdf"
    recorded.write_text("EBSCO access denied")
    canonical = tmp_path / "work/ms/2024-04/24MS-A Paper.pdf"
    canonical.parent.mkdir(parents=True)
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with canonical.open("wb") as handle:
        writer.write(handle)

    resolved = resolve_valid_pdf(
        entry(pdf_path=str(recorded)), "ms", 2024, 4, root=tmp_path
    )

    assert resolved == canonical


def test_reclassification_preserves_legacy_and_writes_versioned_counts(tmp_path):
    legacy = tmp_path / "results/ms/2024-04.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(
        json.dumps(
            {
                "journal": "Management Science",
                "journal_abbr": "MS",
                "year": 2024,
                "month": 4,
                "all": [
                    {"doi": "10.1/a", "title": "A", "abstract": "model"},
                    {"doi": "10.1/b", "title": "B", "abstract": "data"},
                ],
            }
        ),
        encoding="utf-8",
    )
    original = legacy.read_bytes()
    output = tmp_path / "results_v2/v2/ms/2024-04.json"

    def fake_classifier(packet, signals):
        del signals
        if packet.doi.endswith("b"):
            raise RuntimeError("judge unavailable")
        return FinalDecision(
            label=V2Label.STYLIZED_CORE,
            reason="Supported analytical model.",
            judge_a=None,
            judge_b=None,
            adjudication=None,
            evidence_valid=True,
            abstained=False,
        )

    result = reclassify_month(
        legacy,
        output,
        classifier=fake_classifier,
        root=tmp_path,
    )

    assert legacy.read_bytes() == original
    assert result["counts"] == {
        "stylized_core": 1,
        "hybrid": 0,
        "not_stylized": 0,
        "uncertain": 1,
    }
    assert result["schema_version"]
    assert result["classifier_version"]
    assert result["parser_version"]
    assert result["rubric_version"]
    assert result["judge_config"]
    assert result["all"][1]["label"] == "uncertain"
    assert result["all"][1]["error"] == "judge unavailable"
    assert json.loads(output.read_text())["counts"] == result["counts"]
    assert not Path(str(output) + ".tmp").exists()


def test_reclassification_refuses_existing_output_without_resume(tmp_path):
    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps(
            {"journal_abbr": "MS", "year": 2024, "month": 4, "all": []}
        )
    )
    output = tmp_path / "v2.json"
    output.write_text("{}")

    with pytest.raises(FileExistsError, match="already exists"):
        reclassify_month(legacy, output, classifier=lambda packet, signals: None)


def test_month_inspection_is_read_only_and_estimates_calls(tmp_path):
    legacy = tmp_path / "results/ms/2024-04.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(
        json.dumps(
            {
                "journal_abbr": "MS",
                "year": 2024,
                "month": 4,
                "all": [entry("A Paper"), entry("Missing", pdf_path="stale.pdf")],
            }
        )
    )
    pdf = tmp_path / "work/ms/2024-04/24MS-A Paper.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"pdf")

    report = inspect_month(legacy, root=tmp_path, limit=2)

    assert report == {
        "total": 2,
        "selected": 2,
        "existing_pdf": 1,
        "missing_pdf": 1,
        "estimated_judge_calls_min": 4,
        "estimated_judge_calls_max": 6,
    }
    assert not (tmp_path / "results_v2").exists()
