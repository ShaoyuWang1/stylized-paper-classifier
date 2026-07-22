from pathlib import Path
import subprocess

from pypdf import PdfWriter

from stylized_papers.download.pdf_validator import validate_pdf


def test_missing_pdf_is_invalid(tmp_path):
    result = validate_pdf(tmp_path / "missing.pdf")

    assert not result.valid
    assert result.pages == 0
    assert result.reason == "missing"


def test_html_disguised_as_pdf_is_invalid(tmp_path):
    path = tmp_path / "paper.pdf"
    path.write_text("<html><body>Access denied</body></html>")

    result = validate_pdf(path)

    assert not result.valid
    assert result.reason == "invalid_header"


def test_truncated_pdf_is_invalid(tmp_path):
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.7\ntruncated")

    result = validate_pdf(path)

    assert not result.valid
    assert result.reason == "unreadable"


def test_one_page_pdf_is_valid(tmp_path):
    path = tmp_path / "paper.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with path.open("wb") as handle:
        writer.write(handle)

    result = validate_pdf(path)

    assert result.valid
    assert result.pages == 1
    assert result.reason == "ok"


def test_validation_uses_pdfinfo_without_python_pdf_dependency(tmp_path, monkeypatch):
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.7\nplaceholder")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "Pages:           2\n", "")

    monkeypatch.setattr(
        "stylized_papers.download.pdf_validator.subprocess.run", fake_run
    )

    result = validate_pdf(path)

    assert result.valid
    assert result.pages == 2
    assert [command[0] for command in calls] == ["pdfinfo"]
