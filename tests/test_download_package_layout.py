from pathlib import Path

from stylized_papers import cli


def test_unified_cli_exposes_download_command():
    assert "download" in cli.COMMANDS


def test_download_implementation_is_not_scattered_at_repository_root():
    root = Path(__file__).resolve().parents[1]
    assert not (root / "run_journal_download_v2.py").exists()
    assert not (root / "ms_source_v2.py").exists()
    assert not (root / "ms_corpus_v2.py").exists()
    assert not (root / "journal_corpus_v2.py").exists()
    assert not (root / "pdf_locator.py").exists()
    assert not (root / "pdf_validator.py").exists()
    assert not (root / "run_download.py").exists()
