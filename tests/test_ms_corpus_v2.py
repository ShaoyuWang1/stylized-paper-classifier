import io
import json
from datetime import date

from pypdf import PdfWriter

from stylized_papers.download.ms_corpus_v2 import (
    MonthSource,
    deduplicate_sources,
    download_missing_pdfs,
    ensure_metadata,
    iter_months,
    pdf_output_path,
)
from stylized_papers.download.ms_source_v2 import DownloadOutcome
from stylized_papers.download.pdf_validator import validate_pdf


def valid_pdf_bytes():
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def test_month_enumeration_honors_partial_boundary_months():
    assert list(iter_months(date(2025, 11, 20), date(2026, 2, 3))) == [
        (2025, 11),
        (2025, 12),
        (2026, 1),
        (2026, 2),
    ]


def test_duplicate_doi_is_kept_only_in_earliest_month(tmp_path):
    first = source(
        tmp_path,
        [{"doi": "10.1/same", "title": "Earlier", "abstract": ""}],
        year=2025,
        month=12,
    )
    second = source(
        tmp_path,
        [
            {"doi": "10.1/same", "title": "Later", "abstract": ""},
            {"doi": "10.1/new", "title": "New", "abstract": ""},
        ],
        year=2026,
        month=1,
    )

    deduplicated = deduplicate_sources([first, second])

    assert [entry["doi"] for entry in deduplicated[0].entries] == ["10.1/same"]
    assert [entry["doi"] for entry in deduplicated[1].entries] == ["10.1/new"]


def test_metadata_preserves_legacy_file_and_creates_only_missing_month(tmp_path):
    existing = tmp_path / "results/ms/2026-01.json"
    existing.parent.mkdir(parents=True)
    original = {
        "journal_abbr": "MS",
        "year": 2026,
        "month": 1,
        "all": [{"doi": "10.1/existing", "title": "Existing"}],
    }
    existing.write_text(json.dumps(original))
    calls = []

    def fetcher(year, month, issn):
        calls.append((year, month, issn))
        return [{"doi": "10.1/new", "title": "New", "abstract": ""}]

    sources = ensure_metadata(
        date(2026, 1, 1), date(2026, 2, 28), tmp_path, fetcher=fetcher
    )

    assert existing.read_text() == json.dumps(original)
    assert calls == [(2026, 2, "0025-1909")]
    assert [source.path for source in sources] == [
        existing,
        tmp_path / "metadata_v2/ms/2026-02.json",
    ]
    created = json.loads(sources[1].path.read_text())
    assert created["all"][0]["doi"] == "10.1/new"
    assert not (tmp_path / "metadata_v2/ms/2026-02.json.tmp").exists()


class FakeSession:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.calls = []

    def download(self, entry, output_path):
        self.calls.append((entry["doi"], output_path))
        outcome = next(self.outcomes)
        if outcome.success:
            output_path.write_bytes(valid_pdf_bytes())
        else:
            output_path.write_text("download error")
        return outcome


def ok():
    return DownloadOutcome(True, "downloaded", False)


def transient(reason="download_timeout"):
    return DownloadOutcome(False, reason, True)


def deterministic(reason="ebsco_exact_not_found"):
    return DownloadOutcome(False, reason, False)


class SessionFactory:
    def __init__(self, outcomes):
        self.created = 0
        self.session = FakeSession(outcomes)

    def __call__(self):
        factory = self

        class Context:
            def __enter__(self):
                factory.created += 1
                return factory.session

            def __exit__(self, exc_type, exc, traceback):
                return False

        return Context()


def source(tmp_path, entries, year=2026, month=1):
    path = tmp_path / f"metadata-{year}-{month:02d}.json"
    path.write_text("{}")
    return MonthSource(year=year, month=month, path=path, entries=entries)


def test_ms_output_path_is_doi_unique_when_titles_match(tmp_path):
    first = {"doi": "10.1287/mnsc.2018.3052", "title": "Same Title"}
    second = {"doi": "10.1287/mnsc.2018.3086", "title": "Same Title"}

    first_path = pdf_output_path(first, 2020, 6, tmp_path)
    second_path = pdf_output_path(second, 2020, 6, tmp_path)

    assert first_path != second_path
    assert first_path.name.startswith("20MS-Same Title--")
    assert second_path.name.startswith("20MS-Same Title--")


def test_invalid_existing_pdf_is_redownloaded_and_replaced_atomically(tmp_path):
    entry = {"doi": "10.1/a", "title": "A", "abstract": ""}
    output = pdf_output_path(entry, 2026, 1, tmp_path)
    output.parent.mkdir(parents=True)
    output.write_text("<html>access denied</html>")
    factory = SessionFactory([ok()])

    summary = download_missing_pdfs(
        [source(tmp_path, [entry])], tmp_path, session_factory=factory
    )

    assert factory.created == 1
    assert summary.downloaded == 1
    assert summary.failed == []
    assert validate_pdf(output).valid
    assert not output.with_suffix(".pdf.download").exists()


def test_all_missing_papers_share_one_session_and_retry_only_transient_failure(tmp_path):
    entries = [
        {"doi": "10.1/a", "title": "A", "abstract": ""},
        {"doi": "10.1/b", "title": "B", "abstract": ""},
    ]
    factory = SessionFactory([transient(), ok(), ok()])

    summary = download_missing_pdfs(
        [source(tmp_path, entries)],
        tmp_path,
        session_factory=factory,
        max_attempts=2,
    )

    assert factory.created == 1
    assert summary.downloaded == 2
    assert summary.failed == []
    assert [doi for doi, _ in factory.session.calls] == ["10.1/a", "10.1/a", "10.1/b"]


def test_permanent_download_failure_is_reported_not_counted_as_existing(tmp_path):
    entry = {"doi": "10.1/a", "title": "A", "abstract": ""}
    factory = SessionFactory([deterministic()])

    summary = download_missing_pdfs(
        [source(tmp_path, [entry])],
        tmp_path,
        session_factory=factory,
        max_attempts=2,
    )

    assert summary.total == 1
    assert summary.valid_existing == 0
    assert summary.downloaded == 0
    assert summary.failed == [
        {
            "doi": "10.1/a",
            "title": "A",
            "year": 2026,
            "month": 1,
            "reason": "ebsco_exact_not_found",
            "transient": False,
            "attempts": 1,
        }
    ]
    assert [doi for doi, _ in factory.session.calls] == ["10.1/a"]
    assert not pdf_output_path(entry, 2026, 1, tmp_path).with_suffix(
        ".pdf.download"
    ).exists()


def test_unambiguous_front_matter_is_removed_before_download(tmp_path):
    raw = source(
        tmp_path,
        [
            {"doi": "10.1/reviewers", "title": "2014 Reviewers and Guest Associate Editors"},
            {"doi": "10.1/guest-editors", "title": "2025 Reviewers and Guest Editors"},
            {"doi": "10.1/editors", "title": "2023 Reviewers and Editors"},
            {
                "doi": "10.1/acknowledgment",
                "title": "Acknowledgment to Editors and Reviewers (2021)",
            },
            {
                "doi": "10.1/acknowledgments",
                "title": "Acknowledgments to Editors and Reviewers (2024)",
            },
            {"doi": "10.1/insights", "title": "Management Insights"},
            {
                "doi": "10.1/research-insights",
                "title": "Research and Management Insights",
            },
            {"doi": "10.1/from-editor", "title": "From the Editor—January 2023"},
            {
                "doi": "10.1/call-for-papers",
                "title": "Call for Papers—Management Science Special Issue on AI",
            },
            {
                "doi": "10.1/service-awards",
                "title": "2024 <i>Management Science</i> Service Awards",
            },
            {
                "doi": "10.1/in-memoriam",
                "title": "In Memoriam: A Former Editor-in-Chief",
            },
            {"doi": "10.1/paper", "title": "A Research Paper"},
            {
                "doi": "10.1/editorial-reviews",
                "title": "The Value of Editorial Reviews for a Content Platform",
            },
        ],
    )

    deduplicated = deduplicate_sources([raw])

    assert [entry["doi"] for entry in deduplicated[0].entries] == [
        "10.1/paper",
        "10.1/editorial-reviews",
    ]


def test_deterministic_failure_checkpoint_survives_resume_without_new_session(tmp_path):
    entry = {"doi": "10.1/missing", "title": "Missing", "abstract": ""}
    checkpoint = tmp_path / "status/download_failures.json"
    first_factory = SessionFactory([deterministic()])

    first = download_missing_pdfs(
        [source(tmp_path, [entry])],
        tmp_path,
        session_factory=first_factory,
        failure_checkpoint=checkpoint,
    )

    saved = json.loads(checkpoint.read_text())
    assert saved["failed"] == first.failed

    second_factory = SessionFactory([])
    second = download_missing_pdfs(
        [source(tmp_path, [entry])],
        tmp_path,
        session_factory=second_factory,
        failure_checkpoint=checkpoint,
    )

    assert second_factory.created == 0
    assert second.failed == first.failed


def test_unknown_nontransient_checkpoint_reason_is_retried(tmp_path):
    entry = {"doi": "10.1/legacy", "title": "Legacy", "abstract": ""}
    checkpoint = tmp_path / "status/download_failures.json"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(
        json.dumps(
            {
                "failed": [
                    {
                        "doi": entry["doi"],
                        "title": entry["title"],
                        "year": 2026,
                        "month": 1,
                        "reason": "legacy_unknown_failure",
                        "transient": False,
                        "attempts": 1,
                    }
                ]
            }
        )
    )
    factory = SessionFactory([ok()])

    summary = download_missing_pdfs(
        [source(tmp_path, [entry])],
        tmp_path,
        session_factory=factory,
        failure_checkpoint=checkpoint,
    )

    assert factory.created == 1
    assert summary.downloaded == 1
    assert summary.failed == []


def test_bounded_repair_rejection_checkpoint_is_terminal(tmp_path):
    entry = {"doi": "10.1/rejected", "title": "Rejected Candidate"}
    checkpoint = tmp_path / "status/download_failures.json"
    checkpoint.parent.mkdir(parents=True)
    tombstone = {
        "doi": entry["doi"],
        "title": entry["title"],
        "year": 2026,
        "month": 1,
        "reason": "bounded_repair_candidate_rejected",
        "transient": False,
        "attempts": 1,
        "route": "paper-dl",
        "phase": "bounded-repair",
        "updated_at": "2026-07-15T00:00:00+00:00",
    }
    checkpoint.write_text(json.dumps({"failed": [tombstone]}))
    factory = SessionFactory([])

    summary = download_missing_pdfs(
        [source(tmp_path, [entry])],
        tmp_path,
        session_factory=factory,
        failure_checkpoint=checkpoint,
    )

    assert factory.created == 0
    assert summary.downloaded == 0
    assert summary.failed == [tombstone]
