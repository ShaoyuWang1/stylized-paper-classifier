import io
import json
import re
import sys
import types
from dataclasses import FrozenInstanceError
from datetime import date, datetime
from pathlib import Path

import pytest
from pypdf import PdfWriter
from downloader.sources.sage import SageDownloadResult

import stylized_papers.download.journal_corpus_v2 as journal_corpus_v2
import stylized_papers.download.pdf_locator as pdf_locator
from stylized_papers.download.journal_corpus_v2 import (
    JournalConfig,
    ensure_journal_metadata,
    get_journal_config,
    inventory_journal_sources,
    journal_pdf_output_path,
    route_for_phase,
)
from stylized_papers.download.ms_corpus_v2 import MonthSource
from stylized_papers.download.ms_source_v2 import (
    DownloadOutcome,
    MSOM_IDENTITY,
    POMS_IDENTITY,
)
from stylized_papers.download.pdf_locator import candidate_pdf_paths, resolve_valid_pdf
from stylized_papers.download.pdf_validator import validate_pdf


def valid_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


class FakeDownloadSession:
    def __init__(self, outcomes, *, success_payload=None):
        self._outcomes = iter(outcomes)
        self.success_payload = success_payload or valid_pdf_bytes()
        self.calls = []

    def download(self, entry, output_path):
        self.calls.append((entry["doi"], output_path))
        outcome = next(self._outcomes)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if outcome.success:
            output_path.write_bytes(self.success_payload)
        else:
            output_path.write_bytes(b"partial download")
        return outcome


class FakeSessionFactory:
    def __init__(self, outcomes, *, success_payload=None):
        self.created = 0
        self.entered = 0
        self.exited = 0
        self.session = FakeDownloadSession(
            outcomes, success_payload=success_payload
        )

    def __call__(self):
        self.created += 1
        factory = self

        class Context:
            def __enter__(self):
                factory.entered += 1
                return factory.session

            def __exit__(self, exc_type, exc, traceback):
                factory.exited += 1
                return False

        return Context()


def ok():
    return DownloadOutcome(True, "downloaded", False)


def transient(reason="download_timeout"):
    return DownloadOutcome(False, reason, True)


def deterministic(reason="ebsco_exact_not_found"):
    return DownloadOutcome(False, reason, False)


def source(tmp_path, entries, *, journal="msom", year=2026, month=1):
    path = tmp_path / f"metadata_v2/{journal}/{year:04d}-{month:02d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}", encoding="utf-8")
    return MonthSource(year, month, path, entries)


def failure_row(
    entry,
    *,
    route,
    phase,
    year=2026,
    month=1,
    reason="ebsco_exact_not_found",
    transient=False,
    attempts=1,
):
    return {
        "doi": entry.get("doi"),
        "title": entry.get("title"),
        "year": year,
        "month": month,
        "route": route,
        "phase": phase,
        "reason": reason,
        "transient": transient,
        "attempts": attempts,
        "updated_at": "2026-07-15T00:00:00+00:00",
    }


def write_ledger(path, journal, failed, attempt_history=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": "download-v2.0.0",
                "journal": journal,
                "failed": failed,
                "attempt_history": attempt_history or [],
            }
        ),
        encoding="utf-8",
    )


def assert_current_failure_schema(row):
    assert {
        "doi",
        "title",
        "year",
        "month",
        "route",
        "phase",
        "reason",
        "transient",
        "attempts",
        "updated_at",
    } <= row.keys()
    datetime.fromisoformat(row["updated_at"].replace("Z", "+00:00"))


def test_configs_define_exact_msom_and_poms_identities_and_routes():
    msom = get_journal_config("MSOM")
    poms = get_journal_config("poms")

    assert msom == JournalConfig(
        "msom",
        "Manufacturing & Service Operations Management",
        "MSOM",
        "1523-4614",
        MSOM_IDENTITY,
        "ebsco",
    )
    assert poms == JournalConfig(
        "poms",
        "Production and Operations Management",
        "POMS",
        "1059-1478",
        POMS_IDENTITY,
        "sage",
        "ebsco",
    )
    assert route_for_phase(msom, "primary") == "ebsco"
    assert route_for_phase(poms, "primary") == "sage"
    assert route_for_phase(poms, "ebsco-fallback") == "ebsco"
    with pytest.raises(FrozenInstanceError):
        msom.key = "changed"
    with pytest.raises(ValueError, match="unsupported journal"):
        get_journal_config("ms")


def test_invalid_phase_is_rejected_before_any_download():
    msom = get_journal_config("msom")
    poms = get_journal_config("poms")

    with pytest.raises(
        ValueError, match="unsupported phase 'ebsco-fallback' for msom"
    ):
        route_for_phase(msom, "ebsco-fallback")
    with pytest.raises(ValueError, match="unsupported phase 'other' for poms"):
        route_for_phase(poms, "other")


def test_metadata_reuses_readable_legacy_and_fetches_only_missing_month_to_v2(
    tmp_path,
):
    config = get_journal_config("msom")
    legacy = tmp_path / "results/msom/2026-01.json"
    legacy.parent.mkdir(parents=True)
    legacy_bytes = (
        b'{\n  "journal_abbr": "MSOM",\n  "all": '
        b'[{"doi":"10.1/existing","title":"Existing"}]\n}\n'
    )
    legacy.write_bytes(legacy_bytes)
    calls = []

    def fetcher(year, month, issn):
        calls.append((year, month, issn))
        return [{"doi": "10.1/new", "title": "New", "abstract": ""}]

    sources = ensure_journal_metadata(
        config,
        date(2026, 1, 1),
        date(2026, 2, 28),
        tmp_path,
        fetcher=fetcher,
    )

    generated = tmp_path / "metadata_v2/msom/2026-02.json"
    assert legacy.read_bytes() == legacy_bytes
    assert calls == [(2026, 2, "1523-4614")]
    assert [source.path for source in sources] == [legacy, generated]
    assert json.loads(generated.read_text(encoding="utf-8")) == {
        "schema_version": "metadata-v2.0.0",
        "journal": "Manufacturing & Service Operations Management",
        "journal_abbr": "MSOM",
        "issn": "1523-4614",
        "year": 2026,
        "month": 2,
        "all": [{"doi": "10.1/new", "title": "New", "abstract": ""}],
    }
    assert not (tmp_path / "results/msom/2026-02.json").exists()
    assert not generated.with_suffix(".json.tmp").exists()


def test_unreadable_legacy_falls_back_to_readable_v2_or_fetch_without_overwrite(
    tmp_path,
):
    config = get_journal_config("poms")
    invalid_json = tmp_path / "results/poms/2026-01.json"
    invalid_shape = tmp_path / "results/poms/2026-02.json"
    readable_generated = tmp_path / "metadata_v2/poms/2026-01.json"
    invalid_json.parent.mkdir(parents=True)
    readable_generated.parent.mkdir(parents=True)
    invalid_json_bytes = b"{not-json\n"
    invalid_shape_bytes = b'{"all": {"doi": "not-a-list"}}\n'
    invalid_json.write_bytes(invalid_json_bytes)
    invalid_shape.write_bytes(invalid_shape_bytes)
    readable_generated.write_text(
        json.dumps(
            {
                "all": [
                    {"doi": "10.1/generated", "title": "Generated Existing"}
                ]
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fetcher(year, month, issn):
        calls.append((year, month, issn))
        return [{"doi": "10.1/fetched", "title": "Fetched"}]

    sources = ensure_journal_metadata(
        config,
        date(2026, 1, 1),
        date(2026, 2, 28),
        tmp_path,
        fetcher=fetcher,
    )

    generated_fetched = tmp_path / "metadata_v2/poms/2026-02.json"
    assert [source.path for source in sources] == [
        readable_generated,
        generated_fetched,
    ]
    assert calls == [(2026, 2, "1059-1478")]
    assert invalid_json.read_bytes() == invalid_json_bytes
    assert invalid_shape.read_bytes() == invalid_shape_bytes
    assert json.loads(generated_fetched.read_text(encoding="utf-8"))["all"] == [
        {"doi": "10.1/fetched", "title": "Fetched"}
    ]


def test_malformed_generated_metadata_raises_without_overwrite(tmp_path):
    config = get_journal_config("poms")
    generated = tmp_path / "metadata_v2/poms/2026-01.json"
    generated.parent.mkdir(parents=True)
    original = b'{"all": "not-a-list"}\n'
    generated.write_bytes(original)
    calls = []

    with pytest.raises(ValueError, match="malformed generated metadata"):
        ensure_journal_metadata(
            config,
            date(2026, 1, 1),
            date(2026, 1, 31),
            tmp_path,
            fetcher=lambda *args: calls.append(args),
        )

    assert calls == []
    assert generated.read_bytes() == original
    assert not generated.with_suffix(".json.tmp").exists()


def test_metadata_filters_front_matter_and_deduplicates_doi_chronologically(
    tmp_path,
):
    config = get_journal_config("msom")
    entries_by_month = {
        1: [
            {"doi": "10.1/front", "title": "Management Insights"},
            {"doi": "10.1/SAME", "title": "Earlier"},
        ],
        2: [
            {"doi": " 10.1/same ", "title": "Later"},
            {"doi": "10.1/new", "title": "New Research"},
            {
                "doi": "10.1/call",
                "title": "Call for Papers—Special Issue",
            },
        ],
    }

    sources = ensure_journal_metadata(
        config,
        date(2026, 1, 1),
        date(2026, 2, 28),
        tmp_path,
        fetcher=lambda _year, month, _issn: entries_by_month[month],
    )

    assert [entry["title"] for entry in sources[0].entries] == ["Earlier"]
    assert [entry["title"] for entry in sources[1].entries] == [
        "New Research"
    ]


def test_journal_pdf_output_path_uses_key_month_and_configured_papermeta(
    tmp_path, monkeypatch
):
    config = get_journal_config("msom")
    captured = []

    def fake_make_filename(meta):
        captured.append(meta)
        return "canonical"

    monkeypatch.setattr(pdf_locator, "make_filename", fake_make_filename)

    output = journal_pdf_output_path(
        {"doi": "10.1/example", "title": "Example"},
        config,
        2026,
        3,
        tmp_path,
    )

    assert output.parent == tmp_path / "work/msom/2026-03"
    assert re.fullmatch(r"canonical--[0-9a-f]{12}\.pdf", output.name)
    assert len(captured) == 1
    assert captured[0].title == "Example"
    assert captured[0].doi == "10.1/example"
    assert captured[0].year == 2026
    assert captured[0].journal == config.name
    assert captured[0].journal_abbr == config.abbr
    assert captured[0].is_working_paper is False


def test_inventory_reuses_valid_legacy_pdf_and_counts_invalid_as_missing(
    tmp_path,
):
    config = get_journal_config("msom")
    valid_entry = {"doi": "10.1/valid", "title": "Valid Legacy"}
    invalid_entry = {"doi": "10.1/invalid", "title": "Invalid Existing"}
    source_path = tmp_path / "metadata_v2/msom/2026-01.json"
    source_path.parent.mkdir(parents=True)
    source_path.write_text("{}", encoding="utf-8")
    source = MonthSource(2026, 1, source_path, [valid_entry, invalid_entry])

    legacy_pdf = candidate_pdf_paths(
        valid_entry, config.key, 2026, 1, root=tmp_path
    )[1]
    legacy_pdf.parent.mkdir(parents=True)
    legacy_pdf.write_bytes(valid_pdf_bytes())
    invalid_pdf = journal_pdf_output_path(
        invalid_entry, config, 2026, 1, tmp_path
    )
    invalid_pdf.parent.mkdir(parents=True, exist_ok=True)
    invalid_pdf.write_bytes(b"%PDF-1.7\ntruncated")

    inventory = inventory_journal_sources([source], config, tmp_path)

    assert inventory == {
        "months": 1,
        "records": 2,
        "unique_dois": 2,
        "valid_pdfs": 1,
        "missing_or_invalid_pdfs": 1,
    }


def test_poms_primary_uses_sage_and_never_constructs_ebsco_session(
    tmp_path, monkeypatch
):
    config = get_journal_config("poms")
    entry = {"doi": "10.1111/poms.12757", "title": "SAGE Paper"}
    calls = []

    def fake_download_with_result(doi, output_path):
        calls.append((doi, output_path))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(valid_pdf_bytes())
        return SageDownloadResult(
            success=True,
            pdf_url="https://sage.cnpereading.com/storage/paper.pdf",
        )

    class ForbiddenEbscoSession:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("POMS primary must not construct EBSCO")

    monkeypatch.setattr(
        journal_corpus_v2.sage,
        "download_with_result",
        fake_download_with_result,
    )
    monkeypatch.setattr(
        journal_corpus_v2, "_EbscoSession", ForbiddenEbscoSession
    )

    summary = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, [entry], journal="poms")],
        config,
        "primary",
        tmp_path,
    )

    output = journal_pdf_output_path(entry, config, 2026, 1, tmp_path)
    assert calls == [
        (entry["doi"], output.with_suffix(output.suffix + ".download"))
    ]
    assert summary.downloaded == 1
    assert summary.failed == []
    assert validate_pdf(output).valid


def test_msom_primary_uses_msom_identity_for_ebsco(tmp_path, monkeypatch):
    config = get_journal_config("msom")
    entry = {"doi": "10.1287/msom.2026.1", "title": "MSOM Paper"}
    page = object()
    login_calls = []
    download_calls = []
    lifecycle = []

    class FakeBrowser:
        def new_page(self):
            return page

        def close(self):
            lifecycle.append("browser.close")

    class FakeChromium:
        def launch(self, *, headless):
            assert headless is True
            return FakeBrowser()

    class FakePlaywright:
        chromium = FakeChromium()

        def stop(self):
            lifecycle.append("playwright.stop")

    class FakeStarter:
        def start(self):
            lifecycle.append("playwright.start")
            return FakePlaywright()

    sync_api = types.ModuleType("playwright.sync_api")
    sync_api.sync_playwright = lambda: FakeStarter()
    package = types.ModuleType("playwright")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "playwright", package)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api)

    def fake_login(candidate_page):
        login_calls.append(candidate_page)
        return True

    def fake_download_one(
        candidate_page, doi, title, output_path, *, identity
    ):
        download_calls.append(
            (candidate_page, doi, title, output_path, identity)
        )
        return ok()

    monkeypatch.setattr(journal_corpus_v2, "login", fake_login)
    monkeypatch.setattr(journal_corpus_v2, "download_one", fake_download_one)

    factory = journal_corpus_v2.session_factory_for(config, "primary")
    with factory() as session:
        outcome = session.download(entry, tmp_path / "paper.pdf.download")

    assert outcome == ok()
    assert login_calls == [page]
    assert download_calls == [
        (
            page,
            entry["doi"],
            entry["title"],
            tmp_path / "paper.pdf.download",
            MSOM_IDENTITY,
        )
    ]
    assert lifecycle == [
        "playwright.start",
        "browser.close",
        "playwright.stop",
    ]


def test_same_phase_terminal_failure_is_skipped_on_resume(tmp_path):
    config = get_journal_config("msom")
    entry = {"doi": "10.1287/msom.missing", "title": "Missing"}
    checkpoint = tmp_path / "status/msom-failures.json"
    current = failure_row(entry, route="ebsco", phase="primary")
    write_ledger(checkpoint, "msom", [current])
    factory = FakeSessionFactory([])

    summary = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, [entry])],
        config,
        "primary",
        tmp_path,
        session_factory=factory,
        failure_checkpoint=checkpoint,
        resume=True,
    )

    assert factory.created == 0
    assert summary.total == 1
    assert summary.valid_existing == 0
    assert summary.downloaded == 0
    assert summary.failed == [current]
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["failed"] == [current]
    assert saved["attempt_history"] == []
    assert_current_failure_schema(saved["failed"][0])


def test_without_resume_same_phase_terminal_failure_is_retried(tmp_path):
    config = get_journal_config("msom")
    entry = {"doi": "10.1287/msom.retry", "title": "Retry"}
    checkpoint = tmp_path / "status/msom-failures.json"
    previous = failure_row(entry, route="ebsco", phase="primary")
    write_ledger(checkpoint, "msom", [previous])
    factory = FakeSessionFactory([ok()])

    summary = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, [entry])],
        config,
        "primary",
        tmp_path,
        session_factory=factory,
        failure_checkpoint=checkpoint,
        resume=False,
    )

    assert factory.created == 1
    assert [doi for doi, _ in factory.session.calls] == [entry["doi"]]
    assert summary.downloaded == 1
    assert summary.failed == []
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["failed"] == []
    assert saved["attempt_history"] == [previous]


def test_poms_ebsco_phase_retries_terminal_sage_failure(tmp_path):
    config = get_journal_config("poms")
    entry = {"doi": "10.1111/poms.12757", "title": "Fallback Paper"}
    checkpoint = tmp_path / "status/poms-failures.json"
    sage_failure = failure_row(
        entry,
        route="sage",
        phase="primary",
        reason="sage_main_pdf_not_found",
    )
    write_ledger(checkpoint, "poms", [sage_failure])
    factory = FakeSessionFactory([ok()])

    summary = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, [entry], journal="poms")],
        config,
        "ebsco-fallback",
        tmp_path,
        session_factory=factory,
        failure_checkpoint=checkpoint,
        resume=True,
    )

    assert [doi for doi, _ in factory.session.calls] == [entry["doi"]]
    assert summary.downloaded == 1
    assert summary.failed == []
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["failed"] == []
    assert saved["attempt_history"] == [sage_failure]


def test_bounded_repair_tombstone_is_never_retried_across_phases(tmp_path):
    config = get_journal_config("poms")
    entry = {"doi": "10.1111/poms.rejected", "title": "Rejected Candidate"}
    checkpoint = tmp_path / "status/poms-failures.json"
    tombstone = failure_row(
        entry,
        route="paper-dl",
        phase="bounded-repair",
        reason="bounded_repair_candidate_rejected",
    )
    write_ledger(checkpoint, "poms", [tombstone])
    factory = FakeSessionFactory([])

    summary = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, [entry], journal="poms")],
        config,
        "ebsco-fallback",
        tmp_path,
        session_factory=factory,
        failure_checkpoint=checkpoint,
        resume=False,
    )

    assert factory.created == 0
    assert summary.downloaded == 0
    assert summary.failed == [tombstone]


def test_superseded_failure_moves_to_attempt_history_and_success_clears_current(
    tmp_path,
):
    config = get_journal_config("poms")
    entry = {"doi": "10.1177/poms.example", "title": "Recovered Paper"}
    checkpoint = tmp_path / "status/poms-failures.json"
    sage_failure = failure_row(
        entry,
        route="sage",
        phase="primary",
        reason="sage_article_not_found",
    )
    write_ledger(checkpoint, "poms", [sage_failure])

    first = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, [entry], journal="poms")],
        config,
        "ebsco-fallback",
        tmp_path,
        session_factory=FakeSessionFactory(
            [deterministic("ebsco_exact_not_found")]
        ),
        failure_checkpoint=checkpoint,
        resume=True,
    )

    assert len(first.failed) == 1
    assert_current_failure_schema(first.failed[0])
    assert first.failed[0]["route"] == "ebsco"
    assert first.failed[0]["phase"] == "ebsco-fallback"
    after_failure = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert after_failure["attempt_history"] == [sage_failure]
    ebsco_failure = after_failure["failed"][0]

    second = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, [entry], journal="poms")],
        config,
        "ebsco-fallback",
        tmp_path,
        session_factory=FakeSessionFactory([ok()]),
        failure_checkpoint=checkpoint,
        resume=False,
    )

    assert second.downloaded == 1
    assert second.failed == []
    recovered = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert recovered["failed"] == []
    assert recovered["attempt_history"] == [sage_failure, ebsco_failure]


def test_invalid_or_truncated_pdf_is_never_atomically_installed(tmp_path):
    config = get_journal_config("msom")
    entry = {"doi": "10.1287/msom.invalid", "title": "Invalid PDF"}
    output = journal_pdf_output_path(entry, config, 2026, 1, tmp_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    original = b"<html>access denied</html>"
    output.write_bytes(original)
    checkpoint = tmp_path / "status/msom-failures.json"
    factory = FakeSessionFactory(
        [ok()], success_payload=b"%PDF-1.7\ntruncated"
    )

    summary = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, [entry])],
        config,
        "primary",
        tmp_path,
        session_factory=factory,
        max_attempts=3,
        failure_checkpoint=checkpoint,
    )

    assert summary.downloaded == 0
    assert output.read_bytes() == original
    assert not output.with_suffix(output.suffix + ".download").exists()
    assert [doi for doi, _ in factory.session.calls] == [entry["doi"]]
    assert summary.failed[0]["reason"] == "invalid_pdf:unreadable"
    assert summary.failed[0]["transient"] is False
    assert summary.failed[0]["attempts"] == 1
    assert_current_failure_schema(summary.failed[0])


def test_every_attempt_checkpoints_status_and_removes_download_temp(tmp_path):
    config = get_journal_config("msom")
    entries = [
        {"doi": "10.1287/msom.a", "title": "Paper A"},
        {"doi": "10.1287/msom.b", "title": "Paper B"},
    ]
    checkpoint = tmp_path / "status/msom-failures.json"
    factory = FakeSessionFactory([deterministic(), ok()])
    events = []
    snapshots = []

    def capture(event):
        output = journal_pdf_output_path(
            next(entry for entry in entries if entry["doi"] == event["doi"]),
            config,
            event["year"],
            event["month"],
            tmp_path,
        )
        assert not output.with_suffix(output.suffix + ".download").exists()
        assert checkpoint.is_file()
        assert not Path(str(checkpoint) + ".tmp").exists()
        events.append(event)
        snapshots.append(json.loads(checkpoint.read_text(encoding="utf-8")))

    journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, entries)],
        config,
        "primary",
        tmp_path,
        session_factory=factory,
        failure_checkpoint=checkpoint,
        status_callback=capture,
    )

    assert [event["done"] for event in events] == [1, 2]
    assert [event["total"] for event in events] == [2, 2]
    assert [event["downloaded"] for event in events] == [0, 1]
    assert [event["failed"] for event in events] == [1, 1]
    required = {
        "state",
        "journal",
        "stage",
        "done",
        "total",
        "doi",
        "title",
        "year",
        "month",
        "valid_existing",
        "downloaded",
        "failed",
        "route",
        "phase",
        "success",
        "reason",
        "transient",
        "attempts",
        "updated_at",
    }
    assert all(required <= event.keys() for event in events)
    assert all(event["state"] == "running" for event in events)
    assert all(event["journal"] == "msom" for event in events)
    assert all(event["route"] == "ebsco" for event in events)
    assert all(event["phase"] == "primary" for event in events)
    assert len(snapshots) == 2
    assert [row["doi"] for row in snapshots[0]["failed"]] == [
        entries[0]["doi"]
    ]
    assert [row["doi"] for row in snapshots[1]["failed"]] == [
        entries[0]["doi"]
    ]


def test_all_missing_records_share_one_persistent_ebsco_session(tmp_path):
    config = get_journal_config("msom")
    entries = [
        {"doi": f"10.1287/msom.{index}", "title": f"Paper {index}"}
        for index in range(3)
    ]
    factory = FakeSessionFactory([ok(), ok(), ok()])

    summary = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, entries)],
        config,
        "primary",
        tmp_path,
        session_factory=factory,
    )

    assert factory.created == 1
    assert factory.entered == 1
    assert factory.exited == 1
    assert [doi for doi, _ in factory.session.calls] == [
        entry["doi"] for entry in entries
    ]
    assert summary.downloaded == 3
    assert summary.failed == []


def test_transient_failure_retries_but_deterministic_failure_does_not(
    tmp_path,
):
    config = get_journal_config("msom")
    entries = [
        {"doi": "10.1287/msom.transient", "title": "Transient"},
        {"doi": "10.1287/msom.terminal", "title": "Terminal"},
    ]
    factory = FakeSessionFactory(
        [transient("search_navigation_error"), ok(), deterministic()]
    )
    events = []

    summary = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, entries)],
        config,
        "primary",
        tmp_path,
        session_factory=factory,
        max_attempts=3,
        status_callback=events.append,
    )

    assert [doi for doi, _ in factory.session.calls] == [
        entries[0]["doi"],
        entries[0]["doi"],
        entries[1]["doi"],
    ]
    assert summary.downloaded == 1
    assert len(summary.failed) == 1
    assert summary.failed[0]["doi"] == entries[1]["doi"]
    assert summary.failed[0]["attempts"] == 1
    assert_current_failure_schema(summary.failed[0])
    assert [event["attempts"] for event in events] == [2, 1]


def test_real_poms_13819_13820_shape_uses_unique_paths_and_rejects_shared_legacy(
    tmp_path,
):
    config = get_journal_config("poms")
    shared_prefix = (
        "A survey of stochastic inventory models with fixed costs: "
        "Optimality of (s, S) and (s, S)-type policies—"
    )
    entries = [
        {
            "doi": "10.1111/poms.13819",
            "title": shared_prefix + "Continuous-time case",
        },
        {
            "doi": "10.1111/poms.13820",
            "title": shared_prefix + "Discrete-time case",
        },
    ]
    canonical = source(
        tmp_path, entries, journal="poms", year=2023, month=1
    )
    legacy_paths = [
        candidate_pdf_paths(entry, "poms", 2023, 1, root=tmp_path)[1]
        for entry in entries
    ]
    assert legacy_paths[0] == legacy_paths[1]
    legacy_paths[0].parent.mkdir(parents=True, exist_ok=True)
    legacy_paths[0].write_bytes(valid_pdf_bytes())

    outputs = [
        journal_pdf_output_path(entry, config, 2023, 1, tmp_path)
        for entry in entries
    ]
    assert outputs[0] != outputs[1]
    assert outputs == [
        journal_pdf_output_path(entry, config, 2023, 1, tmp_path)
        for entry in entries
    ]

    before = inventory_journal_sources([canonical], config, tmp_path)
    assert before["valid_pdfs"] == 0
    assert before["missing_or_invalid_pdfs"] == 2

    factory = FakeSessionFactory([ok(), ok()])
    summary = journal_corpus_v2.download_journal_pdfs(
        [canonical],
        config,
        "primary",
        tmp_path,
        session_factory=factory,
    )

    assert summary.valid_existing == 0
    assert summary.downloaded == 2
    assert summary.failed == []
    assert [path for _, path in factory.session.calls] == [
        output.with_suffix(output.suffix + ".download")
        for output in outputs
    ]
    assert all(validate_pdf(output).valid for output in outputs)
    after = inventory_journal_sources([canonical], config, tmp_path)
    assert after["valid_pdfs"] == 2
    assert after["missing_or_invalid_pdfs"] == 0


def test_shared_pdf_locator_discovers_identity_unique_path_before_legacy(
    tmp_path,
):
    config = get_journal_config("poms")
    entry = {"doi": "10.1111/poms.13819", "title": "Shared locator paper"}
    output = journal_pdf_output_path(entry, config, 2023, 1, tmp_path)
    candidates = candidate_pdf_paths(
        entry, config.key, 2023, 1, root=tmp_path
    )

    assert re.search(r"--[0-9a-f]{12}\.pdf$", output.name)
    assert candidates[0] == output
    assert candidates[1] != output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(valid_pdf_bytes())
    assert resolve_valid_pdf(
        entry, config.key, 2023, 1, root=tmp_path
    ) == output


def test_preflight_rejects_distinct_stable_keys_with_same_output_path(
    tmp_path, monkeypatch
):
    config = get_journal_config("msom")
    entries = [
        {"doi": "10.1287/msom.one", "title": "One"},
        {"doi": "10.1287/msom.two", "title": "Two"},
    ]
    shared = tmp_path / "work/msom/2026-01/shared.pdf"
    monkeypatch.setattr(
        journal_corpus_v2,
        "journal_pdf_output_path",
        lambda *_args, **_kwargs: shared,
    )

    with pytest.raises(ValueError, match="output path collision"):
        inventory_journal_sources(
            [source(tmp_path, entries)], config, tmp_path
        )


def test_stale_checkpoint_row_moves_to_history_and_empty_inventory_is_clean(
    tmp_path,
):
    config = get_journal_config("msom")
    checkpoint = tmp_path / "status/msom-failures.json"
    stale_entry = {"doi": "10.1287/msom.stale", "title": "Stale"}
    stale = failure_row(stale_entry, route="ebsco", phase="primary")
    write_ledger(checkpoint, "msom", [stale])
    factory = FakeSessionFactory([])

    summary = journal_corpus_v2.download_journal_pdfs(
        [],
        config,
        "primary",
        tmp_path,
        session_factory=factory,
        failure_checkpoint=checkpoint,
        resume=True,
    )

    assert factory.created == 0
    assert summary.total == 0
    assert summary.failed == []
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["failed"] == []
    assert len(saved["attempt_history"]) == 1
    archived = saved["attempt_history"][0]
    assert archived["doi"] == stale_entry["doi"]
    assert archived["reason"] == stale["reason"]
    assert archived["history_reason"] == "inventory_superseded"
    assert archived["updated_at"] != stale["updated_at"]


@pytest.mark.parametrize(
    ("stage", "exception_type"),
    [
        ("download", "RuntimeError"),
        ("validate", "RuntimeError"),
        ("install", "OSError"),
    ],
)
def test_per_paper_stage_exception_is_checkpointed_and_next_paper_continues(
    tmp_path, monkeypatch, stage, exception_type
):
    config = get_journal_config("msom")
    entries = [
        {"doi": "10.1287/msom.raises", "title": "Raises"},
        {"doi": "10.1287/msom.next", "title": "Next"},
    ]
    canonical = source(tmp_path, entries)
    first_output = journal_pdf_output_path(
        entries[0], config, 2026, 1, tmp_path
    )
    first_temporary = first_output.with_suffix(
        first_output.suffix + ".download"
    )
    second_output = journal_pdf_output_path(
        entries[1], config, 2026, 1, tmp_path
    )
    checkpoint = tmp_path / f"status/{stage}-failures.json"
    events = []
    max_attempts = 3
    factory = FakeSessionFactory([ok()] * (max_attempts + 1))
    real_download = factory.session.download
    real_validate = journal_corpus_v2.validate_pdf
    real_replace = Path.replace
    long_message = "boom\n" + "x" * 500

    def maybe_raise_download(entry, output_path):
        assert not output_path.exists()
        if stage == "download" and entry["doi"] == entries[0]["doi"]:
            factory.session.calls.append((entry["doi"], output_path))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"partial")
            raise RuntimeError(long_message)
        return real_download(entry, output_path)

    def maybe_raise_validate(path):
        if stage == "validate" and Path(path) == first_temporary:
            raise RuntimeError(long_message)
        return real_validate(path)

    def maybe_raise_replace(path, target):
        if stage == "install" and Path(path) == first_temporary:
            raise OSError(long_message)
        return real_replace(path, target)

    factory.session.download = maybe_raise_download
    monkeypatch.setattr(
        journal_corpus_v2, "validate_pdf", maybe_raise_validate
    )
    monkeypatch.setattr(Path, "replace", maybe_raise_replace)

    summary = journal_corpus_v2.download_journal_pdfs(
        [canonical],
        config,
        "primary",
        tmp_path,
        session_factory=factory,
        failure_checkpoint=checkpoint,
        status_callback=events.append,
        max_attempts=max_attempts,
    )

    assert [doi for doi, _ in factory.session.calls] == [
        *([entries[0]["doi"]] * max_attempts),
        entries[1]["doi"],
    ]
    assert summary.downloaded == 1
    assert len(summary.failed) == 1
    failure = summary.failed[0]
    assert failure["doi"] == entries[0]["doi"]
    assert failure["reason"].startswith(
        f"{stage}_exception:{exception_type}:boom "
    )
    assert "\n" not in failure["reason"]
    assert len(failure["reason"]) <= 320
    assert failure["transient"] is True
    assert failure["attempts"] == max_attempts
    assert not first_temporary.exists()
    assert not first_output.exists()
    assert validate_pdf(second_output).valid
    assert [event["success"] for event in events] == [False, True]
    assert [event["attempts"] for event in events] == [max_attempts, 1]
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["failed"] == summary.failed


def test_keyboardinterrupt_from_download_propagates_after_temp_cleanup(
    tmp_path,
):
    config = get_journal_config("msom")
    entry = {"doi": "10.1287/msom.interrupt", "title": "Interrupt"}
    output = journal_pdf_output_path(entry, config, 2026, 1, tmp_path)
    temporary = output.with_suffix(output.suffix + ".download")
    factory = FakeSessionFactory([])

    def interrupt(candidate, path):
        factory.session.calls.append((candidate["doi"], path))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"partial")
        raise KeyboardInterrupt

    factory.session.download = interrupt
    with pytest.raises(KeyboardInterrupt):
        journal_corpus_v2.download_journal_pdfs(
            [source(tmp_path, [entry])],
            config,
            "primary",
            tmp_path,
            session_factory=factory,
        )

    assert not temporary.exists()


@pytest.mark.parametrize(
    ("filesystem_stage", "reason_stage"),
    [("mkdir", "prepare"), ("start-unlink", "cleanup")],
)
def test_per_paper_prepare_or_start_cleanup_error_is_checkpointed(
    tmp_path, monkeypatch, filesystem_stage, reason_stage
):
    config = get_journal_config("msom")
    entries = [
        {"doi": "10.1287/msom.fs-error", "title": "FS Error"},
        {"doi": "10.1287/msom.fs-next", "title": "FS Next"},
    ]
    first_output = journal_pdf_output_path(
        entries[0], config, 2026, 1, tmp_path
    )
    first_temporary = first_output.with_suffix(
        first_output.suffix + ".download"
    )
    second_output = journal_pdf_output_path(
        entries[1], config, 2026, 1, tmp_path
    )
    checkpoint = tmp_path / f"status/{filesystem_stage}.json"
    factory = FakeSessionFactory([ok()])
    events = []
    max_attempts = 3
    failures = 0
    real_mkdir = Path.mkdir
    real_unlink = Path.unlink

    def maybe_raise_mkdir(path, *args, **kwargs):
        nonlocal failures
        if (
            filesystem_stage == "mkdir"
            and Path(path) == first_output.parent
            and failures < max_attempts
        ):
            failures += 1
            raise OSError("mkdir blocked")
        return real_mkdir(path, *args, **kwargs)

    def maybe_raise_unlink(path, *args, **kwargs):
        nonlocal failures
        if (
            filesystem_stage == "start-unlink"
            and Path(path) == first_temporary
            and failures < max_attempts
        ):
            failures += 1
            raise OSError("unlink blocked")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", maybe_raise_mkdir)
    monkeypatch.setattr(Path, "unlink", maybe_raise_unlink)

    summary = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, entries)],
        config,
        "primary",
        tmp_path,
        session_factory=factory,
        failure_checkpoint=checkpoint,
        status_callback=events.append,
        max_attempts=max_attempts,
    )

    assert [doi for doi, _ in factory.session.calls] == [entries[1]["doi"]]
    assert summary.downloaded == 1
    assert len(summary.failed) == 1
    failure = summary.failed[0]
    assert failure["doi"] == entries[0]["doi"]
    assert failure["reason"].startswith(
        f"{reason_stage}_exception:OSError:"
    )
    assert failure["attempts"] == max_attempts
    assert [event["success"] for event in events] == [False, True]
    assert validate_pdf(second_output).valid
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["failed"] == summary.failed


def test_final_cleanup_error_preserves_source_outcome_and_checkpoints(
    tmp_path, monkeypatch
):
    config = get_journal_config("msom")
    entries = [
        {"doi": "10.1287/msom.cleanup", "title": "Cleanup"},
        {"doi": "10.1287/msom.cleanup-next", "title": "Cleanup Next"},
    ]
    first_output = journal_pdf_output_path(
        entries[0], config, 2026, 1, tmp_path
    )
    first_temporary = first_output.with_suffix(
        first_output.suffix + ".download"
    )
    checkpoint = tmp_path / "status/final-cleanup.json"
    factory = FakeSessionFactory([deterministic(), ok()])
    real_unlink = Path.unlink
    cleanup_calls = 0
    events = []

    def fail_final_cleanup_once(path, *args, **kwargs):
        nonlocal cleanup_calls
        if Path(path) == first_temporary and path.exists():
            cleanup_calls += 1
            if cleanup_calls == 1:
                raise OSError("final cleanup blocked")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_final_cleanup_once)

    summary = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, entries)],
        config,
        "primary",
        tmp_path,
        session_factory=factory,
        failure_checkpoint=checkpoint,
        status_callback=events.append,
    )

    assert summary.downloaded == 1
    assert len(summary.failed) == 1
    assert summary.failed[0]["doi"] == entries[0]["doi"]
    assert summary.failed[0]["reason"] == "ebsco_exact_not_found"
    assert cleanup_calls == 2
    assert not first_temporary.exists()
    assert [event["success"] for event in events] == [False, True]
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["failed"] == summary.failed


def test_exhausted_final_cleanup_is_observable_and_leaves_temp_in_place(
    tmp_path, monkeypatch
):
    config = get_journal_config("msom")
    entries = [
        {"doi": "10.1287/msom.cleanup", "title": "Cleanup"},
        {"doi": "10.1287/msom.cleanup-next", "title": "Cleanup Next"},
    ]
    first_output = journal_pdf_output_path(
        entries[0], config, 2026, 1, tmp_path
    )
    first_temporary = first_output.with_suffix(
        first_output.suffix + ".download"
    )
    checkpoint = tmp_path / "status/final-cleanup-exhausted.json"
    factory = FakeSessionFactory([deterministic(), ok()])
    real_unlink = Path.unlink
    cleanup_calls = 0
    events = []

    def always_fail_final_cleanup(path, *args, **kwargs):
        nonlocal cleanup_calls
        if Path(path) == first_temporary and path.exists():
            cleanup_calls += 1
            raise OSError("final cleanup blocked")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", always_fail_final_cleanup)

    summary = journal_corpus_v2.download_journal_pdfs(
        [source(tmp_path, entries)],
        config,
        "primary",
        tmp_path,
        session_factory=factory,
        failure_checkpoint=checkpoint,
        status_callback=events.append,
    )

    assert summary.downloaded == 1
    assert len(summary.failed) == 1
    failure = summary.failed[0]
    assert failure["doi"] == entries[0]["doi"]
    assert failure["reason"].startswith(
        "cleanup_exception:OSError:final cleanup blocked"
    )
    assert failure["transient"] is True
    assert failure["attempts"] == 1
    assert cleanup_calls == 3
    assert first_temporary.exists()
    assert events[0]["reason"] == failure["reason"]
    assert events[0]["transient"] is True
    assert [event["success"] for event in events] == [False, True]
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["failed"] == summary.failed


def test_ebsco_enter_launch_failure_stops_started_playwright(monkeypatch):
    lifecycle = []

    class FakeChromium:
        def launch(self, *, headless):
            lifecycle.append("launch")
            raise RuntimeError("launch failed")

    class FakePlaywright:
        chromium = FakeChromium()

        def stop(self):
            lifecycle.append("stop")

    class FakeStarter:
        def start(self):
            lifecycle.append("start")
            return FakePlaywright()

    sync_api = types.ModuleType("playwright.sync_api")
    sync_api.sync_playwright = lambda: FakeStarter()
    package = types.ModuleType("playwright")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "playwright", package)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api)

    with pytest.raises(RuntimeError, match="launch failed"):
        with journal_corpus_v2._EbscoSession(get_journal_config("msom")):
            pass

    assert lifecycle == ["start", "launch", "stop"]


def test_ebsco_enter_new_page_failure_closes_then_stops_despite_close_error(
    monkeypatch,
):
    lifecycle = []

    class FakeBrowser:
        def new_page(self):
            lifecycle.append("new_page")
            raise ValueError("new page failed")

        def close(self):
            lifecycle.append("close")
            raise RuntimeError("close failed")

    class FakeChromium:
        def launch(self, *, headless):
            lifecycle.append("launch")
            return FakeBrowser()

    class FakePlaywright:
        chromium = FakeChromium()

        def stop(self):
            lifecycle.append("stop")

    class FakeStarter:
        def start(self):
            lifecycle.append("start")
            return FakePlaywright()

    sync_api = types.ModuleType("playwright.sync_api")
    sync_api.sync_playwright = lambda: FakeStarter()
    package = types.ModuleType("playwright")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "playwright", package)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api)

    with pytest.raises(ValueError, match="new page failed"):
        with journal_corpus_v2._EbscoSession(get_journal_config("msom")):
            pass

    assert lifecycle == ["start", "launch", "new_page", "close", "stop"]


def test_duplicate_no_doi_canonical_stable_key_raises_before_session(
    tmp_path,
):
    config = get_journal_config("msom")
    entries = [
        {"doi": "", "title": "Same—Title"},
        {"title": " same title "},
    ]
    factory = FakeSessionFactory([])

    with pytest.raises(ValueError, match="duplicate canonical stable key"):
        journal_corpus_v2.download_journal_pdfs(
            [source(tmp_path, entries)],
            config,
            "primary",
            tmp_path,
            session_factory=factory,
        )

    assert factory.created == 0


def test_canonical_entry_requires_doi_or_nonempty_title(tmp_path):
    config = get_journal_config("msom")
    factory = FakeSessionFactory([])

    with pytest.raises(ValueError, match="canonical record identity"):
        journal_corpus_v2.download_journal_pdfs(
            [source(tmp_path, [{"doi": " ", "title": " "}])],
            config,
            "primary",
            tmp_path,
            session_factory=factory,
        )

    assert factory.created == 0


def test_duplicate_loaded_current_stable_key_raises_instead_of_overwriting(
    tmp_path,
):
    config = get_journal_config("msom")
    entry = {"doi": "10.1287/msom.duplicate", "title": "Duplicate"}
    checkpoint = tmp_path / "status/msom-failures.json"
    first = failure_row(entry, route="ebsco", phase="primary")
    second = dict(first, reason="journal_mismatch")
    write_ledger(checkpoint, "msom", [first, second])

    with pytest.raises(ValueError, match="duplicate current stable key"):
        journal_corpus_v2.download_journal_pdfs(
            [source(tmp_path, [entry])],
            config,
            "primary",
            tmp_path,
            session_factory=FakeSessionFactory([]),
            failure_checkpoint=checkpoint,
            resume=True,
        )


@pytest.mark.parametrize(
    "malformation", ["schema", "missing-field", "missing-top-level"]
)
def test_checkpoint_requires_exact_schema_and_complete_current_rows(
    tmp_path, malformation
):
    config = get_journal_config("msom")
    entry = {"doi": "10.1287/msom.bad-ledger", "title": "Bad Ledger"}
    row = failure_row(entry, route="ebsco", phase="primary")
    payload = {
        "schema_version": "download-v2.0.0",
        "journal": "msom",
        "failed": [row],
        "attempt_history": [],
    }
    if malformation == "schema":
        payload["schema_version"] = "download-v1"
    elif malformation == "missing-field":
        del row["route"]
    else:
        del payload["attempt_history"]
    checkpoint = tmp_path / f"status/{malformation}.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="malformed download checkpoint"):
        journal_corpus_v2.download_journal_pdfs(
            [],
            config,
            "primary",
            tmp_path,
            session_factory=FakeSessionFactory([]),
            failure_checkpoint=checkpoint,
            resume=True,
        )
