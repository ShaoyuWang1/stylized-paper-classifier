import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pytest

from stylized_papers.download.ms_corpus_v2 import (
    DownloadSummary,
    MonthSource,
    iter_months,
)
import stylized_papers.download.cli as runner


def empty_metadata(config, start, end, root):
    project = Path(root)
    return [
        MonthSource(
            year,
            month,
            project
            / "metadata_v2"
            / config.key
            / f"{year:04d}-{month:02d}.json",
            [],
        )
        for year, month in iter_months(start, end)
    ]


def session_resolver(events):
    def resolve(config, phase):
        events.append(f"session-resolve:{config.key}:{phase}")

        @contextmanager
        def session_context():
            events.append("session-enter")
            try:
                yield object()
            finally:
                events.append("session-exit")

        def factory():
            events.append("session-construct")
            return session_context()

        return factory

    return resolve


def downloader_using_session(events, summary=None):
    result = summary or DownloadSummary(0, 0, 0, [])

    def download(_sources, _config, _phase, _root, **kwargs):
        with kwargs["session_factory"]():
            events.append("download")
        return result

    return download


def tracking_lock_factory(events):
    @contextmanager
    def lock(path):
        name = Path(path).name
        events.append(f"lock-enter:{name}")
        try:
            yield
        finally:
            events.append(f"lock-exit:{name}")

    return lock


def arguments(tmp_path, journal, phase="primary", *extra):
    return [
        "--journal",
        journal,
        "--phase",
        phase,
        "--start",
        "2026-01-01",
        "--end",
        "2026-01-31",
        "--root",
        str(tmp_path),
        *extra,
    ]


def test_cli_accepts_only_msom_poms_and_valid_phases(tmp_path):
    parser = runner._parser()

    assert parser.parse_args(["--journal", "msom"]).phase == "primary"
    assert (
        parser.parse_args(
            ["--journal", "poms", "--phase", "ebsco-fallback"]
        ).phase
        == "ebsco-fallback"
    )
    with pytest.raises(SystemExit):
        parser.parse_args(["--journal", "ms"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--journal", "poms", "--phase", "other"])

    metadata_calls = []

    def forbidden_metadata(*args, **kwargs):
        metadata_calls.append((args, kwargs))
        raise AssertionError("invalid route must fail before metadata access")

    with pytest.raises(
        ValueError, match="unsupported phase 'ebsco-fallback' for msom"
    ):
        runner.main(
            arguments(tmp_path, "msom", "ebsco-fallback"),
            metadata_loader=forbidden_metadata,
        )
    assert metadata_calls == []


def test_status_and_failure_paths_are_journal_specific(tmp_path):
    assert runner.status_path(tmp_path, "msom") == (
        tmp_path / "status/msom_full_v2_download.json"
    )
    assert runner.failure_path(tmp_path, "msom") == (
        tmp_path / "status/msom_full_v2_download_failures.json"
    )
    assert runner.status_path(tmp_path, "poms") == (
        tmp_path / "status/poms_full_v2_download.json"
    )
    assert runner.failure_path(tmp_path, "poms") == (
        tmp_path / "status/poms_full_v2_download_failures.json"
    )
    assert runner.status_path(tmp_path, "msom") != runner.status_path(
        tmp_path, "poms"
    )
    assert runner.failure_path(tmp_path, "msom") != runner.failure_path(
        tmp_path, "poms"
    )


def test_second_journal_worker_is_rejected_by_nonblocking_lock(tmp_path):
    journal_lock = runner.journal_lock_path(tmp_path, "msom")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("second worker must stop before session/download")

    with runner.exclusive_lock(journal_lock):
        with pytest.raises(RuntimeError, match="already running"):
            runner.main(
                arguments(tmp_path, "msom"),
                metadata_loader=forbidden,
                inventory_fn=forbidden,
                downloader_fn=forbidden,
                session_factory_resolver=forbidden,
            )


def test_non_dry_run_journal_lock_wraps_metadata_and_inventory(tmp_path):
    events = []

    def metadata(config, start, end, root):
        events.append("metadata")
        return empty_metadata(config, start, end, root)

    def inventory(sources, config, root):
        events.append("inventory")
        return runner.inventory_journal_sources(sources, config, root)

    exit_code = runner.main(
        arguments(tmp_path, "poms"),
        metadata_loader=metadata,
        inventory_fn=inventory,
        downloader_fn=downloader_using_session(events),
        session_factory_resolver=session_resolver(events),
        lock_factory=tracking_lock_factory(events),
    )

    assert exit_code == 0
    assert events == [
        "lock-enter:poms_full_v2_download.lock",
        "metadata",
        "inventory",
        "session-resolve:poms:primary",
        "session-construct",
        "session-enter",
        "download",
        "session-exit",
        "lock-exit:poms_full_v2_download.lock",
    ]


def test_msom_primary_holds_journal_then_global_ebsco_lock_for_session(
    tmp_path,
):
    events = []

    exit_code = runner.main(
        arguments(tmp_path, "msom"),
        metadata_loader=empty_metadata,
        downloader_fn=downloader_using_session(events),
        session_factory_resolver=session_resolver(events),
        lock_factory=tracking_lock_factory(events),
    )

    assert exit_code == 0
    assert events == [
        "lock-enter:msom_full_v2_download.lock",
        "lock-enter:ebsco_download.lock",
        "session-resolve:msom:primary",
        "session-construct",
        "session-enter",
        "download",
        "session-exit",
        "lock-exit:ebsco_download.lock",
        "lock-exit:msom_full_v2_download.lock",
    ]


def test_poms_primary_does_not_take_global_ebsco_lock(tmp_path):
    events = []

    exit_code = runner.main(
        arguments(tmp_path, "poms"),
        metadata_loader=empty_metadata,
        downloader_fn=downloader_using_session(events),
        session_factory_resolver=session_resolver(events),
        lock_factory=tracking_lock_factory(events),
    )

    assert exit_code == 0
    assert events == [
        "lock-enter:poms_full_v2_download.lock",
        "session-resolve:poms:primary",
        "session-construct",
        "session-enter",
        "download",
        "session-exit",
        "lock-exit:poms_full_v2_download.lock",
    ]


def test_poms_fallback_holds_journal_then_global_ebsco_lock_for_session(
    tmp_path,
):
    events = []

    exit_code = runner.main(
        arguments(tmp_path, "poms", "ebsco-fallback"),
        metadata_loader=empty_metadata,
        downloader_fn=downloader_using_session(events),
        session_factory_resolver=session_resolver(events),
        lock_factory=tracking_lock_factory(events),
    )

    assert exit_code == 0
    assert events == [
        "lock-enter:poms_full_v2_download.lock",
        "lock-enter:ebsco_download.lock",
        "session-resolve:poms:ebsco-fallback",
        "session-construct",
        "session-enter",
        "download",
        "session-exit",
        "lock-exit:ebsco_download.lock",
        "lock-exit:poms_full_v2_download.lock",
    ]


def test_global_ebsco_lock_is_released_after_exception(tmp_path):
    events = []

    def raising_downloader(
        _sources, _config, _phase, _root, *, session_factory, **_kwargs
    ):
        with session_factory():
            raise RuntimeError("download failed")

    with pytest.raises(RuntimeError, match="download failed"):
        runner.main(
            arguments(tmp_path, "msom"),
            metadata_loader=empty_metadata,
            downloader_fn=raising_downloader,
            session_factory_resolver=session_resolver(events),
        )

    with runner.exclusive_lock(runner.ebsco_lock_path(tmp_path)):
        pass
    with runner.exclusive_lock(runner.journal_lock_path(tmp_path, "msom")):
        pass
    assert events == [
        "session-resolve:msom:primary",
        "session-construct",
        "session-enter",
        "session-exit",
    ]


def test_final_status_is_written_before_journal_lock_release(
    tmp_path, monkeypatch
):
    events = []

    def capture_status(_root, _journal, event):
        events.append(f"status:{event['state']}")

    monkeypatch.setattr(runner, "write_status", capture_status)

    exit_code = runner.main(
        arguments(tmp_path, "poms"),
        metadata_loader=empty_metadata,
        downloader_fn=downloader_using_session(events),
        session_factory_resolver=session_resolver(events),
        lock_factory=tracking_lock_factory(events),
    )

    assert exit_code == 0
    assert events[-2:] == [
        "status:completed",
        "lock-exit:poms_full_v2_download.lock",
    ]


def test_dry_run_lists_139_months_and_does_not_start_session(
    tmp_path, capsys
):
    calls = []

    def metadata(config, start, end, root):
        sources = empty_metadata(config, start, end, root)
        calls.append((start, end, len(sources)))
        return sources

    def forbidden(*args, **kwargs):
        raise AssertionError(f"dry-run constructed runtime resource: {args!r}")

    exit_code = runner.main(
        [
            "--journal",
            "poms",
            "--phase",
            "primary",
            "--start",
            "2015-01-31",
            "--end",
            "2026-07-14",
            "--root",
            str(tmp_path),
            "--dry-run",
        ],
        metadata_loader=metadata,
        downloader_fn=forbidden,
        session_factory_resolver=forbidden,
        lock_factory=forbidden,
    )

    assert exit_code == 0
    assert calls == [
        (
            runner.date.fromisoformat("2015-01-31"),
            runner.date.fromisoformat("2026-07-14"),
            139,
        )
    ]
    printed = json.loads(capsys.readouterr().out)
    assert printed["months"] == 139
    assert printed["month_range"] == ["2015-01", "2026-07"]
    assert printed["route"] == "sage"
    assert "day components" in printed["month_semantics"]


def test_any_residual_failure_is_incomplete_exit_two(tmp_path):
    failure = {
        "doi": "10.1287/msom.missing",
        "reason": "ebsco_exact_not_found",
        "transient": False,
    }
    observed = {}

    def downloader(_sources, _config, _phase, _root, **kwargs):
        observed.update(kwargs)
        return DownloadSummary(1, 0, 0, [failure])

    exit_code = runner.main(
        arguments(tmp_path, "msom", "primary", "--resume", "--max-attempts", "7"),
        metadata_loader=empty_metadata,
        downloader_fn=downloader,
        session_factory_resolver=lambda *_args: lambda: None,
    )

    assert exit_code == 2
    assert observed["resume"] is True
    assert observed["max_attempts"] == 7
    assert observed["failure_checkpoint"] == runner.failure_path(
        tmp_path, "msom"
    )
    saved = json.loads(runner.status_path(tmp_path, "msom").read_text())
    assert saved["state"] == "incomplete"
    assert saved["failed"] == 1


def test_zero_residual_failures_complete_with_exit_zero(tmp_path):
    exit_code = runner.main(
        arguments(tmp_path, "poms"),
        metadata_loader=empty_metadata,
        downloader_fn=lambda *_args, **_kwargs: DownloadSummary(0, 0, 0, []),
        session_factory_resolver=lambda *_args: lambda: None,
    )

    assert exit_code == 0
    saved = json.loads(runner.status_path(tmp_path, "poms").read_text())
    assert saved["state"] == "completed"
    assert saved["failed"] == 0


def test_final_status_contains_route_phase_counts_and_timestamp(tmp_path):
    summary = DownloadSummary(
        total=5,
        valid_existing=2,
        downloaded=2,
        failed=[{"doi": "10.1111/poms.missing"}],
    )

    exit_code = runner.main(
        arguments(tmp_path, "poms"),
        metadata_loader=empty_metadata,
        downloader_fn=lambda *_args, **_kwargs: summary,
        session_factory_resolver=lambda *_args: lambda: None,
    )

    assert exit_code == 2
    path = runner.status_path(tmp_path, "poms")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == {
        "state": "incomplete",
        "journal": "poms",
        "stage": "download",
        "done": 5,
        "total": 5,
        "valid_existing": 2,
        "downloaded": 2,
        "failed": 1,
        "route": "sage",
        "phase": "primary",
        "updated_at": saved["updated_at"],
    }
    updated = datetime.fromisoformat(saved["updated_at"].replace("Z", "+00:00"))
    assert updated.tzinfo is not None
    assert not Path(str(path) + ".tmp").exists()
    assert list(path.parent.glob(f".{path.name}.*.tmp")) == []
