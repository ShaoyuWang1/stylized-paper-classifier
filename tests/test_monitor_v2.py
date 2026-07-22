import http.client
import importlib
import json
import os
import re
import shutil
import subprocess
import threading
from collections import Counter
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import pytest
from pypdf import PdfWriter

from stylized_papers.download.pdf_locator import candidate_pdf_paths


try:
    monitor_v2 = importlib.import_module("stylized_papers.monitoring.server")
except ModuleNotFoundError:
    monitor_v2 = None


LABELS = ("stylized_core", "hybrid", "not_stylized", "uncertain")


class PageSemantics(HTMLParser):
    def __init__(self):
        super().__init__()
        self._nav_depth = 0
        self.nav_links = []
        self.current_links = []
        self.main_count = 0
        self.visible_status_regions = 0
        self.inline_handlers = []
        self.ids = set()
        self.attributes_by_id = {}

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        element_id = attributes.get("id")
        if element_id:
            self.ids.add(element_id)
            self.attributes_by_id[element_id] = attributes
        for name, _value in attrs:
            if name.casefold().startswith("on"):
                self.inline_handlers.append(name)
        if tag == "nav":
            self._nav_depth += 1
        elif tag == "a" and self._nav_depth:
            href = attributes.get("href")
            self.nav_links.append(href)
            if attributes.get("aria-current") == "page":
                self.current_links.append(href)
        elif tag == "main":
            self.main_count += 1
        if attributes.get("role") == "status" and "hidden" not in attributes:
            self.visible_status_regions += 1

    def handle_endtag(self, tag):
        if tag == "nav":
            self._nav_depth -= 1


def embedded_script(html):
    return html.rsplit("<script>", 1)[1].split("</script>", 1)[0]


def marked_javascript(source, name):
    start = f"// contract:{name}:start"
    end = f"// contract:{name}:end"
    assert start in source and end in source
    return source.split(start, 1)[1].split(end, 1)[0]


def contrast_ratio(background, foreground):
    def luminance(color):
        channels = []
        for index in (1, 3, 5):
            value = int(color[index : index + 2], 16) / 255
            channels.append(
                value / 12.92
                if value <= 0.04045
                else ((value + 0.055) / 1.055) ** 2.4
            )
        return (
            0.2126 * channels[0]
            + 0.7152 * channels[1]
            + 0.0722 * channels[2]
        )

    lighter, darker = sorted(
        (luminance(background), luminance(foreground)), reverse=True
    )
    return (lighter + 0.05) / (darker + 0.05)


def require_monitor():
    assert monitor_v2 is not None, "monitor_v2 has not been implemented"
    return monitor_v2


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def install_result(root, name, records, *, total_metadata=None):
    payload = {
        "year": int(name[:4]),
        "month": int(name[5:7]),
        "total_metadata": total_metadata if total_metadata is not None else len(records),
        "all": records,
    }
    write_json(
        root / "results_v2/classifier-v2.0.0/ms" / f"{name}.json",
        payload,
    )


def install_catalog_month(
    root,
    journal,
    name,
    records,
    *,
    journal_name=None,
):
    year, month = (int(value) for value in name.split("-"))
    path = root / "metadata_v2" / journal / f"{name}.json"
    write_json(
        path,
        {
            "journal": journal_name,
            "journal_abbr": journal.upper(),
            "year": year,
            "month": month,
            "all": records,
        },
    )
    return path


def write_valid_pdf(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


class FakeOverviewRepository:
    def __init__(self):
        self.signature = "sig-1"
        self.signature_calls = 0
        self.cheap_calls = 0
        self.strict_calls = 0
        self.signature_error = None
        self.cheap_error = None
        self.strict_error = None
        self.cheap_started = threading.Condition()
        self.release_cheap = None
        self.on_repository_call = lambda: None

    def overview_signature(self):
        self.on_repository_call()
        self.signature_calls += 1
        if self.signature_error is not None:
            raise self.signature_error
        return self.signature

    def overview_projection(self, *, include_full_text):
        self.on_repository_call()
        if include_full_text:
            self.strict_calls += 1
            if self.strict_error is not None:
                raise self.strict_error
        else:
            with self.cheap_started:
                self.cheap_calls += 1
                self.cheap_started.notify_all()
            if self.release_cheap is not None:
                if not self.release_cheap.wait(timeout=5):
                    raise TimeoutError("test did not release cheap projection")
            if self.cheap_error is not None:
                raise self.cheap_error
        return {
            "aggregate": {
                "papers": 2,
                "full_text": 2 if include_full_text else None,
                "classified": 1,
                "pending": 1,
                "labels": {
                    "stylized_core": 1,
                    "hybrid": 0,
                    "legacy_stylized": 0,
                    "not_stylized": 0,
                    "uncertain": 0,
                },
                "download_unresolved": 0 if include_full_text else None,
            },
            "journals": [],
            "data_warnings": [],
        }


def make_overview_cache(repository=None):
    monitor = require_monitor()
    repository = repository or FakeOverviewRepository()
    jobs = []
    clock = [0.0]
    cache = monitor.OverviewSummaryCache(
        repository,
        clock=lambda: clock[0],
        wall_clock=lambda: "2026-07-15T12:00:00+08:00",
        submit=jobs.append,
    )
    return cache, repository, jobs, clock


def make_quota_cache(*payloads):
    monitor = require_monitor()
    queue = iter(payloads)
    calls = []
    jobs = []
    clock = [0.0]

    def fetcher():
        calls.append("primary")
        payload = next(queue)
        if isinstance(payload, Exception):
            raise payload
        return payload

    cache = monitor.PrimaryQuotaCache(
        fetcher,
        clock=lambda: clock[0],
        wall_clock=lambda: "2026-07-20T12:00:00+00:00",
        submit=jobs.append,
    )
    return cache, calls, jobs, clock


def quota_usage(*, five_hour=27.25, seven_day=61.0):
    return {
        "five_hour": {
            "utilization": five_hour,
            "resets_at": "2026-07-20T18:00:00+00:00",
        },
        "seven_day": {
            "utilization": seven_day,
            "resets_at": "2026-07-26T15:00:00+00:00",
        },
    }


def test_primary_quota_cache_refreshes_off_thread_and_projects_remaining():
    cache, calls, jobs, _clock = make_quota_cache(quota_usage())

    first = cache.snapshot()
    second = cache.snapshot()

    assert first == {
        "account": "primary",
        "display_name": "Claude1",
        "state": "loading",
        "last_attempt_at": "2026-07-20T12:00:00+00:00",
        "last_success_at": None,
        "windows": {},
        "error": None,
    }
    assert second == first
    assert calls == []
    assert len(jobs) == 1

    jobs.pop()()
    ready = cache.snapshot()

    assert calls == ["primary"]
    assert ready["state"] == "ready"
    assert ready["last_success_at"] == "2026-07-20T12:00:00+00:00"
    assert ready["windows"] == {
        "five_hour": {
            "used_percent": 27.25,
            "remaining_percent": 72.75,
            "resets_at": "2026-07-20T18:00:00+00:00",
        },
        "seven_day": {
            "used_percent": 61.0,
            "remaining_percent": 39.0,
            "resets_at": "2026-07-26T15:00:00+00:00",
        },
    }


def test_primary_quota_cache_retains_last_good_after_sanitized_failure():
    cache, calls, jobs, clock = make_quota_cache(
        quota_usage(), RuntimeError("TOP-SECRET /private/oauth.json")
    )
    cache.snapshot()
    jobs.pop()()
    ready = cache.snapshot()

    clock[0] = 60.0
    refreshing = cache.snapshot()
    assert refreshing["state"] == "stale"
    assert refreshing["windows"] == ready["windows"]
    assert len(jobs) == 1

    jobs.pop()()
    stale = cache.snapshot()

    assert calls == ["primary", "primary"]
    assert stale["state"] == "stale"
    assert stale["windows"] == ready["windows"]
    assert stale["error"] == "quota usage temporarily unavailable"
    assert "TOP-SECRET" not in json.dumps(stale)
    assert "/private/oauth.json" not in json.dumps(stale)


def test_primary_quota_cache_first_failure_is_unavailable():
    cache, _calls, jobs, _clock = make_quota_cache(
        RuntimeError("credential failed")
    )
    cache.snapshot()
    jobs.pop()()

    failed = cache.snapshot()

    assert failed["state"] == "unavailable"
    assert failed["windows"] == {}
    assert failed["last_success_at"] is None
    assert failed["error"] == "quota usage temporarily unavailable"


def test_overview_cache_is_nonblocking_single_worker_and_becomes_ready():
    cache, repository, jobs, _clock = make_overview_cache()

    first = cache.snapshot()
    second = cache.snapshot()

    assert first == {
        "schema_version": "overview-v1",
        "generated_at": "2026-07-15T12:00:00+08:00",
        "summary_state": "computing",
        "aggregate": {
            "papers": 2,
            "full_text": None,
            "classified": 1,
            "pending": 1,
            "labels": {
                "stylized_core": 1,
                "hybrid": 0,
                "legacy_stylized": 0,
                "not_stylized": 0,
                "uncertain": 0,
            },
            "download_unresolved": None,
        },
        "journals": [],
        "activity": [],
        "data_warnings": [],
    }
    assert second["summary_state"] == "computing"
    assert repository.strict_calls == 0
    assert len(jobs) == 1

    worker = jobs.pop()
    worker()

    ready = cache.snapshot()
    assert ready["summary_state"] == "ready"
    assert ready["aggregate"]["full_text"] == 2
    assert repository.strict_calls == 1


def test_overview_cache_concurrent_snapshots_submit_only_one_worker():
    cache, repository, jobs, _clock = make_overview_cache()
    barrier = threading.Barrier(13)
    snapshots = [None] * 12

    def take_snapshot(index):
        barrier.wait()
        snapshots[index] = cache.snapshot()

    threads = [
        threading.Thread(target=take_snapshot, args=(index,))
        for index in range(len(snapshots))
    ]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=2)

    assert all(not thread.is_alive() for thread in threads)
    assert all(item["summary_state"] == "computing" for item in snapshots)
    assert len(jobs) == 1
    assert repository.strict_calls == 0


def test_overview_cache_concurrent_initial_seed_is_single_flight():
    repository = FakeOverviewRepository()
    repository.release_cheap = threading.Event()
    cache, repository, jobs, _clock = make_overview_cache(repository)
    snapshots = [None] * 12

    def take_snapshot(index):
        snapshots[index] = cache.snapshot()

    first = threading.Thread(target=take_snapshot, args=(0,))
    first.start()
    with repository.cheap_started:
        assert repository.cheap_started.wait_for(
            lambda: repository.cheap_calls == 1,
            timeout=2,
        )

    waiters = [
        threading.Thread(target=take_snapshot, args=(index,))
        for index in range(1, len(snapshots))
    ]
    for thread in waiters:
        thread.start()
    with repository.cheap_started:
        repository.cheap_started.wait_for(
            lambda: repository.cheap_calls > 1,
            timeout=0.5,
        )
    repository.release_cheap.set()

    for thread in [first, *waiters]:
        thread.join(timeout=2)

    assert all(not thread.is_alive() for thread in [first, *waiters])
    assert repository.cheap_calls == 1
    assert all(item["summary_state"] == "computing" for item in snapshots)
    assert len(jobs) == 1
    assert repository.strict_calls == 0


def test_overview_cache_seed_failure_returns_unknown_envelope_and_recovers():
    repository = FakeOverviewRepository()
    repository.cheap_error = RuntimeError(
        "TOP-SECRET seed path /private/corpus.json"
    )
    cache, repository, jobs, _clock = make_overview_cache(repository)

    failed = cache.snapshot()

    assert failed == {
        "schema_version": "overview-v1",
        "generated_at": "2026-07-15T12:00:00+08:00",
        "summary_state": "computing",
        "aggregate": {
            "papers": None,
            "full_text": None,
            "classified": None,
            "pending": None,
            "labels": {
                "stylized_core": None,
                "hybrid": None,
                "legacy_stylized": None,
                "not_stylized": None,
                "uncertain": None,
            },
            "download_unresolved": None,
        },
        "journals": [],
        "activity": [],
        "data_warnings": ["overview seed failed"],
    }
    assert repository.cheap_calls == 1
    assert len(jobs) == 1
    assert "TOP-SECRET" not in json.dumps(failed)
    assert "/private/corpus.json" not in json.dumps(failed)

    jobs.pop()()
    ready = cache.snapshot()
    assert ready["summary_state"] == "ready"
    assert ready["aggregate"]["papers"] == 2
    assert ready["data_warnings"] == []


def test_overview_cache_signature_scan_failure_retries_at_30_seconds():
    repository = FakeOverviewRepository()
    repository.signature_error = RuntimeError(
        "TOP-SECRET signature path /private/signature.json"
    )
    cache, repository, jobs, clock = make_overview_cache(repository)

    failed = cache.snapshot()

    assert failed["summary_state"] == "computing"
    assert failed["data_warnings"] == ["overview input scan failed"]
    assert jobs == []
    assert "TOP-SECRET" not in json.dumps(failed)
    assert "/private/signature.json" not in json.dumps(failed)

    clock[0] = 29.999
    cache.snapshot()
    assert repository.signature_calls == 1
    assert jobs == []

    repository.signature_error = None
    clock[0] = 30.0
    retrying = cache.snapshot()
    assert retrying["summary_state"] == "computing"
    assert repository.signature_calls == 2
    assert len(jobs) == 1

    jobs.pop()()
    ready = cache.snapshot()
    assert ready["summary_state"] == "ready"
    assert ready["data_warnings"] == []


def test_overview_cache_submit_failure_retries_at_30_seconds():
    repository = FakeOverviewRepository()
    jobs = []
    attempts = []
    clock = [0.0]

    def submit(target):
        attempts.append(target)
        if len(attempts) == 1:
            raise RuntimeError("TOP-SECRET submit path /private/worker.sock")
        jobs.append(target)

    cache = require_monitor().OverviewSummaryCache(
        repository,
        clock=lambda: clock[0],
        wall_clock=lambda: "2026-07-15T12:00:00+08:00",
        submit=submit,
    )

    failed = cache.snapshot()

    assert failed["summary_state"] == "computing"
    assert failed["data_warnings"] == ["overview refresh could not start"]
    assert repository.strict_calls == 0
    assert "TOP-SECRET" not in json.dumps(failed)
    assert "/private/worker.sock" not in json.dumps(failed)

    clock[0] = 29.999
    cache.snapshot()
    assert len(attempts) == 1
    assert jobs == []

    clock[0] = 30.0
    cache.snapshot()
    assert len(attempts) == 2
    assert len(jobs) == 1

    jobs.pop()()
    ready = cache.snapshot()
    assert ready["summary_state"] == "ready"
    assert ready["data_warnings"] == []


def test_overview_cache_signature_and_rebuild_boundaries_are_inclusive():
    cache, repository, jobs, clock = make_overview_cache()
    cache.snapshot()
    jobs.pop()()
    repository.signature = "sig-2"

    clock[0] = 29.999
    assert cache.snapshot()["summary_state"] == "ready"
    assert repository.signature_calls == 1

    clock[0] = 30.0
    changed = cache.snapshot()
    assert changed["summary_state"] == "stale"
    assert repository.signature_calls == 2
    assert jobs == []

    clock[0] = 59.999
    assert cache.snapshot()["summary_state"] == "stale"
    assert jobs == []

    clock[0] = 60.0
    refreshing = cache.snapshot()
    assert refreshing["summary_state"] == "stale"
    assert len(jobs) == 1
    assert repository.strict_calls == 1

    jobs.pop()()
    assert cache.snapshot()["summary_state"] == "ready"
    assert repository.strict_calls == 2


def test_overview_cache_safety_refresh_starts_at_600_second_boundary():
    cache, repository, jobs, clock = make_overview_cache()
    cache.snapshot()
    jobs.pop()()

    clock[0] = 599.0
    assert cache.snapshot()["summary_state"] == "ready"
    assert jobs == []
    assert repository.signature_calls == 2

    clock[0] = 600.0
    refreshing = cache.snapshot()

    assert refreshing["summary_state"] == "stale"
    assert len(jobs) == 1
    assert repository.strict_calls == 1


def test_overview_cache_failed_refresh_preserves_last_complete_snapshot():
    cache, repository, jobs, clock = make_overview_cache()
    cache.snapshot()
    jobs.pop()()
    complete = cache.snapshot()
    repository.signature = "sig-2"
    repository.strict_error = RuntimeError("TOP-SECRET /private/result.pdf")

    clock[0] = 60.0
    cache.snapshot()
    jobs.pop()()
    failed = cache.snapshot()

    assert failed["summary_state"] == "stale"
    assert failed["generated_at"] == complete["generated_at"]
    assert failed["aggregate"] == complete["aggregate"]
    assert failed["data_warnings"] == ["overview refresh failed"]
    assert "TOP-SECRET" not in json.dumps(failed)
    assert "/private/result.pdf" not in json.dumps(failed)


def test_overview_cache_initial_failed_refresh_keeps_null_seed_and_warning():
    repository = FakeOverviewRepository()
    repository.strict_error = RuntimeError("password=hunter2")
    cache, repository, jobs, _clock = make_overview_cache(repository)

    initial = cache.snapshot()
    jobs.pop()()
    failed = cache.snapshot()

    assert initial["summary_state"] == "computing"
    assert failed["summary_state"] == "computing"
    assert failed["aggregate"]["papers"] == 2
    assert failed["aggregate"]["full_text"] is None
    assert failed["aggregate"]["download_unresolved"] is None
    assert failed["data_warnings"] == ["overview refresh failed"]
    assert "hunter2" not in json.dumps(failed)
    assert repository.strict_calls == 1


def test_overview_cache_calls_repository_without_holding_cache_lock():
    repository = FakeOverviewRepository()
    cache, repository, jobs, _clock = make_overview_cache(repository)
    repository.on_repository_call = lambda: (
        None
        if not cache._lock.locked()
        else pytest.fail("cache lock held across repository call")
    )

    cache.snapshot()
    jobs.pop()()

    assert cache.snapshot()["summary_state"] == "ready"


def test_overview_cache_refresh_does_not_clear_newer_observed_signature():
    cache, repository, jobs, clock = make_overview_cache()
    cache.snapshot()
    first_worker = jobs.pop()
    repository.signature = "sig-2"

    clock[0] = 30.0
    assert cache.snapshot()["summary_state"] == "computing"
    assert jobs == []

    first_worker()
    stale = cache.snapshot()
    assert stale["summary_state"] == "stale"
    assert jobs == []

    clock[0] = 60.0
    cache.snapshot()
    assert len(jobs) == 1
    jobs.pop()()
    assert cache.snapshot()["summary_state"] == "ready"
    assert repository.strict_calls == 2


def test_activity_selects_latest_stage_once_per_journal_and_projects_accounts(
    tmp_path,
):
    monitor = require_monitor()
    secret = "TOP-SECRET-/private/paper.pdf"
    write_json(
        tmp_path / "status/ms_full_v2_download.json",
        {
            "state": "running",
            "done": 2,
            "total": 10,
            "year": 2026,
            "month": 6,
            "updated_at": "2026-07-15T12:05:00Z",
            "title": secret,
            "doi": secret,
            "error": secret,
            "pdf_path": secret,
        },
    )
    write_json(
        tmp_path / "status/ms_full_v2_classification.json",
        {
            "state": "classifying",
            "completed_month": 3,
            "total_month": 10,
            "year": 2026,
            "month": 7,
            "updated_at": "2026-07-15T12:10:00+00:00",
        },
    )
    write_json(
        tmp_path / "status/ms_full_v2_orchestrator.json",
        {"state": "running", "pipeline_pid": 42},
    )
    write_json(
        tmp_path / "status/ms_full_v2_accounts.json",
        {
            "state": "running",
            "current_account": "primary",
            "last_account": "secondary",
            "accounts": {
                "primary": {
                    "state": "quota",
                    "blocked_until": "2026-07-15T13:00:00Z",
                    "calls": 4,
                    "path": secret,
                },
                "secondary": {
                    "state": "available",
                    "calls": 2,
                    "usage": {
                        "usage": {"input_tokens": 80, "output_tokens": 40}
                    },
                },
            },
            "error": secret,
        },
    )
    write_json(
        tmp_path / "status/msom_full_v2_download.json",
        {
            "state": "running",
            "done": 135,
            "total": 378,
            "year": 2025,
            "month": 3,
            "updated_at": "2026-07-15T12:20:00Z",
        },
    )
    poms_path = tmp_path / "status/poms_full_v2_download.json"
    write_json(
        poms_path,
        {
            "state": "complete",
            "done": 8,
            "total": 8,
            "year": 2024,
            "month": 12,
            "updated_at": "malformed-but-nonempty",
        },
    )
    poms_mtime = datetime.fromisoformat("2026-07-15T12:15:00+00:00").timestamp()
    os.utime(poms_path, (poms_mtime, poms_mtime))
    checked_pids = []

    activity, warnings = monitor.build_activity(
        tmp_path,
        ("ms", "msom", "poms", "../private", "ms"),
        pid_checker=lambda pid: checked_pids.append(pid) or True,
    )
    by_journal = {item["journal"]: item for item in activity}

    assert [item["journal"] for item in activity] == ["msom", "poms", "ms"]
    assert len(activity) == len(by_journal) == 3
    assert by_journal["ms"] == {
        "journal": "ms",
        "stage": "classification",
        "state": "running",
        "reported_state": "classifying",
        "done": 3,
        "total": 10,
        "year": 2026,
        "month": 7,
        "account": "primary",
        "accounts": {
            "primary": {
                "state": "quota",
                "blocked_until": "2026-07-15T13:00:00Z",
                "calls": 4,
            },
        },
        "reported_at": "2026-07-15T12:10:00+00:00",
    }
    assert by_journal["msom"]["stage"] == "download"
    assert by_journal["msom"]["done"] == 135
    assert by_journal["msom"]["total"] == 378
    assert by_journal["msom"]["state"] == "last_reported"
    assert by_journal["msom"]["reported_state"] == "running"
    assert by_journal["poms"]["reported_at"] == datetime.fromtimestamp(
        poms_mtime, timezone.utc
    ).isoformat()
    assert checked_pids == [42]
    assert warnings == []
    serialized = json.dumps(activity)
    assert secret not in serialized
    for field in ("title", "doi", "error", "pdf_path"):
        assert field not in serialized


def test_activity_tied_reports_prefer_classification_deterministically(tmp_path):
    timestamp = "2026-07-15T12:00:00Z"
    write_json(
        tmp_path / "status/ms_full_v2_download.json",
        {"state": "running", "done": 1, "total": 2, "updated_at": timestamp},
    )
    write_json(
        tmp_path / "status/ms_full_v2_classification.json",
        {
            "state": "classifying",
            "completed_month": 4,
            "total_month": 5,
            "updated_at": timestamp,
        },
    )

    activity, warnings = require_monitor().build_activity(tmp_path, ("ms",))

    assert len(activity) == 1
    assert activity[0]["stage"] == "classification"
    assert activity[0]["done"] == 4
    assert warnings == []


@pytest.mark.parametrize(
    ("reported_state", "pipeline_pid", "pid_result", "expected", "checked"),
    (
        ("running", 42, True, "running", [42]),
        ("complete", 42, True, "last_reported", []),
        ("running", True, True, "last_reported", []),
        ("running", -1, True, "last_reported", []),
    ),
)
def test_activity_requires_running_orchestrator_and_positive_non_bool_pid(
    tmp_path,
    reported_state,
    pipeline_pid,
    pid_result,
    expected,
    checked,
):
    write_json(
        tmp_path / "status/ms_full_v2_classification.json",
        {"state": "classifying", "updated_at": "2026-07-15T12:00:00Z"},
    )
    write_json(
        tmp_path / "status/ms_full_v2_orchestrator.json",
        {"state": reported_state, "pipeline_pid": pipeline_pid},
    )
    seen = []

    activity, _warnings = require_monitor().build_activity(
        tmp_path,
        ("ms",),
        pid_checker=lambda pid: seen.append(pid) or pid_result,
    )

    assert activity[0]["state"] == expected
    assert seen == checked


def test_activity_rejects_invalid_or_out_of_range_numeric_fields(tmp_path):
    write_json(
        tmp_path / "status/msom_full_v2_download.json",
        {
            "state": "running",
            "done": True,
            "total": -1,
            "year": 2200,
            "month": 13,
            "updated_at": "2026-07-15T12:00:00Z",
        },
    )
    write_json(
        tmp_path / "status/poms_full_v2_download.json",
        {
            "state": "running",
            "done": 5,
            "total": 3,
            "year": 2026,
            "month": 7,
            "updated_at": "2026-07-15T12:01:00Z",
        },
    )

    activity, warnings = require_monitor().build_activity(
        tmp_path, ("msom", "poms")
    )
    by_journal = {item["journal"]: item for item in activity}

    assert {
        key: by_journal["msom"][key]
        for key in ("done", "total", "year", "month")
    } == dict.fromkeys(("done", "total", "year", "month"))
    assert by_journal["poms"]["done"] is None
    assert by_journal["poms"]["total"] == 3
    assert warnings == []


def test_activity_account_projection_rejects_unsafe_values(tmp_path):
    secret = "TOP-SECRET-/private/account.json"
    write_json(
        tmp_path / "status/ms_full_v2_classification.json",
        {"state": "classifying", "updated_at": "2026-07-15T12:00:00Z"},
    )
    write_json(
        tmp_path / "status/ms_full_v2_accounts.json",
        {
            "current_account": "primary",
            "accounts": {
                "primary": {
                    "state": {"error": secret},
                    "blocked_until": secret,
                    "calls": True,
                    "input_tokens": -1,
                    "quota": 2**60,
                    "usage": {
                        "usage": {
                            "input_tokens": -5,
                            "output_tokens": True,
                        },
                        "total_cost_usd": -1.0,
                    },
                    "error": secret,
                    "path": secret,
                }
            },
        },
    )

    activity, warnings = require_monitor().build_activity(tmp_path, ("ms",))

    assert activity[0]["account"] == "primary"
    assert activity[0]["accounts"] == {"primary": {}}
    assert secret not in json.dumps(activity)
    assert warnings == []


def test_activity_corrupt_file_warning_is_scoped_and_other_journal_survives(
    tmp_path,
):
    corrupt = tmp_path / "status/msom_full_v2_download.json"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_text("TOP-SECRET invalid json", encoding="utf-8")
    write_json(
        tmp_path / "status/poms_full_v2_download.json",
        {
            "state": "complete",
            "done": 9,
            "total": 9,
            "updated_at": "2026-07-15T12:00:00Z",
        },
    )

    activity, warnings = require_monitor().build_activity(
        tmp_path, ("msom", "poms")
    )

    assert [item["journal"] for item in activity] == ["poms"]
    assert warnings == [
        "msom_full_v2_download.json: activity status is unreadable"
    ]
    assert "TOP-SECRET" not in json.dumps(warnings)
    assert str(tmp_path) not in json.dumps(warnings)


def test_activity_rejects_direct_status_file_symlink(tmp_path):
    secret = "TOPSECRETEXTERNAL"
    external = tmp_path / "private/external.json"
    write_json(
        external,
        {
            "state": secret,
            "done": 1,
            "total": 1,
            "updated_at": "2026-07-15T12:00:00Z",
        },
    )
    status_path = tmp_path / "status/msom_full_v2_download.json"
    status_path.parent.mkdir(parents=True)
    status_path.symlink_to(external)

    activity, warnings = require_monitor().build_activity(tmp_path, ("msom",))

    assert activity == []
    assert warnings == [
        "msom_full_v2_download.json: activity status is unreadable"
    ]
    assert secret not in json.dumps([activity, warnings])
    assert str(external) not in json.dumps(warnings)


def test_activity_rejects_symlinked_status_directory(tmp_path):
    secret = "TOPSECRETSTATUSDIR"
    external_status = tmp_path / "private/status"
    write_json(
        external_status / "msom_full_v2_download.json",
        {
            "state": secret,
            "done": 1,
            "total": 1,
            "updated_at": "2026-07-15T12:00:00Z",
        },
    )
    (tmp_path / "status").symlink_to(external_status, target_is_directory=True)

    activity, warnings = require_monitor().build_activity(tmp_path, ("msom",))

    assert activity == []
    assert warnings == [
        "msom_full_v2_download.json: activity status is unreadable"
    ]
    assert secret not in json.dumps([activity, warnings])
    assert str(external_status) not in json.dumps(warnings)


def test_activity_rejects_file_swapped_to_symlink_before_open(
    tmp_path,
    monkeypatch,
):
    monitor = require_monitor()
    secret = "TOPSECRETRACE"
    status_path = tmp_path / "status/msom_full_v2_download.json"
    write_json(
        status_path,
        {
            "state": "safe",
            "done": 0,
            "total": 1,
            "updated_at": "2026-07-15T12:00:00Z",
        },
    )
    external = tmp_path / "private/external.json"
    write_json(
        external,
        {
            "state": secret,
            "done": 1,
            "total": 1,
            "updated_at": "2026-07-15T12:01:00Z",
        },
    )
    original_open = os.open
    swapped = False

    def racing_open(path, flags, *args, **kwargs):
        nonlocal swapped
        if (
            not swapped
            and kwargs.get("dir_fd") is not None
            and os.fspath(path) == status_path.name
        ):
            status_path.unlink()
            status_path.symlink_to(external)
            swapped = True
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(monitor.os, "open", racing_open)

    activity, warnings = monitor.build_activity(tmp_path, ("msom",))

    assert swapped is True
    assert activity == []
    assert warnings == [
        "msom_full_v2_download.json: activity status is unreadable"
    ]
    assert secret not in json.dumps([activity, warnings])
    assert str(external) not in json.dumps(warnings)


def test_activity_reads_fresh_atomically_replaced_status_file(tmp_path):
    status_path = tmp_path / "status/msom_full_v2_download.json"
    write_json(
        status_path,
        {
            "state": "running",
            "done": 1,
            "total": 2,
            "updated_at": "2026-07-15T12:00:00Z",
        },
    )

    first, first_warnings = require_monitor().build_activity(
        tmp_path, ("msom",)
    )
    replacement = status_path.with_suffix(".replacement")
    write_json(
        replacement,
        {
            "state": "complete",
            "done": 2,
            "total": 2,
            "updated_at": "2026-07-15T12:01:00Z",
        },
    )
    replacement.replace(status_path)
    second, second_warnings = require_monitor().build_activity(
        tmp_path, ("msom",)
    )

    assert first[0]["done"] == 1
    assert first[0]["reported_state"] == "running"
    assert second[0]["done"] == 2
    assert second[0]["reported_state"] == "complete"
    assert first_warnings == second_warnings == []


def test_activity_does_not_build_snapshot_or_scan_result_filenames(
    tmp_path,
    monkeypatch,
):
    write_json(
        tmp_path / "status/msom_full_v2_download.json",
        {"state": "running", "done": 1, "total": 2},
    )

    def forbidden(*_args, **_kwargs):
        raise AssertionError("activity must only project small status files")

    monitor = require_monitor()
    monkeypatch.setattr(monitor, "build_snapshot", forbidden)
    monkeypatch.setattr(Path, "glob", forbidden)

    activity, warnings = monitor.build_activity(tmp_path, ("msom",))

    assert activity[0]["journal"] == "msom"
    assert warnings == []


class StaticOverviewCache:
    def __init__(self, snapshot):
        self.value = snapshot
        self.calls = 0

    def snapshot(self):
        self.calls += 1
        return self.value


class StaticQuotaCache:
    def __init__(self, snapshot):
        self.value = snapshot
        self.calls = 0

    def snapshot(self):
        self.calls += 1
        return self.value


def overview_cache_value(*, journal="msom"):
    labels = {
        "stylized_core": 1,
        "hybrid": 0,
        "legacy_stylized": 0,
        "not_stylized": 1,
        "uncertain": 0,
    }
    journal_row = {
        "key": journal,
        "name": journal.upper(),
        "papers": 2,
        "full_text": 1,
        "classified": 2,
        "pending": 0,
        "labels": dict(labels),
        "download_unresolved": 1,
    }
    return {
        "schema_version": "overview-v1",
        "generated_at": "2026-07-15T12:00:00Z",
        "summary_state": "ready",
        "aggregate": {
            "papers": 2,
            "full_text": 1,
            "classified": 2,
            "pending": 0,
            "labels": dict(labels),
            "download_unresolved": 1,
        },
        "journals": [journal_row],
        "activity": [],
        "data_warnings": ["catalog warning"],
    }


def test_overview_payload_deepcopies_cache_and_isolates_activity_failure(
    tmp_path,
):
    cached = overview_cache_value()
    cache = StaticOverviewCache(cached)
    corrupt = tmp_path / "status/msom_full_v2_download.json"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_text("TOP-SECRET /private/status.json", encoding="utf-8")

    payload = require_monitor().build_overview_payload(cache, tmp_path)

    assert payload["aggregate"] == cached["aggregate"]
    assert payload["journals"] == cached["journals"]
    assert payload["activity"] == []
    assert payload["activity_state"] == "unavailable"
    assert payload["data_warnings"] == [
        "catalog warning",
        "msom_full_v2_download.json: activity status is unreadable",
    ]
    assert cached["activity"] == []
    assert cached["data_warnings"] == ["catalog warning"]
    assert "TOP-SECRET" not in json.dumps(payload)
    assert str(tmp_path) not in json.dumps(payload)

    payload["aggregate"]["labels"]["stylized_core"] = 99
    payload["journals"][0]["labels"]["stylized_core"] = 88
    payload["data_warnings"].append("caller mutation")
    assert cached["aggregate"]["labels"]["stylized_core"] == 1
    assert cached["journals"][0]["labels"]["stylized_core"] == 1
    assert cached["data_warnings"] == ["catalog warning"]
    assert cache.calls == 1


def test_overview_payload_composes_fresh_activity_without_mutating_cache(
    tmp_path,
):
    cached = overview_cache_value()
    cache = StaticOverviewCache(cached)
    status_path = tmp_path / "status/msom_full_v2_download.json"
    write_json(
        status_path,
        {
            "state": "running",
            "done": 1,
            "total": 2,
            "updated_at": "2026-07-15T12:00:00Z",
        },
    )

    first = require_monitor().build_overview_payload(cache, tmp_path)
    write_json(
        status_path,
        {
            "state": "complete",
            "done": 2,
            "total": 2,
            "updated_at": "2026-07-15T12:01:00Z",
        },
    )
    second = require_monitor().build_overview_payload(cache, tmp_path)

    assert first["activity"][0]["done"] == 1
    assert first["activity"][0]["reported_state"] == "running"
    assert first["activity_state"] == "ready"
    assert second["activity"][0]["done"] == 2
    assert second["activity"][0]["reported_state"] == "complete"
    assert second["activity_state"] == "ready"
    assert cached["activity"] == []
    assert cached["data_warnings"] == ["catalog warning"]
    assert cache.calls == 2


def test_overview_payload_composes_primary_quota_without_mutating_caches(
    tmp_path,
):
    cached = overview_cache_value(journal="ms")
    overview_cache = StaticOverviewCache(cached)
    quota = {
        "account": "primary",
        "display_name": "Claude1",
        "state": "ready",
        "last_attempt_at": "2026-07-20T12:00:00+00:00",
        "last_success_at": "2026-07-20T12:00:00+00:00",
        "windows": {
            "five_hour": {
                "used_percent": 27.25,
                "remaining_percent": 72.75,
                "resets_at": "2026-07-20T18:00:00+00:00",
            },
            "seven_day": {
                "used_percent": 61.0,
                "remaining_percent": 39.0,
                "resets_at": "2026-07-26T15:00:00+00:00",
            },
        },
        "error": None,
    }
    quota_cache = StaticQuotaCache(quota)

    payload = require_monitor().build_overview_payload(
        overview_cache,
        tmp_path,
        quota_cache=quota_cache,
    )

    assert payload["quota"] == quota
    assert overview_cache.calls == 1
    assert quota_cache.calls == 1
    assert "quota" not in cached
    payload["quota"]["state"] = "caller mutation"
    assert quota["state"] == "ready"


def test_overview_payload_rejects_fifo_activity_without_blocking_or_losing_corpus(
    tmp_path,
    monkeypatch,
):
    monitor = require_monitor()
    cached = overview_cache_value()
    cache = StaticOverviewCache(cached)
    status_path = tmp_path / "status/msom_full_v2_download.json"
    status_path.parent.mkdir(parents=True)
    os.mkfifo(status_path)
    original_open = os.open
    child_open_started = threading.Event()
    finished = threading.Event()
    result = {}

    def tracked_open(path, flags, *args, **kwargs):
        if (
            kwargs.get("dir_fd") is not None
            and os.fspath(path) == status_path.name
        ):
            child_open_started.set()
        return original_open(path, flags, *args, **kwargs)

    def build_payload():
        try:
            result["payload"] = monitor.build_overview_payload(cache, tmp_path)
        except BaseException as error:
            result["error"] = error
        finally:
            finished.set()

    monkeypatch.setattr(monitor.os, "open", tracked_open)
    thread = threading.Thread(target=build_payload, daemon=True)
    thread.start()
    assert child_open_started.wait(timeout=1)

    completed_quickly = finished.wait(timeout=0.25)
    if not completed_quickly:
        writer_fd = original_open(status_path, os.O_RDWR | os.O_NONBLOCK)
        os.close(writer_fd)
    assert finished.wait(timeout=1)
    thread.join(timeout=1)

    assert completed_quickly is True
    assert "error" not in result
    payload = result["payload"]
    assert payload["aggregate"] == cached["aggregate"]
    assert payload["journals"] == cached["journals"]
    assert payload["activity"] == []
    assert payload["activity_state"] == "unavailable"
    assert payload["data_warnings"] == [
        "catalog warning",
        "msom_full_v2_download.json: activity status is unreadable",
    ]
    assert str(tmp_path) not in json.dumps(payload["data_warnings"])


def test_overview_payload_marks_genuinely_empty_activity_ready(tmp_path):
    cached = overview_cache_value()
    payload = require_monitor().build_overview_payload(
        StaticOverviewCache(cached),
        tmp_path,
    )

    assert payload["activity"] == []
    assert payload["activity_state"] == "ready"
    assert payload["data_warnings"] == ["catalog warning"]


def request(server, method, path):
    connection = http.client.HTTPConnection(
        server.server_address[0], server.server_address[1], timeout=2
    )
    try:
        connection.request(method, path)
        response = connection.getresponse()
        body = response.read()
        return response.status, dict(response.getheaders()), body
    finally:
        connection.close()


def running_server(root):
    monitor = require_monitor()
    server = monitor.create_server(
        root=root,
        host="127.0.0.1",
        port=0,
        quota_cache=StaticQuotaCache(monitor._empty_quota_snapshot()),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_overview_cache_seed_failure_does_not_crash_http(tmp_path):
    repository = FakeOverviewRepository()
    repository.cheap_error = RuntimeError("TOP-SECRET /private/seed.json")
    repository.signature_error = RuntimeError("TOP-SECRET /private/scan.json")
    cache, _repository, jobs, _clock = make_overview_cache(repository)
    server, thread = running_server(tmp_path)
    server.overview_summary_cache = cache
    try:
        status, headers, body = request(server, "GET", "/api/overview")
        payload = json.loads(body)

        assert status == 200
        assert headers["Content-Type"] == "application/json; charset=utf-8"
        assert payload["summary_state"] == "computing"
        assert payload["aggregate"]["papers"] is None
        assert payload["journals"] == []
        assert payload["activity_state"] == "ready"
        assert payload["data_warnings"] == [
            "overview seed failed",
            "overview input scan failed",
        ]
        assert jobs == []
        assert "TOP-SECRET" not in body.decode("utf-8")
        assert "/private/" not in body.decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_snapshot_aggregates_lanes_results_accounts_and_failures(tmp_path):
    monitor = require_monitor()
    write_json(
        tmp_path / "status/ms_full_v2_orchestrator.json",
        {
            "state": "running",
            "pipeline_pid": os.getpid(),
            "run_id": "run-7",
            "updated_at": "2026-07-14T22:30:00+08:00",
        },
    )
    write_json(
        tmp_path / "status/ms_full_v2_download.json",
        {"state": "running", "done": 7, "total": 10, "doi": "10.1/a"},
    )
    write_json(
        tmp_path / "status/ms_full_v2_classification.json",
        {
            "state": "classifying",
            "year": 2015,
            "month": 2,
            "completed_month": 1,
            "total_month": 3,
        },
    )
    account_payload = {
        "state": "running",
        "current_account": "primary",
        "last_account": "secondary",
        "accounts": {
            "primary": {
                "state": "blocked",
                "blocked_until": "2026-07-15T01:50:00+08:00",
                "calls": 4,
                "input_tokens": 120,
                "output_tokens": 60,
            },
            "secondary": {
                "state": "available",
                "blocked_until": None,
                "calls": 2,
                "input_tokens": 80,
                "output_tokens": 40,
            },
        },
        "recent_events": [
            {"event": "quota", "account": "primary"},
            {"event": "selected", "account": "secondary"},
        ],
    }
    write_json(tmp_path / "status/ms_full_v2_accounts.json", account_payload)
    failures = [
        {
            "doi": "10.1/fail",
            "title": "Missing Paper",
            "reason": "ebsco_exact_not_found",
        }
    ]
    write_json(
        tmp_path / "status/ms_full_v2_download_failures.json",
        {"failed": failures},
    )
    install_result(
        tmp_path,
        "2015-01",
        [
            {"doi": "10.1/a", "label": "stylized_core"},
            {"doi": "10.1/b", "label": "not_stylized"},
        ],
    )
    install_result(
        tmp_path,
        "2015-02",
        [
            {"doi": "10.1/c", "label": "hybrid"},
            {"doi": "10.1/d", "label": "uncertain"},
            {"doi": "10.1/e", "label": "not_stylized"},
        ],
    )

    snapshot = monitor.build_snapshot(tmp_path)

    assert snapshot["run"] == {
        "state": "running",
        "reported_state": "running",
        "pipeline_pid": os.getpid(),
        "pipeline_alive": True,
        "is_running": True,
        "run_id": "run-7",
        "updated_at": "2026-07-14T22:30:00+08:00",
    }
    assert snapshot["download"]["done"] == 7
    assert snapshot["download"]["total"] == 10
    assert snapshot["classification"]["counts"] == {
        "stylized_core": 1,
        "hybrid": 1,
        "not_stylized": 2,
        "uncertain": 1,
    }
    assert snapshot["classification"]["total_classified"] == 5
    assert snapshot["classification"]["result_files"] == 2
    assert snapshot["classification"]["target_total"] == 10
    assert snapshot["accounts"] == {
        "state": "running",
        "current_account": "primary",
        "last_account": None,
        "accounts": {"primary": account_payload["accounts"]["primary"]},
        "recent_events": [{"event": "quota", "account": "primary"}],
    }
    assert snapshot["failures"] == failures
    assert snapshot["warnings"] == []
    assert snapshot["server_time"].endswith("+00:00")


def test_status_snapshot_allowlists_every_external_status_payload(tmp_path):
    monitor = require_monitor()
    secret = "TOP-SECRET-/private/credential"
    write_json(
        tmp_path / "status/ms_full_v2_orchestrator.json",
        {
            "state": "interrupted",
            "pipeline_pid": os.getpid(),
            "secret": secret,
        },
    )
    download = {
        "state": "running",
        "reason": "downloading",
        "done": 1,
        "total": 2,
        "doi": "10.1/current",
        "title": "Current paper",
        "year": 2026,
        "month": 7,
        "updated_at": "2026-07-15T00:00:00Z",
    }
    write_json(
        tmp_path / "status/ms_full_v2_download.json",
        {**download, "pdf_path": secret, "unknown": {"token": secret}},
    )
    classification = {
        "state": "classifying",
        "year": 2026,
        "month": 7,
        "completed_month": 2,
        "total_month": 3,
        "updated_at": "2026-07-15T00:00:00Z",
    }
    write_json(
        tmp_path / "status/ms_full_v2_classification.json",
        {**classification, "checkpoint_path": secret, "api_key": secret},
    )
    account = {
        "state": "available",
        "blocked_until": None,
        "attempts": 3,
        "calls": 2,
        "success": 2,
        "quota": 1,
        "transient": 0,
        "auth": 0,
        "permanent": 0,
        "usage": {
            "usage": {
                "input_tokens": 11,
                "output_tokens": 7,
                "cache_creation_input_tokens": 5,
                "cache_read_input_tokens": 3,
                "iterations": [{"prompt": secret}],
            },
            "modelUsage": {
                "sonnet": {
                    "inputTokens": 11,
                    "outputTokens": 7,
                    "cacheCreationInputTokens": 5,
                    "cacheReadInputTokens": 3,
                    "secret": secret,
                }
            },
            "total_cost_usd": 0.25,
            "transcript_path": secret,
        },
        "oauth_token": secret,
    }
    write_json(
        tmp_path / "status/ms_full_v2_accounts.json",
        {
            "state": "running",
            "current_account": "primary",
            "last_account": "secondary",
            "accounts": {"primary": account},
            "recent_events": [
                {
                    "at": "2026-07-15T00:00:00Z",
                    "state": "running",
                    "account": "primary",
                    "attempt": 2,
                    "secret": secret,
                }
            ],
            "config_path": secret,
        },
    )
    failure = {
        "doi": "10.1/fail",
        "title": "Missing",
        "year": 2026,
        "month": 7,
        "reason": "ebsco_exact_not_found",
        "transient": False,
        "attempts": 1,
        "route": "ebsco",
    }
    write_json(
        tmp_path / "status/ms_full_v2_download_failures.json",
        {"failed": [{**failure, "pdf_path": secret, "cookies": secret}]},
    )

    snapshot = monitor.build_snapshot(tmp_path)
    serialized = json.dumps(snapshot)

    assert snapshot["download"] == download
    assert {key: snapshot["classification"][key] for key in classification} == (
        classification
    )
    assert snapshot["accounts"] == {
        "state": "running",
        "current_account": "primary",
        "last_account": None,
        "accounts": {
            "primary": {
                **{
                    key: account[key]
                    for key in (
                        "state",
                        "blocked_until",
                        "attempts",
                        "calls",
                        "success",
                        "quota",
                        "transient",
                        "auth",
                        "permanent",
                    )
                },
                "usage": {
                    "usage": {
                        "input_tokens": 11,
                        "output_tokens": 7,
                        "cache_creation_input_tokens": 5,
                        "cache_read_input_tokens": 3,
                    },
                    "modelUsage": {
                        "sonnet": {
                            "inputTokens": 11,
                            "outputTokens": 7,
                            "cacheCreationInputTokens": 5,
                            "cacheReadInputTokens": 3,
                        }
                    },
                    "total_cost_usd": 0.25,
                },
            }
        },
        "recent_events": [
            {
                "at": "2026-07-15T00:00:00Z",
                "state": "running",
                "account": "primary",
                "attempt": 2,
            }
        ],
    }
    assert snapshot["failures"] == [failure]
    assert secret not in serialized
    assert "oauth_token" not in serialized
    assert "pdf_path" not in serialized


def test_orchestrator_projection_rejects_nested_secret_values(tmp_path):
    secrets = ("STATE-SECRET", "RUN-SECRET", "TIME-SECRET", "PID-SECRET")
    write_json(
        tmp_path / "status/ms_full_v2_orchestrator.json",
        {
            "state": {"password": secrets[0]},
            "pipeline_pid": {"token": secrets[3]},
            "run_id": {"api_key": secrets[1]},
            "updated_at": [secrets[2]],
        },
    )

    snapshot = require_monitor().build_snapshot(tmp_path)
    serialized = json.dumps(snapshot)

    assert snapshot["run"] == {
        "state": "unknown",
        "reported_state": "unknown",
        "pipeline_pid": None,
        "pipeline_alive": False,
        "is_running": False,
        "run_id": None,
        "updated_at": None,
    }
    assert all(secret not in serialized for secret in secrets)


def test_interrupted_orchestrator_overrides_stale_classification(tmp_path):
    monitor = require_monitor()
    write_json(
        tmp_path / "status/ms_full_v2_orchestrator.json",
        {"state": "interrupted", "pipeline_pid": os.getpid()},
    )
    write_json(
        tmp_path / "status/ms_full_v2_classification.json",
        {"state": "classifying", "updated_at": "2099-01-01T00:00:00+00:00"},
    )

    snapshot = monitor.build_snapshot(tmp_path)

    assert snapshot["run"]["state"] == "interrupted"
    assert snapshot["run"]["pipeline_alive"] is True
    assert snapshot["run"]["is_running"] is False
    assert snapshot["classification"]["state"] == "classifying"


def test_running_orchestrator_with_dead_pipeline_pid_is_stale(tmp_path):
    monitor = require_monitor()
    seen = []
    write_json(
        tmp_path / "status/ms_full_v2_orchestrator.json",
        {"state": "running", "pipeline_pid": 424242},
    )

    snapshot = monitor.build_snapshot(
        tmp_path, pid_checker=lambda pid: seen.append(pid) or False
    )

    assert seen == [424242]
    assert snapshot["run"]["reported_state"] == "running"
    assert snapshot["run"]["state"] == "stale"
    assert snapshot["run"]["pipeline_alive"] is False
    assert snapshot["run"]["is_running"] is False


def test_missing_and_invalid_status_files_degrade_to_unknown(tmp_path):
    monitor = require_monitor()
    bad = tmp_path / "status/ms_full_v2_download.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("not-json", encoding="utf-8")

    snapshot = monitor.build_snapshot(tmp_path)

    assert snapshot["run"]["state"] == "unknown"
    assert snapshot["run"]["pipeline_pid"] is None
    assert snapshot["download"] == {"state": "unknown", "done": 0, "total": 0}
    assert snapshot["classification"]["counts"] == dict.fromkeys(LABELS, 0)
    assert snapshot["classification"]["total_classified"] == 0
    assert snapshot["accounts"] == {
        "state": "unknown",
        "current_account": None,
        "last_account": None,
        "accounts": {},
        "recent_events": [],
    }
    assert snapshot["failures"] == []


def test_non_utf8_status_file_degrades_to_default(tmp_path):
    invalid = tmp_path / "status/ms_full_v2_download.json"
    invalid.parent.mkdir(parents=True)
    invalid.write_bytes(b"\xff\xfe\x00not-utf8")

    snapshot = require_monitor().build_snapshot(tmp_path)

    assert snapshot["download"] == {
        "state": "unknown",
        "done": 0,
        "total": 0,
    }


def test_session_limit_attempt_errors_raise_one_warning_per_record(tmp_path):
    monitor = require_monitor()
    install_result(
        tmp_path,
        "2015-01",
        [
            {
                "doi": "10.1/a",
                "label": "uncertain",
                "attempt_errors": {
                    "judge_a": "You've hit your SESSION LIMIT; resets 1:50am",
                    "judge_b": "RuntimeError: session limit reached again",
                },
            },
            {
                "doi": "10.1/b",
                "label": "uncertain",
                "attempt_errors": {"judge_a": "evidence_validation_failed"},
            },
        ],
    )

    snapshot = monitor.build_snapshot(tmp_path)

    assert snapshot["classification"]["contaminated_count"] == 1
    assert snapshot["warnings"] == [
        {
            "code": "session_limit_contamination",
            "count": 1,
            "message": "1 classified record contains a session-limit transport error.",
        }
    ]


def test_result_summary_cache_reuses_unchanged_files_and_reloads_atomic_replace(
    tmp_path,
    monkeypatch,
):
    monitor = require_monitor()
    install_result(
        tmp_path,
        "2015-01",
        [{"doi": "10.1/a", "label": "stylized_core"}],
    )
    replaced = tmp_path / "results_v2/classifier-v2.0.0/ms/2015-02.json"
    install_result(
        tmp_path,
        "2015-02",
        [{"doi": "10.1/b", "label": "not_stylized"}],
    )
    loads = Counter()
    original_loader = monitor._load_json

    def counting_loader(path, default):
        if "results_v2" in path.parts:
            loads[path.name] += 1
        return original_loader(path, default)

    monkeypatch.setattr(monitor, "_load_json", counting_loader)
    server, thread = running_server(tmp_path)
    try:
        assert isinstance(server.result_summary_cache, monitor.ResultSummaryCache)
        first = json.loads(request(server, "GET", "/api/status")[2])
        second = json.loads(request(server, "GET", "/api/status")[2])

        assert second["classification"] == first["classification"]
        assert loads == Counter({"2015-01.json": 1, "2015-02.json": 1})

        replacement = replaced.with_suffix(".replacement")
        replacement.write_text(
            json.dumps(
                {
                    "year": 2015,
                    "month": 2,
                    "total_metadata": 2,
                    "all": [
                        {"doi": "10.1/b", "label": "not_stylized"},
                        {"doi": "10.1/c", "label": "hybrid"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        replacement.replace(replaced)

        third = json.loads(request(server, "GET", "/api/status")[2])

        assert third["classification"]["total_classified"] == 3
        assert third["classification"]["counts"]["hybrid"] == 1
        assert loads == Counter({"2015-02.json": 2, "2015-01.json": 1})
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_result_summary_cache_reloads_same_size_mtime_inode_replacement(tmp_path):
    monitor = require_monitor()
    path = tmp_path / "result.json"
    initial = json.dumps(
        {
            "total_metadata": 1,
            "all": [{"label": "hybrid", "padding": "abc"}],
        }
    ).encode()
    replaced = json.dumps(
        {
            "total_metadata": 1,
            "all": [{"label": "uncertain", "padding": ""}],
        }
    ).encode()
    assert len(initial) == len(replaced)
    path.write_bytes(initial)
    cache = monitor.ResultSummaryCache()

    first = cache.summarize(path)
    original = path.stat()
    replacement = path.with_suffix(".replacement")
    replacement.write_bytes(replaced)
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(path)
    current = path.stat()
    assert (current.st_size, current.st_mtime_ns) == (
        original.st_size,
        original.st_mtime_ns,
    )
    assert (current.st_dev, current.st_ino) != (
        original.st_dev,
        original.st_ino,
    )

    second = cache.summarize(path)

    assert first["counts"]["hybrid"] == 1
    assert second["counts"]["hybrid"] == 0
    assert second["counts"]["uncertain"] == 1


def test_result_summary_cache_retries_if_file_changes_during_load(
    tmp_path,
    monkeypatch,
):
    monitor = require_monitor()
    path = tmp_path / "result.json"
    initial = json.dumps(
        {"total_metadata": 1, "all": [{"label": "hybrid"}]}
    ).encode()
    replaced = json.dumps(
        {"total_metadata": 1, "all": [{"label": "uncertain"}]}
    ).encode()
    path.write_bytes(initial)
    replacement = path.with_suffix(".replacement")
    replacement.write_bytes(replaced)
    original_loader = monitor._load_json
    loads = 0

    def racing_loader(selected, default):
        nonlocal loads
        loads += 1
        payload = original_loader(selected, default)
        if loads == 1:
            replacement.replace(path)
        return payload

    monkeypatch.setattr(monitor, "_load_json", racing_loader)

    summary = monitor.ResultSummaryCache().summarize(path)

    assert loads == 2
    assert summary["counts"]["hybrid"] == 0
    assert summary["counts"]["uncertain"] == 1


def test_result_summary_cache_abstains_after_two_unstable_loads(
    tmp_path,
    monkeypatch,
):
    monitor = require_monitor()
    path = tmp_path / "result.json"
    path.write_text(
        json.dumps({"all": [{"label": "hybrid"}]}),
        encoding="utf-8",
    )
    replacements = []
    for index, label in enumerate(("uncertain", "not_stylized"), start=1):
        replacement = tmp_path / f"replacement-{index}"
        replacement.write_text(
            json.dumps({"all": [{"label": label}]}),
            encoding="utf-8",
        )
        replacements.append(replacement)
    original_loader = monitor._load_json
    loads = 0

    def racing_loader(selected, default):
        nonlocal loads
        payload = original_loader(selected, default)
        replacements[loads].replace(path)
        loads += 1
        return payload

    monkeypatch.setattr(monitor, "_load_json", racing_loader)

    summary = monitor.ResultSummaryCache().summarize(path)

    assert loads == 2
    assert summary == monitor.summarize_result_payload({})


def test_snapshot_uses_configured_classifier_namespace(tmp_path, monkeypatch):
    monitor = require_monitor()
    monkeypatch.setattr(
        monitor,
        "CLASSIFIER_VERSION",
        "classifier-v-test",
        raising=False,
    )
    write_json(
        tmp_path / "results_v2/classifier-v-test/ms/2026-01.json",
        {
            "total_metadata": 1,
            "all": [{"doi": "10.1/current", "label": "hybrid"}],
        },
    )
    install_result(
        tmp_path,
        "2026-02",
        [{"doi": "10.1/stale", "label": "not_stylized"}],
    )

    snapshot = monitor.build_snapshot(tmp_path)

    assert snapshot["classification"]["total_classified"] == 1
    assert snapshot["classification"]["counts"] == {
        "stylized_core": 0,
        "hybrid": 1,
        "not_stylized": 0,
        "uncertain": 0,
    }


@pytest.mark.parametrize(
    ("path", "current"),
    (("/", "/"), ("/papers", "/papers"), ("/downloads", "/downloads")),
)
def test_html_routes_share_accessible_navigation_and_landmarks(
    tmp_path,
    path,
    current,
):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", path)
        html = body.decode("utf-8")
        semantics = PageSemantics()
        semantics.feed(html)

        assert status == 200
        assert semantics.nav_links == ["/", "/papers", "/downloads"]
        assert semantics.current_links == [current]
        assert semantics.main_count == 1
        assert semantics.visible_status_regions >= 1
        assert semantics.inline_handlers == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_overview_renders_global_corpus_atlas_contract(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/")
        html = body.decode("utf-8")
        script = embedded_script(html)
        semantics = PageSemantics()
        semantics.feed(html)

        assert status == 200
        assert {
            "overview-status",
            "atlas-heading",
            "atlas-updated",
            "atlas-headline",
            "coverage-body",
            "configured-empty",
            "gaps-heading",
            "gap-summary",
            "activity-heading",
            "activity-summary",
            "activity-state",
            "activity-details",
            "overview-warnings",
        } <= semantics.ids
        assert "/api/overview" in html
        assert "setInterval(refreshOverview, 5000)" in html
        assert "Corpus atlas" in html
        assert '<table class="coverage-table"' in html
        assert "<caption>Cross-journal corpus coverage</caption>" in html
        assert html.count('scope="col"') == 8
        assert "Coverage gaps" in html
        assert "Current classification" in html
        assert "System details" in html
        assert "/api/status" not in script
        assert "/api/catalog" not in script
        assert "Live telemetry · Management Science (MS) only" not in html
        assert "Download exception ledger" not in html
        assert "local files" not in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_overview_exposes_primary_only_progress_and_quota_toolbar():
    html = require_monitor().render_page("overview")
    script = embedded_script(html)
    semantics = PageSemantics()
    semantics.feed(html)

    assert {
        "run-toolbar",
        "activity-heading",
        "activity-state",
        "activity-summary",
        "activity-details",
        "run-journal",
        "run-period",
        "run-stage",
        "run-progress-value",
        "run-progress",
        "quota-heading",
        "quota-state",
        "quota-five-hour-value",
        "quota-five-hour-meter",
        "quota-five-hour-reset",
        "quota-seven-day-value",
        "quota-seven-day-meter",
        "quota-seven-day-reset",
        "quota-updated",
    } <= semantics.ids
    assert "Claude1 quota" in html
    assert "Claude2" not in html
    assert "secondary" not in script
    assert "Object.entries(accounts)" not in script
    assert 'aria-label="Current classification progress"' in html
    assert 'aria-label="Claude1 five-hour quota remaining"' in html
    assert 'aria-label="Claude1 seven-day quota remaining"' in html
    assert "@media (max-width: 850px)" in html
    assert "@media (max-width: 520px)" in html


def test_overview_quota_projection_preserves_unknown_and_remaining_semantics():
    script = embedded_script(require_monitor().render_page("overview"))
    helper = marked_javascript(script, "quotaProjection")
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is unavailable")
    check = helper + r"""
let value=quotaProjection({remaining_percent:72.75,resets_at:'2026-07-20T18:00:00+00:00'});
if(value.remaining!==72.75)process.exit(1);
if(value.label!=='72.8% remaining')process.exit(2);
if(value.resetsAt!=='2026-07-20T18:00:00+00:00')process.exit(3);
if(quotaProjection({remaining_percent:null,resets_at:null})!==null)process.exit(4);
if(quotaProjection({remaining_percent:101,resets_at:'x'})!==null)process.exit(5);
"""
    result = subprocess.run(
        [node, "-e", check],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_overview_removes_only_task4_orphaned_css_selectors(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/")
        html = body.decode("utf-8")
        css = html.split("<style>", 1)[1].split("</style>", 1)[0]

        def has_exact_selector(source, selector):
            return re.search(
                rf"(?m)(?:^|[{{}},])\s*{re.escape(selector)}\s*(?=[,{{])",
                source,
            ) is not None

        dead_selectors = {
            ".spine-label",
            ".spine-value",
            ".panel",
            ".grid",
            ".wide",
            ".big",
            ".sub",
            ".progress-meta",
            ".bar",
            ".fill",
            ".download .fill",
            ".account-rail",
            ".account",
            ".account.active",
            ".account-name",
            ".account-state",
            ".metrics",
            ".metric small",
            ".metric b",
            ".track",
            ".arrow",
            ".labels",
            ".label",
            ".label span",
            ".label b",
            ".summary-grid",
            ".summary-metric",
            ".summary-metric span",
            ".summary-metric b",
            ".boundary",
            ".catalog-list",
            ".catalog-card",
            ".catalog-card header",
            ".row>div",
            ".reason",
        }
        remaining_dead = {
            selector
            for selector in dead_selectors
            if has_exact_selector(css, selector)
        }

        assert status == 200
        assert remaining_dead == set()
        for selector in (
            ".warning-box",
            ".instruction",
            ".paper-list",
            ".download-list",
            ".run-toolbar",
            ".quota-window",
            ".claude1-details",
            ".judge-grid",
            ".ledger-grid",
        ):
            assert has_exact_selector(css, selector), selector

        media_850 = css.split("@media (max-width: 850px)", 1)[1].split(
            "@media (max-width: 520px)", 1
        )[0]
        media_520 = css.split("@media (max-width: 520px)", 1)[1].split(
            "@media (prefers-reduced-motion: reduce)", 1
        )[0]
        assert has_exact_selector(media_850, ".judge-grid")
        assert has_exact_selector(media_850, ".ledger-grid")
        assert has_exact_selector(media_520, ".ledger-grid")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_papers_route_exposes_month_scope_and_lazy_details(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(
            server,
            "GET",
            "/papers?journal=ms&year=2026&month=1",
        )
        html = body.decode("utf-8")
        semantics = PageSemantics()
        semantics.feed(html)

        assert status == 200
        assert {
            "papers-journal",
            "papers-year",
            "papers-month",
            "papers-status",
            "papers-issue-title",
            "papers-issue-summary",
            "papers-results",
        } <= semantics.ids
        assert "/api/catalog" in html
        assert "/api/papers?" in html
        assert "/api/paper?" in html
        assert "history.replaceState" in html
        assert "document.createElement('details')" in html
        assert "addEventListener('toggle'" in html
        assert "正在载入论文" in html
        assert "本期没有可显示的论文" in html
        assert "无法载入论文" in html
        assert "supporting_evidence" in html
        assert "opposing_evidence" in html
        assert "textContent" in html
        assert "page_text" not in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize(
    ("path", "expected_usages"),
    (
        ("/papers", ("displayTitle(row.title",)),
        ("/downloads", ("displayTitle(row.title",)),
    ),
)
def test_titles_use_safe_explicit_plain_text_normalization(
    tmp_path,
    path,
    expected_usages,
):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", path)
        script = embedded_script(body.decode("utf-8"))

        assert status == 200
        assert "innerHTML" not in script
        assert "DOMParser" not in script
        assert "textContent" in script
        for usage in expected_usages:
            assert usage in script

        helper = marked_javascript(script, "displayTitle")
        node = shutil.which("node")
        if node is None:
            pytest.skip("node is unavailable")
        check = helper + r"""
if(displayTitle('<i>M&amp;SOM</i>')!=='M&SOM')process.exit(1);
if(displayTitle('T<scp>ail</scp><sup>2</sup><sub>x</sub>')!=='Tail2x')process.exit(2);
if(displayTitle('A &#38; B &#x3E; C')!=='A & B > C')process.exit(3);
if(displayTitle('&lt;i&gt;literal&lt;/i&gt;')!=='<i>literal</i>')process.exit(4);
const unknown='<img src=x onerror=globalThis.titleExecuted=1>';
globalThis.titleExecuted=0;
if(displayTitle(unknown)!==unknown)process.exit(5);
if(globalThis.titleExecuted!==0)process.exit(6);
if(displayTitle('', 'Fallback')!=='Fallback')process.exit(7);
"""
        result = subprocess.run(
            [node, "-e", check],
            capture_output=True,
            check=False,
            text=True,
        )
        assert result.returncode == 0, result.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_paper_summary_aria_label_is_short_and_excludes_reason(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/papers")
        script = embedded_script(body.decode("utf-8"))
        render_paper = script.split("function renderPaper", 1)[1].split(
            "async function loadPapers", 1
        )[0]

        assert status == 200
        aria_line = next(
            line
            for line in render_paper.splitlines()
            if "summary.setAttribute('aria-label'" in line
        )
        assert "cleanTitle" in aria_line
        assert "row.doi" not in aria_line
        assert "downloadLabel" in aria_line
        assert "classLabel" in aria_line
        assert "reason_summary" not in aria_line
        assert "final_reason" not in aria_line
        assert "row.reason_summary" in render_paper
        assert "row.doi" not in render_paper
        assert "classification.source" not in render_paper
        assert "row.final_reason" not in render_paper
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_papers_issue_counts_use_an_exact_label_whitelist(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/papers")
        script = embedded_script(body.decode("utf-8"))

        assert status == 200
        helper = marked_javascript(script, "issueCounts")
        node = shutil.which("node")
        if node is None:
            pytest.skip("node is unavailable")
        check = helper + r"""
const rows=[
  {classification:{state:'classified',label:'stylized_core'},download:{state:'downloaded'}},
  {classification:{state:'classified',label:'stylized'},download:{state:'recovered'}},
  {classification:{state:'pending',label:null},download:{state:'pending'}},
  {classification:{state:'classified',label:'papers'},download:{state:'downloaded'}},
  {classification:{state:'classified',label:'__proto__'},download:{state:'downloaded'}}
];
const counts=issueCounts(rows);
if(counts.papers!==5)process.exit(1);
if(counts.stylized_core!==1)process.exit(2);
if(counts.legacy_stylized!==1)process.exit(3);
if(counts.pending!==1)process.exit(4);
if(counts.pdfs!==4)process.exit(5);
if(Object.prototype.hasOwnProperty.call(counts,'__proto__'))process.exit(6);
"""
        result = subprocess.run(
            [node, "-e", check],
            capture_output=True,
            check=False,
            text=True,
        )
        assert result.returncode == 0, result.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_papers_use_compact_direct_child_rows_and_nested_audit(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/papers")
        html = body.decode("utf-8")
        script = embedded_script(html)
        css = html.split("<style>", 1)[1].split("</style>", 1)[0]
        render_detail = script.split("function renderDetail", 1)[1].split(
            "function renderPaper", 1
        )[0]

        assert status == 200
        assert re.search(
            r"\.paper-row\s*>\s*summary\s*\{[^}]*min-height:\s*68px;",
            css,
        )
        assert ".paper-row summary {" not in css
        assert re.search(
            r"(?m)(?:^|[{,}])\s*\.paper-meta\s*(?=[,{])", css
        ) is None
        assert ".download-meta" in css
        assert "audit.className='audit-disclosure'" in render_detail
        assert "auditSummary.textContent='查看审计证据'" in render_detail
        assert "该记录没有结构化审计证据" in render_detail
        assert "source.evidence_valid!==null" in render_detail
        assert "source.abstained!==null" in render_detail
        audit_append = render_detail.split("const auditBody", 1)[1]
        for field in (
            "source.judge_a",
            "source.judge_b",
            "source.adjudication",
            "source.evidence_valid",
            "source.abstained",
            "source.attempt_errors",
        ):
            assert field in audit_append
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_paper_detail_fetch_is_generation_guarded_and_retryable(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/papers")
        script = embedded_script(body.decode("utf-8"))
        render_paper = script.split("function renderPaper", 1)[1].split(
            "async function loadPapers", 1
        )[0]

        assert status == 200
        assert "function renderPaper(row,selection,papersGeneration)" in script
        assert render_paper.count(
            "papersGate.isCurrent(papersGeneration)"
        ) >= 3
        assert "const payload=await response.json()" in render_paper
        assert "loaded=false" in render_paper
        assert "if(!papersGate.isCurrent(papersGeneration))return" in render_paper
        assert "event.stopPropagation()" in render_paper
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_downloads_route_defaults_to_unresolved_and_explains_pending_scope(
    tmp_path,
):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/downloads")
        html = body.decode("utf-8")
        semantics = PageSemantics()
        semantics.feed(html)

        assert status == 200
        assert {
            "downloads-journal",
            "downloads-year",
            "downloads-month",
            "downloads-state",
            "downloads-status",
            "downloads-results",
        } <= semantics.ids
        assert 'value="unresolved" selected' in html
        assert "/api/catalog" in html
        assert "/api/downloads?" in html
        assert "待下载需要先选择具体年月" in html
        for field in (
            "reason_code",
            "attempts",
            "transient",
            "terminal",
            "route",
            "recovered",
            "ledger_available",
        ):
            assert field in html
        assert "textContent" in html
        assert "page_text" not in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("path", ("/papers", "/downloads"))
def test_filter_pages_prefer_nonempty_journal_but_respect_explicit_zero_journal(
    tmp_path,
    path,
):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", path)
        script = embedded_script(body.decode("utf-8"))

        assert status == 200
        assert "Number(journal.canonical_papers)>0" in script
        helper = marked_javascript(script, "preferredJournalKey")
        node = shutil.which("node")
        if node is None:
            pytest.skip("node is unavailable")
        check = helper + r"""
const journals=[
  {key:'isr',canonical_papers:0},
  {key:'ms',canonical_papers:1793},
  {key:'poms',canonical_papers:0}
];
if(preferredJournalKey(journals,null)!=='ms')process.exit(1);
if(preferredJournalKey(journals,'missing')!=='ms')process.exit(2);
if(preferredJournalKey(journals,'isr')!=='isr')process.exit(3);
if(preferredJournalKey([{key:'isr',canonical_papers:0}],null)!=='isr')process.exit(4);
"""
        result = subprocess.run(
            [node, "-e", check],
            capture_output=True,
            check=False,
            text=True,
        )
        assert result.returncode == 0, result.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize(
    ("path", "scope"),
    (("/papers", "papers"), ("/downloads", "downloads")),
)
def test_filter_pages_guard_catalog_and_scope_responses_by_generation(
    tmp_path,
    path,
    scope,
):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", path)
        script = embedded_script(body.decode("utf-8"))

        assert status == 200
        assert "const catalogGate=latestGeneration()" in script
        assert f"const {scope}Gate=latestGeneration()" in script
        assert "const catalogGeneration=catalogGate.next()" in script
        assert script.count(
            "catalogGate.isCurrent(catalogGeneration)"
        ) >= 2
        assert f"const {scope}Generation={scope}Gate.next()" in script
        assert script.count(
            f"{scope}Gate.isCurrent({scope}Generation)"
        ) >= 2

        helper = marked_javascript(script, "latestGeneration")
        node = shutil.which("node")
        if node is None:
            pytest.skip("node is unavailable")
        check = helper + r"""
const gate=latestGeneration();
const first=gate.next();
const second=gate.next();
if(gate.isCurrent(first))process.exit(1);
if(!gate.isCurrent(second))process.exit(2);
"""
        result = subprocess.run(
            [node, "-e", check],
            capture_output=True,
            check=False,
            text=True,
        )
        assert result.returncode == 0, result.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_pending_without_period_updates_url_before_early_return(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/downloads")
        script = embedded_script(body.decode("utf-8"))

        assert status == 200
        generation = "const downloadsGeneration=downloadsGate.next()"
        sync = "const params=query();updateURL(params)"
        pending = "if(state==='pending'&&(!year||!month))"
        assert generation in script
        assert sync in script
        assert pending in script
        assert script.index(generation) < script.index(sync) < script.index(pending)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_papers_partial_scope_updates_url_before_selection_early_return(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/papers")
        script = embedded_script(body.decode("utf-8"))
        load_papers = script.split("async function loadPapers()", 1)[1].split(
            "async function loadCatalog()", 1
        )[0]

        assert status == 200
        sync = "const selection=currentSelection(),results=$('papers-results');updateURL()"
        early_return = "if(!selection)"
        assert sync in load_papers
        assert load_papers.index(sync) < load_papers.index(early_return)
        assert "if(journal)values.journal=journal" in script
        assert "if(year)values.year=year" in script
        assert "if(month)values.month=month" in script
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_pending_instruction_is_initially_hidden(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/downloads")
        semantics = PageSemantics()
        semantics.feed(body.decode("utf-8"))

        assert status == 200
        assert "hidden" in semantics.attributes_by_id["pending-instruction"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_pending_without_period_does_not_duplicate_instruction_in_results(
    tmp_path,
):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/downloads")
        html = body.decode("utf-8")
        script = embedded_script(html)
        full_instruction = (
            "待下载需要先选择具体年月；未选择时不会枚举整个 corpus。"
        )

        assert status == 200
        assert html.count(full_instruction) == 1
        assert "setStatus(`待下载需要先选择具体年月" in script
        assert (
            "results.append(element('div','instruction','待下载需要先选择具体年月"
            not in script
        )
        assert (
            "instruction.hidden=!(state==='pending'&&(!year||!month))"
            in script
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("path", ("/papers", "/downloads"))
def test_filter_pages_render_sanitized_data_warnings(tmp_path, path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", path)
        script = embedded_script(body.decode("utf-8"))

        assert status == 200
        assert "function appendDataWarnings" in script
        assert "payload.data_warnings" in script
        assert "data warning" in script
        assert "textContent" in script
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_overview_renderer_preserves_unknowns_and_separates_label_schemas(
    tmp_path,
):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/")
        html = body.decode("utf-8")
        script = embedded_script(html)

        assert status == 200
        assert "Number.isInteger(journal.papers)&&journal.papers>0" in script
        assert "journal.papers===0" in script
        assert "labels.stylized_core" in script
        assert "labels.hybrid" in script
        assert "labels.legacy_stylized" in script
        assert "labels.uncertain" in script
        assert "summaryState==='computing'" in script
        assert "calculating" in script
        assert "Number.isInteger(aggregate.papers)" in script
        assert "Number.isInteger(aggregate.full_text)" in script
        assert "aggregate.pending" in script
        assert "aggregate.download_unresolved" in script
        assert (
            "appendGap(items,'unresolved downloads',aggregate.download_unresolved,"
            "summaryState,{strict:true,href:unresolvedHref})"
        ) in script
        refresh = script.split("async function refreshOverview()", 1)[1].split(
            "refreshOverview();", 1
        )[0]
        failure_path = refresh.split("catch(error)", 1)[1]
        assert "const overviewGeneration=overviewGate.next()" in refresh
        assert refresh.count("overviewGate.isCurrent(overviewGeneration)") >= 2
        assert "setOverviewStatus" in failure_path
        assert "replaceChildren" not in failure_path
        assert "coverage-body" not in failure_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_overview_format_count_preserves_unknown_and_zero(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/")
        script = embedded_script(body.decode("utf-8"))

        assert status == 200
        helper = marked_javascript(script, "formatCount")
        node = shutil.which("node")
        if node is None:
            pytest.skip("node is unavailable")
        check = helper + r"""
if(formatCount(null)!=='—')process.exit(1);
if(formatCount(undefined)!=='—')process.exit(2);
if(formatCount(0)!=='0')process.exit(3);
if(formatCount(1234)!=='1,234')process.exit(4);
"""
        result = subprocess.run(
            [node, "-e", check],
            capture_output=True,
            check=False,
            text=True,
        )
        assert result.returncode == 0, result.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_overview_state_transitions_execute_in_node(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/")
        script = embedded_script(body.decode("utf-8"))

        assert status == 200
        helpers = "\n".join(
            (
                marked_javascript(script, "activityProjection"),
                marked_javascript(script, "shouldRenderAggregate"),
                marked_javascript(script, "overviewFailureMessage"),
            )
        )
        assert "applyActivityProjection(source,journals,activityView)" in script
        assert "shouldRenderAggregate(aggregate.papers)" in script
        assert "overviewFailureMessage(hasRenderedOverview)" in script

        node = shutil.which("node")
        if node is None:
            pytest.skip("node is unavailable")
        check = helpers + r"""
function exercise(payload,hasRendered){
  const calls=[];
  const view={
    hasRendered:()=>hasRendered,
    render:(next)=>calls.push(['render',next.activity.length]),
    renderUnavailable:()=>calls.push(['unavailable']),
    markState:(state)=>calls.push(['state',state]),
  };
  return {mode:applyActivityProjection(payload,[],view),calls};
}
let outcome=exercise({activity_state:'unavailable',activity:[]},true);
if(outcome.mode!=='preserved')process.exit(1);
if(JSON.stringify(outcome.calls)!==JSON.stringify([['state','stale']]))process.exit(2);
outcome=exercise({activity_state:'unavailable',activity:[]},false);
if(outcome.mode!=='unavailable')process.exit(3);
if(JSON.stringify(outcome.calls)!==JSON.stringify([['unavailable'],['state','unavailable']]))process.exit(4);
outcome=exercise({activity_state:'ready',activity:[]},true);
if(outcome.mode!=='rendered')process.exit(5);
if(JSON.stringify(outcome.calls)!==JSON.stringify([['render',0],['state','']]))process.exit(6);
if(!shouldRenderAggregate(0))process.exit(7);
if(!shouldRenderAggregate(12))process.exit(8);
if(shouldRenderAggregate(null))process.exit(9);
if(shouldRenderAggregate(undefined))process.exit(10);
const firstFailure=overviewFailureMessage(false);
const staleFailure=overviewFailureMessage(true);
if(firstFailure!=='Corpus atlas unavailable · refresh failed.')process.exit(11);
if(firstFailure.includes('last successful'))process.exit(12);
if(staleFailure!=='Corpus atlas refresh failed · showing the last successful snapshot.')process.exit(13);
"""
        result = subprocess.run(
            [node, "-e", check],
            capture_output=True,
            check=False,
            text=True,
        )
        assert result.returncode == 0, result.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_overview_script_is_valid_and_uses_safe_same_origin_dom(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/")
        html = body.decode("utf-8")
        script = embedded_script(html)

        assert status == 200
        assert "innerHTML" not in script
        assert "DOMParser" not in script
        assert "textContent" in script
        assert "document.createElement" in script
        assert "new URL(path,window.location.origin)" in script
        assert "url.origin!==window.location.origin" in script
        assert "link.href=sameOriginHref('/papers',{journal:journal.key})" in script
        assert "sameOriginHref('/downloads'" in script
        assert "http://" not in html and "https://" not in html

        node = shutil.which("node")
        if node is None:
            pytest.skip("node is unavailable")
        result = subprocess.run(
            [node, "--check", "-"],
            input=script,
            capture_output=True,
            check=False,
            text=True,
        )
        assert result.returncode == 0, result.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_overview_table_and_disclosures_are_accessible_and_responsive(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/")
        html = body.decode("utf-8")
        script = embedded_script(html)

        assert status == 200
        assert "<caption>Cross-journal corpus coverage</caption>" in html
        assert html.count('scope="col"') == 8
        assert "scope='row'" in script
        assert re.search(
            r"\.coverage-scroll\s*\{[^}]*overflow-x:\s*auto;",
            html,
        )
        assert ":focus-visible" in html
        assert "prefers-reduced-motion" in html
        assert '<details class="system-details">' in html
        assert "white-space: nowrap" in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_download_provenance_uses_ledger_and_file_reality(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/downloads")
        html = body.decode("utf-8")

        assert status == 200
        assert "failure ledger + file reality" in html
        assert "historical ledger + local PDF" in html
        assert "current file + ledger" not in html
        assert "recovered from historical ledger" not in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_small_text_tokens_meet_wcag_aa_on_paper(tmp_path):
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(server, "GET", "/")
        html = body.decode("utf-8")

        assert status == 200
        expected = {
            "paper": "#F6F7F4",
            "muted": "#596477",
            "cobalt-text": "#6556C7",
            "downloaded": "#266C73",
            "pending-text": "#8A5C16",
        }
        for token, value in expected.items():
            match = re.search(rf"--{re.escape(token)}:\s*(#[0-9A-Fa-f]{{6}})", html)
            assert match is not None, token
            assert match.group(1).upper() == value
        for token in ("muted", "cobalt-text", "downloaded", "pending-text"):
            assert contrast_ratio(expected["paper"], expected[token]) >= 4.5
        assert "color: var(--cobalt-text)" in html
        assert "color: var(--pending-text)" in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_api_and_embedded_html_have_no_store_headers(tmp_path):
    write_json(
        tmp_path / "status/ms_full_v2_orchestrator.json",
        {"state": "interrupted"},
    )
    server, thread = running_server(tmp_path)
    try:
        status, headers, body = request(server, "GET", "/api/status")
        assert status == 200
        assert headers["Cache-Control"] == "no-store"
        assert headers["Content-Type"] == "application/json; charset=utf-8"
        assert json.loads(body)["run"]["state"] == "interrupted"

        status, headers, body = request(server, "GET", "/")
        html = body.decode("utf-8")
        assert status == 200
        assert headers["Cache-Control"] == "no-store"
        assert headers["Content-Type"] == "text/html; charset=utf-8"
        assert "setInterval(refreshOverview, 5000)" in html
        for color in (
            "#F6F7F4",
            "#172338",
            "#6556C7",
            "#D8903A",
            "#B83A3A",
            "#266C73",
        ):
            assert color in html
        assert "Iowan Old Style" in html
        assert "SFMono" in html
        assert "h1 { font-size: clamp(32px, 5vw, 46px)" in html
        assert "h1, h2, h3" in html
        assert ".paper-title, .journal-title" in html
        assert ":focus-visible" in html
        assert "prefers-reduced-motion" in html
        assert "@media" in html
        assert "overflow-wrap:anywhere" in html
        assert "transform:rotate(90deg)" not in html
        assert "https://" not in html and "http://" not in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_three_html_routes_and_read_only_json_apis(tmp_path):
    install_catalog_month(
        tmp_path,
        "ms",
        "2026-01",
        [
            {
                "doi": "10.1/chinese",
                "title": "平台定价模型",
                "label": "stylized",
                "reason": "这是中文判断理由",
                "rule": "legacy-rule",
                "confidence": 0.8,
            }
        ],
        journal_name="管理科学",
    )
    server, thread = running_server(tmp_path)
    try:
        for path in ("/", "/papers", "/downloads"):
            status, headers, body = request(server, "GET", path)
            assert status == 200
            assert headers["Cache-Control"] == "no-store"
            assert headers["Content-Type"] == "text/html; charset=utf-8"
            assert body.decode("utf-8").startswith("<!doctype html>")

        status, headers, body = request(server, "GET", "/api/catalog")
        assert status == 200
        assert headers["Cache-Control"] == "no-store"
        assert headers["Content-Type"] == "application/json; charset=utf-8"
        assert "管理科学".encode("utf-8") in body
        catalog = json.loads(body)
        assert catalog["journals"][0]["key"] == "ms"

        status, headers, body = request(server, "GET", "/api/overview")
        assert status == 200
        assert headers["Cache-Control"] == "no-store"
        assert headers["Content-Type"] == "application/json; charset=utf-8"
        overview = json.loads(body)
        assert overview["schema_version"] == "overview-v1"
        assert overview["summary_state"] in {"computing", "ready", "stale"}
        assert set(overview) == {
            "schema_version",
            "generated_at",
            "summary_state",
            "aggregate",
            "journals",
            "activity",
            "activity_state",
            "quota",
            "data_warnings",
        }

        papers_path = "/api/papers?journal=ms&year=2026&month=1"
        status, headers, body = request(server, "GET", papers_path)
        assert status == 200
        assert headers["Cache-Control"] == "no-store"
        assert headers["Content-Type"] == "application/json; charset=utf-8"
        assert "平台定价模型".encode("utf-8") in body
        papers = json.loads(body)
        row = papers["rows"][0]
        record_id = row["record_id"]
        assert set(row) == {
            "record_id",
            "title",
            "classification",
            "download",
            "reason_summary",
        }
        assert row["classification"] == {
            "state": "classified",
            "label": "stylized",
            "display_label": "stylized (legacy)",
        }
        assert row["reason_summary"] == "这是中文判断理由"
        assert "doi" not in row
        assert "final_reason" not in row
        assert "reason" not in row["classification"]
        assert "source" not in row["classification"]
        assert "rule" not in row["classification"]
        assert "confidence" not in row["classification"]

        status, headers, body = request(
            server,
            "GET",
            f"/api/paper?journal=ms&year=2026&month=1&id={record_id}",
        )
        assert status == 200
        assert headers["Cache-Control"] == "no-store"
        assert headers["Content-Type"] == "application/json; charset=utf-8"
        detail = json.loads(body)
        assert detail["record_id"] == record_id
        assert detail["doi"] == "10.1/chinese"
        assert detail["final_reason"] == "这是中文判断理由"
        assert detail["classification"]["reason"] == "这是中文判断理由"
        assert detail["classification"]["source"] == "legacy"
        assert detail["classification"]["rule"] == "legacy-rule"
        assert detail["classification"]["confidence"] == 0.8
        assert "_baseline" not in body.decode("utf-8")
        assert str(tmp_path.resolve()) not in body.decode("utf-8")

        status, headers, body = request(
            server,
            "GET",
            "/api/downloads?journal=ms&year=2026&month=1&state=pending",
        )
        assert status == 200
        assert headers["Cache-Control"] == "no-store"
        assert headers["Content-Type"] == "application/json; charset=utf-8"
        downloads = json.loads(body)
        assert downloads["rows"][0]["record_id"] == record_id
        assert downloads["rows"][0]["state"] == "pending"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_selected_scope_apis_do_not_build_full_catalog_summary(tmp_path):
    entry = {"doi": "10.1/selected", "title": "Selected paper"}
    install_catalog_month(tmp_path, "ms", "2026-01", [entry])
    expected_pdf = write_valid_pdf(
        candidate_pdf_paths(entry, "ms", 2026, 1, root=tmp_path)[0]
    ).read_bytes()
    server, thread = running_server(tmp_path)
    try:
        record_id = server.catalog_repository.month_records("ms", 2026, 1)[0][
            "record_id"
        ]

        def forbidden_catalog():
            raise AssertionError("selected-scope APIs must not build catalog summary")

        server.catalog_repository.catalog = forbidden_catalog
        paths = (
            "/api/papers?journal=ms&year=2026&month=1",
            f"/api/paper?journal=ms&year=2026&month=1&id={record_id}",
            "/api/downloads?journal=ms&year=2026&month=1&state=downloaded",
            f"/pdf?journal=ms&year=2026&month=1&id={record_id}",
        )
        for path in paths:
            status, _headers, body = request(server, "GET", path)
            assert status == 200, path
            if path.startswith("/pdf"):
                assert body == expected_pdf

        status, _headers, body = request(
            server,
            "GET",
            "/api/papers?journal=unknown&year=2026&month=1",
        )
        assert status == 400
        assert json.loads(body) == {"error": "unknown journal"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_overview_route_uses_exposed_cache_for_deterministic_injection(tmp_path):
    server, thread = running_server(tmp_path)
    injected = StaticOverviewCache(overview_cache_value())
    server.overview_summary_cache = injected
    try:
        status, headers, body = request(server, "GET", "/api/overview")
        payload = json.loads(body)

        assert status == 200
        assert headers["Cache-Control"] == "no-store"
        assert payload["aggregate"]["papers"] == 2
        assert payload["journals"][0]["key"] == "msom"
        assert payload["activity"] == []
        assert payload["activity_state"] == "ready"
        assert injected.calls == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_api_rejects_duplicate_unknown_and_malformed_queries(tmp_path):
    install_catalog_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A"}],
    )
    invalid_paths = (
        "/api/overview?extra=1",
        "/api/overview?extra=1&extra=2",
        "/api/catalog?extra=1",
        "/api/status?extra=1",
        "/api/papers?journal=ms&journal=ms&year=2026&month=1",
        "/api/papers?year=2026&month=1",
        "/api/papers?journal=unknown&year=2026&month=1",
        "/api/papers?journal=..%2Fms&year=2026&month=1",
        "/api/papers?journal=ms&year=not-a-year&month=1",
        "/api/papers?journal=ms&year=1899&month=1",
        "/api/papers?journal=ms&year=2101&month=1",
        "/api/papers?journal=ms&year=2026&month=0",
        "/api/papers?journal=ms&year=2026&month=13",
        "/api/papers?journal=ms&year=2026",
        "/api/papers?journal=ms&month=1",
        "/api/paper?journal=ms&year=2026&month=1",
        "/api/paper?journal=ms&year=2026&month=1&id=",
        "/api/paper?journal=ms&year=2026&month=1&id=a&id=b",
        "/api/downloads?journal=ms&state=unsupported",
        "/api/downloads?journal=ms&year=2026",
        "/api/downloads?journal=ms&unexpected=1",
        "/pdf?journal=ms&year=2026&month=1&id=abc&path=%2Ftmp%2Fx.pdf",
    )
    server, thread = running_server(tmp_path)
    try:
        for path in invalid_paths:
            status, headers, body = request(server, "GET", path)
            assert status == 400, path
            assert headers["Cache-Control"] == "no-store"
            assert headers["Content-Type"] == "application/json; charset=utf-8"
            assert isinstance(json.loads(body)["error"], str)
            assert str(tmp_path.resolve()).encode() not in body

        status, headers, body = request(
            server,
            "GET",
            "/api/paper?journal=ms&year=2026&month=1&id=does-not-exist",
        )
        assert status == 404
        assert headers["Cache-Control"] == "no-store"
        assert headers["Content-Type"] == "application/json; charset=utf-8"
        assert json.loads(body) == {"error": "paper not found"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_every_public_route_rejects_write_methods(tmp_path):
    routes = (
        "/",
        "/papers",
        "/downloads",
        "/api/overview",
        "/api/status",
        "/api/catalog",
        "/api/papers?journal=ms&year=2026&month=1",
        "/api/paper?journal=ms&year=2026&month=1&id=record",
        "/api/downloads?journal=ms",
        "/pdf?journal=ms&year=2026&month=1&id=record",
    )
    server, thread = running_server(tmp_path)
    try:
        for method in ("POST", "PUT", "PATCH", "DELETE", "OPTIONS"):
            for path in routes:
                status, headers, body = request(server, method, path)
                assert status == 405, (method, path)
                assert headers["Allow"] == "GET"
                assert headers["Cache-Control"] == "no-store"
                assert body == b""
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_pdf_route_streams_valid_inline_pdf_and_rejects_unsafe_candidates(
    tmp_path,
):
    recorded_valid = tmp_path / "work/ms/2026-02/private-local-name.pdf"
    valid = {
        "doi": "10.1/valid",
        "title": 'A "Quoted" 论文',
        "pdf_path": str(recorded_valid),
    }
    invalid = {"doi": "10.1/invalid", "title": "Invalid PDF"}
    private_external = write_valid_pdf(tmp_path / "private" / "external.pdf")
    external = {
        "doi": "10.1/external",
        "title": "External PDF",
        "pdf_path": str(private_external),
    }
    private_symlink = write_valid_pdf(tmp_path / "private" / "symlink.pdf")
    symlinked = {"doi": "10.1/symlink", "title": "Symlink PDF"}
    records = [valid, invalid, external, symlinked]
    install_catalog_month(tmp_path, "ms", "2026-02", records)

    valid_path = write_valid_pdf(recorded_valid)
    assert candidate_pdf_paths(valid, "ms", 2026, 2, root=tmp_path)[1] == valid_path
    invalid_path = candidate_pdf_paths(
        invalid, "ms", 2026, 2, root=tmp_path
    )[0]
    invalid_path.parent.mkdir(parents=True, exist_ok=True)
    invalid_path.write_bytes(b"%PDF-1.7\ntruncated")
    symlink_path = candidate_pdf_paths(
        symlinked, "ms", 2026, 2, root=tmp_path
    )[0]
    symlink_path.parent.mkdir(parents=True, exist_ok=True)
    symlink_path.symlink_to(private_symlink)
    expected = valid_path.read_bytes()

    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(
            server,
            "GET",
            "/api/papers?journal=ms&year=2026&month=2",
        )
        assert status == 200
        ids_by_title = {
            row["title"]: row["record_id"] for row in json.loads(body)["rows"]
        }
        ids = {record["doi"]: ids_by_title[record["title"]] for record in records}

        status, headers, body = request(
            server,
            "GET",
            f"/pdf?journal=ms&year=2026&month=2&id={ids['10.1/valid']}",
        )
        assert status == 200
        assert headers["Content-Type"] == "application/pdf"
        assert headers["Content-Length"] == str(len(expected))
        assert headers["Cache-Control"] == "no-store"
        disposition = headers["Content-Disposition"]
        assert disposition.startswith('inline; filename="')
        assert "filename*=UTF-8''" in disposition
        assert f"paper-{ids['10.1/valid']}.pdf" in disposition
        assert "private-local-name.pdf" not in disposition
        assert "\r" not in disposition and "\n" not in disposition
        assert body == expected

        rejected_ids = [
            ids["10.1/invalid"],
            ids["10.1/external"],
            ids["10.1/symlink"],
            "unknown-record-id",
        ]
        for record_id in rejected_ids:
            status, headers, body = request(
                server,
                "GET",
                f"/pdf?journal=ms&year=2026&month=2&id={record_id}",
            )
            assert status == 404, record_id
            assert headers["Cache-Control"] == "no-store"
            assert headers["Content-Type"] == "application/json; charset=utf-8"
            assert json.loads(body) == {"error": "PDF not found"}
            assert str(tmp_path.resolve()).encode() not in body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_pdf_route_rejects_symlink_swap_after_resolution(tmp_path):
    entry = {"doi": "10.1/race", "title": "Racing PDF"}
    install_catalog_month(tmp_path, "ms", "2026-03", [entry])
    candidate = write_valid_pdf(
        candidate_pdf_paths(entry, "ms", 2026, 3, root=tmp_path)[0]
    )
    external = write_valid_pdf(tmp_path / "private/external.pdf")
    with external.open("ab") as handle:
        handle.write(b"\nTOP-SECRET-EXTERNAL-PDF")
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(
            server,
            "GET",
            "/api/papers?journal=ms&year=2026&month=3",
        )
        record_id = json.loads(body)["rows"][0]["record_id"]
        original_resolve = server.catalog_repository.resolve_pdf

        def racing_resolve(*args, **kwargs):
            resolved = original_resolve(*args, **kwargs)
            assert resolved == candidate.resolve()
            candidate.unlink()
            candidate.symlink_to(external)
            return resolved

        server.catalog_repository.resolve_pdf = racing_resolve

        status, headers, body = request(
            server,
            "GET",
            f"/pdf?journal=ms&year=2026&month=3&id={record_id}",
        )

        assert status == 404
        assert headers["Content-Type"] == "application/json; charset=utf-8"
        assert json.loads(body) == {"error": "PDF not found"}
        assert b"TOP-SECRET-EXTERNAL-PDF" not in body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_large_pdf_response_uses_64_kib_chunks_and_never_read_bytes(
    tmp_path,
    monkeypatch,
):
    entry = {"doi": "10.1/large", "title": "Large Stream"}
    install_catalog_month(tmp_path, "ms", "2026-03", [entry])
    candidate = write_valid_pdf(
        candidate_pdf_paths(entry, "ms", 2026, 3, root=tmp_path)[0]
    )
    with candidate.open("ab") as handle:
        handle.write(b"\n%" + b"x" * (3 * 65_536 + 17))
    expected = candidate.read_bytes()
    target_signature = candidate.stat().st_dev, candidate.stat().st_ino
    original_fdopen = os.fdopen
    read_sizes = []

    class TrackingReader:
        def __init__(self, handle):
            self._handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._handle.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self._handle, name)

        def read(self, size=-1):
            read_sizes.append(size)
            return self._handle.read(size)

    def tracking_fdopen(descriptor, *args, **kwargs):
        handle = original_fdopen(descriptor, *args, **kwargs)
        opened = os.fstat(handle.fileno())
        if (opened.st_dev, opened.st_ino) == target_signature:
            return TrackingReader(handle)
        return handle

    def forbidden_read_bytes(_path):
        raise AssertionError("PDF response must not call Path.read_bytes()")

    monkeypatch.setattr(monitor_v2.os, "fdopen", tracking_fdopen)
    monkeypatch.setattr(Path, "read_bytes", forbidden_read_bytes)
    server, thread = running_server(tmp_path)
    try:
        status, _headers, body = request(
            server,
            "GET",
            "/api/papers?journal=ms&year=2026&month=3",
        )
        record_id = json.loads(body)["rows"][0]["record_id"]
        status, headers, body = request(
            server,
            "GET",
            f"/pdf?journal=ms&year=2026&month=3&id={record_id}",
        )

        assert status == 200
        assert headers["Content-Length"] == str(len(expected))
        assert body == expected
        assert -1 not in read_sizes
        assert read_sizes.count(65_536) >= 4
        assert set(read_sizes) == {65_536}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("disconnect", [BrokenPipeError, ConnectionResetError])
def test_pdf_stream_swallows_client_disconnect(tmp_path, disconnect):
    monitor = require_monitor()
    candidate = tmp_path / "paper.pdf"
    candidate.write_bytes(b"pdf bytes")

    class DisconnectedWriter:
        def write(self, _chunk):
            raise disconnect("client disconnected")

    with candidate.open("rb") as handle:
        monitor._stream_pdf_body(DisconnectedWriter(), handle)


@pytest.mark.parametrize("disconnect", [BrokenPipeError, ConnectionResetError])
@pytest.mark.parametrize("stage", ["send_response", "send_header", "end_headers"])
def test_response_header_disconnect_is_quiet(tmp_path, disconnect, stage):
    server = require_monitor().create_server(
        root=tmp_path,
        host="127.0.0.1",
        port=0,
    )
    try:
        handler = object.__new__(server.RequestHandlerClass)

        class Writer:
            def write(self, _body):
                return None

        handler.wfile = Writer()
        handler.send_response = lambda _status: None
        handler.send_header = lambda _key, _value: None
        handler.end_headers = lambda: None

        def disconnected(*_args):
            raise disconnect("client disconnected")

        setattr(handler, stage, disconnected)

        handler._send(200, b"body", "text/plain; charset=utf-8")
    finally:
        server.server_close()


def test_server_rejects_unknown_paths_traversal_and_writes(tmp_path):
    marker = tmp_path / "private.txt"
    marker.write_text("do not expose or change", encoding="utf-8")
    before = marker.read_bytes()
    server, thread = running_server(tmp_path)
    try:
        for path in ("/missing", "/%2e%2e/%2e%2e/etc/passwd"):
            status, headers, body = request(server, "GET", path)
            assert status == 404
            assert headers["Cache-Control"] == "no-store"
            assert b"do not expose" not in body

        for method in ("POST", "PUT", "PATCH", "DELETE", "OPTIONS"):
            status, headers, _body = request(server, method, "/api/status")
            assert status == 405
            assert headers["Allow"] == "GET"
            assert headers["Cache-Control"] == "no-store"
        assert marker.read_bytes() == before
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_create_server_uses_threading_http_server(tmp_path):
    monitor = require_monitor()
    from http.server import ThreadingHTTPServer

    server = monitor.create_server(root=tmp_path, host="127.0.0.1", port=0)
    try:
        assert isinstance(server, ThreadingHTTPServer)
        assert server.server_address[0] == "127.0.0.1"
        assert isinstance(
            server.overview_summary_cache,
            monitor.OverviewSummaryCache,
        )
    finally:
        server.server_close()


def test_server_and_cli_reject_non_literal_loopback_host(tmp_path, monkeypatch):
    monitor = require_monitor()
    server_created = False

    def forbidden_server(*_args, **_kwargs):
        nonlocal server_created
        server_created = True
        raise AssertionError("server construction must not be reached")

    monkeypatch.setattr(monitor, "ThreadingHTTPServer", forbidden_server)

    with pytest.raises(ValueError, match="127\\.0\\.0\\.1"):
        monitor.create_server(root=tmp_path, host="localhost", port=0)
    assert server_created is False

    with pytest.raises(SystemExit):
        monitor._parser().parse_args(["--host", "0.0.0.0"])


def test_cli_parser_defaults_and_overrides():
    monitor = require_monitor()
    defaults = monitor._parser().parse_args([])

    assert defaults.root == Path(".")
    assert defaults.host == "127.0.0.1"
    assert defaults.port == 8765

    custom = monitor._parser().parse_args(
        [
            "--root",
            "/tmp/pipeline",
            "--host",
            "127.0.0.1",
            "--port",
            "9000",
        ]
    )
    assert custom.root == Path("/tmp/pipeline")
    assert custom.host == "127.0.0.1"
    assert custom.port == 9000
