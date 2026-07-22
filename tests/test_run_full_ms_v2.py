import io
import json
import os
import signal
import sys
from datetime import date

import pytest
from pypdf import PdfWriter

import stylized_papers.classification.full_runner as runner
from stylized_papers.classification.models import FinalDecision, V2Label
from stylized_papers.classification.supervisor import Account
from stylized_papers.download.ms_corpus_v2 import (
    DownloadSummary,
    MonthSource,
    pdf_output_path,
)
from stylized_papers.classification.full_runner import (
    classify_sources,
    corpus_coverage,
    downloader_command,
    exclusive_lock,
    inventory_sources,
    main,
    result_path,
    run_full_pipeline,
    run_integrated_pipeline,
    write_status,
)


def valid_pdf_bytes():
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def make_source(tmp_path, dois):
    path = tmp_path / "metadata.json"
    entries = [
        {"doi": doi, "title": f"Paper {doi}", "abstract": "A model."}
        for doi in dois
    ]
    path.write_text(json.dumps({"all": entries}))
    return MonthSource(2026, 1, path, entries)


def install_pdfs(tmp_path, source, skip=()):
    for entry in source.entries:
        if entry["doi"] in skip:
            continue
        output = pdf_output_path(entry, source.year, source.month, tmp_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(valid_pdf_bytes())


def accepted(items):
    return {
        packet.doi: FinalDecision(
            label=V2Label.NOT_STYLIZED,
            reason="Test decision.",
            judge_a=None,
            judge_b=None,
            adjudication=None,
            evidence_valid=True,
            abstained=False,
        )
        for packet, _ in items
    }


def test_inventory_counts_valid_and_missing_pdfs(tmp_path):
    source = make_source(tmp_path, ["10.1/a", "10.1/b"])
    install_pdfs(tmp_path, source, skip={"10.1/b"})

    inventory = inventory_sources([source], tmp_path)

    assert inventory == {
        "months": 1,
        "records": 2,
        "unique_dois": 2,
        "valid_pdfs": 1,
        "missing_or_invalid_pdfs": 1,
        "estimated_judge_calls_min": 2,
        "estimated_judge_calls_max": 3,
    }


def test_download_stage_runs_before_classification_stage(tmp_path):
    source = make_source(tmp_path, ["10.1/a"])
    events = []

    def downloader(sources, root, **kwargs):
        events.append("download")
        install_pdfs(tmp_path, source)
        return DownloadSummary(1, 0, 1, [])

    def classifier(sources, root, **kwargs):
        events.append("classify")
        return {"classified": 1}

    result = run_full_pipeline(
        date(2026, 1, 1),
        date(2026, 1, 31),
        tmp_path,
        sources=[source],
        downloader_fn=downloader,
        classifier_fn=classifier,
    )

    assert events == ["download", "classify"]
    assert result["download"].downloaded == 1
    assert result["classification"] == {"classified": 1}


def test_download_only_returns_nonzero_for_exhausted_transient_failure(tmp_path):
    source = make_source(tmp_path, ["10.1/a"])
    failure = {
        "doi": "10.1/a",
        "title": "Paper 10.1/a",
        "year": 2026,
        "month": 1,
        "reason": "search_results_timeout",
        "transient": True,
        "attempts": 3,
    }

    result = run_full_pipeline(
        date(2026, 1, 1),
        date(2026, 1, 31),
        tmp_path,
        sources=[source],
        downloader_fn=lambda *_args, **_kwargs: DownloadSummary(
            1, 0, 0, [failure]
        ),
        download=True,
        classify=False,
    )

    assert result["state"] == "incomplete"
    assert result["exit_code"] == 2


def test_download_only_returns_nonzero_for_unknown_nonterminal_failure(tmp_path):
    source = make_source(tmp_path, ["10.1/a"])
    failure = {
        "doi": "10.1/a",
        "title": "Paper 10.1/a",
        "year": 2026,
        "month": 1,
        "reason": "unexpected_downloader_failure",
        "transient": False,
        "attempts": 1,
    }

    result = run_full_pipeline(
        date(2026, 1, 1),
        date(2026, 1, 31),
        tmp_path,
        sources=[source],
        downloader_fn=lambda *_args, **_kwargs: DownloadSummary(
            1, 0, 0, [failure]
        ),
        download=True,
        classify=False,
    )

    assert result["state"] == "incomplete"
    assert result["exit_code"] == 2


def test_downloader_command_uses_playwright_runtime_and_download_only(tmp_path):
    command = downloader_command(
        date(2015, 1, 1), date(2026, 7, 14), tmp_path
    )

    assert command[0].endswith("paper-downloader/venv/bin/python")
    assert "--download-only" in command
    assert "--resume" in command
    assert command[command.index("--start") + 1] == "2015-01-01"
    assert command[command.index("--end") + 1] == "2026-07-14"


def test_downloader_command_accepts_portable_runtime_override(tmp_path, monkeypatch):
    monkeypatch.setenv("STYLIZED_DOWNLOADER_PYTHON", "/opt/stylized/python")

    command = downloader_command(
        date(2015, 1, 1), date(2026, 7, 14), tmp_path
    )

    assert command[0] == "/opt/stylized/python"


def test_integrated_runner_classifies_while_downloader_runs_then_final_sweeps(tmp_path):
    source = make_source(tmp_path, ["10.1/a"])
    events = []
    classifier_calls = 0

    class FakeProcess:
        returncode = None
        installed = False

        def poll(self):
            if classifier_calls and not self.installed:
                install_pdfs(tmp_path, source)
                self.installed = True
                self.returncode = 0
            return self.returncode

        def wait(self):
            events.append("wait")
            self.returncode = 0
            return 0

    process = FakeProcess()

    def process_factory(command):
        events.append("spawn")
        assert "--download-only" in command
        return process

    def classifier(sources, root, **kwargs):
        nonlocal classifier_calls
        classifier_calls += 1
        events.append(f"classify-{classifier_calls}")
        assert kwargs["resume"] is True
        return classify_sources(
            sources,
            root,
            batch_classifier=accepted,
            batch_size=1,
            resume=True,
        )

    result = run_integrated_pipeline(
        date(2026, 1, 1),
        date(2026, 1, 31),
        tmp_path,
        sources=[source],
        classifier_fn=classifier,
        process_factory=process_factory,
        progress_waiter=lambda *_args, **_kwargs: None,
    )

    assert events[:2] == ["spawn", "classify-1"]
    assert events.count("classify-2") == 1
    assert result["download_returncode"] == 0
    assert result["classification"]["classified"] == 1
    assert result["state"] == "completed"
    assert result["exit_code"] == 0


def test_transient_failure_and_missing_pdf_make_integrated_run_incomplete(tmp_path):
    source = make_source(tmp_path, ["10.1/missing"])
    failure_path = tmp_path / "status/ms_full_v2_download_failures.json"
    failure_path.parent.mkdir(parents=True)
    failure_path.write_text(
        json.dumps(
            {
                "failed": [
                    {
                        "doi": "10.1/missing",
                        "title": "Paper 10.1/missing",
                        "year": 2026,
                        "month": 1,
                        "reason": "search_results_timeout",
                        "transient": True,
                        "attempts": 3,
                    }
                ]
            }
        )
    )

    class FinishedProcess:
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

    result = run_integrated_pipeline(
        date(2026, 1, 1),
        date(2026, 1, 31),
        tmp_path,
        sources=[source],
        classifier_fn=lambda *_args, **_kwargs: {"classified": 0},
        process_factory=lambda _command: FinishedProcess(),
    )

    assert result["state"] == "incomplete"
    assert result["exit_code"] != 0
    assert result["coverage"]["uncovered_dois"] == ["10.1/missing"]


def test_integrated_run_resets_stale_download_progress_before_waiting(tmp_path):
    source = make_source(tmp_path, ["10.1/missing"])
    write_status(tmp_path, {"done": 999}, lane="download")
    observed = []

    class RunningProcess:
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self):
            self.returncode = 0
            return 0

    process = RunningProcess()

    def progress_waiter(_process, _path, previous_done, _seconds):
        observed.append(previous_done)
        process.returncode = 0

    run_integrated_pipeline(
        date(2026, 1, 1),
        date(2026, 1, 31),
        tmp_path,
        sources=[source],
        classifier_fn=lambda *_args, **_kwargs: {"classified": 0},
        process_factory=lambda _command: process,
        progress_waiter=progress_waiter,
    )

    assert observed == [0]


def test_integrated_running_status_identifies_live_pipeline_process(
    tmp_path, monkeypatch
):
    source = make_source(tmp_path, [])
    events = []
    original_write_status = write_status

    class FinishedProcess:
        returncode = 0
        pid = 777

        def poll(self):
            return 0

        def wait(self):
            return 0

    def recording_status(root, event, *, lane=None):
        events.append((lane, dict(event)))
        original_write_status(root, event, lane=lane)

    monkeypatch.setattr("stylized_papers.classification.full_runner.write_status", recording_status)

    run_integrated_pipeline(
        date(2026, 1, 1),
        date(2026, 1, 31),
        tmp_path,
        sources=[source],
        classifier_fn=lambda *_args, **_kwargs: {"classified": 0},
        process_factory=lambda _command: FinishedProcess(),
    )

    running = next(
        event
        for lane, event in events
        if lane == "orchestrator" and event.get("state") == "running"
    )
    starting = next(
        event
        for lane, event in events
        if lane == "orchestrator" and event.get("state") == "starting"
    )
    assert starting["pipeline_pid"] == os.getpid()
    assert starting["run_id"] == running["run_id"]
    assert events.index(("orchestrator", starting)) < events.index(
        ("orchestrator", running)
    )
    assert running["pipeline_pid"] == os.getpid()
    assert running["download_pid"] == 777
    assert running["run_id"]


@pytest.mark.skipif(
    not hasattr(signal, "pthread_sigmask"),
    reason="POSIX signal masks are unavailable",
)
@pytest.mark.parametrize(
    "signum",
    [
        getattr(signal, name)
        for name in ("SIGTERM", "SIGHUP", "SIGINT")
        if hasattr(signal, name)
    ],
)
def test_pending_termination_signal_during_spawn_cleans_up_producer(
    tmp_path, signum
):
    source = make_source(tmp_path, [])

    class RunningProcess:
        returncode = None
        terminated = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -int(signum)

        def wait(self, timeout=None):
            return self.returncode

    process = RunningProcess()

    def process_factory(_command):
        os.kill(os.getpid(), signum)
        assert signum in signal.sigpending()
        return process

    with pytest.raises(KeyboardInterrupt):
        run_integrated_pipeline(
            date(2026, 1, 1),
            date(2026, 1, 31),
            tmp_path,
            sources=[source],
            classifier_fn=lambda *_args, **_kwargs: {"classified": 0},
            process_factory=process_factory,
        )

    assert process.terminated
    assert signum not in signal.sigpending()


@pytest.mark.skipif(
    not hasattr(signal, "pthread_sigmask"),
    reason="POSIX signal masks are unavailable",
)
def test_default_downloader_restores_pre_spawn_signal_mask_in_child(
    tmp_path, monkeypatch
):
    source = make_source(tmp_path, [])
    child_mask_path = tmp_path / "child-signal-mask.json"
    parent_mask = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    script = (
        "import json, signal; from pathlib import Path; "
        f"Path({str(child_mask_path)!r}).write_text("
        "json.dumps(sorted(int(value) for value in "
        "signal.pthread_sigmask(signal.SIG_BLOCK, []))))"
    )
    monkeypatch.setattr(
        "stylized_papers.classification.full_runner.downloader_command",
        lambda *_args: [sys.executable, "-c", script],
    )

    result = run_integrated_pipeline(
        date(2026, 1, 1),
        date(2026, 1, 31),
        tmp_path,
        sources=[source],
        classifier_fn=lambda *_args, **_kwargs: {"classified": 0},
        progress_waiter=lambda process, *_args: process.wait(),
    )

    assert json.loads(child_mask_path.read_text()) == sorted(
        int(value) for value in parent_mask
    )
    assert signal.pthread_sigmask(signal.SIG_BLOCK, []) == parent_mask
    assert result["state"] == "completed"


def test_spawn_falls_back_when_pthread_sigmask_is_unavailable(
    tmp_path, monkeypatch
):
    source = make_source(tmp_path, [])
    observed_kwargs = {}

    class FinishedProcess:
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

    def fake_popen(_command, **kwargs):
        observed_kwargs.update(kwargs)
        return FinishedProcess()

    monkeypatch.setattr(signal, "pthread_sigmask", None)
    monkeypatch.setattr("stylized_papers.classification.full_runner.subprocess.Popen", fake_popen)

    result = run_integrated_pipeline(
        date(2026, 1, 1),
        date(2026, 1, 31),
        tmp_path,
        sources=[source],
        classifier_fn=lambda *_args, **_kwargs: {"classified": 0},
    )

    assert "preexec_fn" not in observed_kwargs
    assert result["state"] == "completed"


def test_post_spawn_status_failure_terminates_owned_downloader(
    tmp_path, monkeypatch
):
    source = make_source(tmp_path, [])

    class RunningProcess:
        returncode = None
        terminated = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def wait(self, timeout=None):
            return self.returncode

    process = RunningProcess()
    original_write_status = write_status

    def failing_status(root, event, *, lane=None):
        if lane == "orchestrator" and event.get("state") == "running":
            raise OSError("status write failed")
        original_write_status(root, event, lane=lane)

    monkeypatch.setattr("stylized_papers.classification.full_runner.write_status", failing_status)

    with pytest.raises(OSError, match="status write failed"):
        run_integrated_pipeline(
            date(2026, 1, 1),
            date(2026, 1, 31),
            tmp_path,
            sources=[source],
            classifier_fn=lambda *_args, **_kwargs: {"classified": 0},
            process_factory=lambda _command: process,
        )

    assert process.terminated


def test_failure_status_error_still_terminates_owned_downloader(
    tmp_path, monkeypatch
):
    source = make_source(tmp_path, ["10.1/a"])

    class RunningProcess:
        returncode = None
        terminated = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def wait(self, timeout=None):
            return self.returncode

    process = RunningProcess()
    original_write_status = write_status

    def failing_status(root, event, *, lane=None):
        if event.get("state") == "classification_failed":
            raise OSError("failure status write failed")
        original_write_status(root, event, lane=lane)

    monkeypatch.setattr("stylized_papers.classification.full_runner.write_status", failing_status)

    with pytest.raises(OSError, match="failure status write failed"):
        run_integrated_pipeline(
            date(2026, 1, 1),
            date(2026, 1, 31),
            tmp_path,
            sources=[source],
            classifier_fn=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("consumer failed")
            ),
            process_factory=lambda _command: process,
        )

    assert process.terminated


def test_fatal_classifier_error_terminates_owned_downloader(tmp_path):
    source = make_source(tmp_path, ["10.1/a"])

    class RunningProcess:
        returncode = None
        terminated = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def wait(self):
            return self.returncode

    process = RunningProcess()

    with pytest.raises(RuntimeError, match="consumer failed"):
        run_integrated_pipeline(
            date(2026, 1, 1),
            date(2026, 1, 31),
            tmp_path,
            sources=[source],
            classifier_fn=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("consumer failed")
            ),
            process_factory=lambda _command: process,
        )

    assert process.terminated


def test_coverage_counts_only_results_with_a_current_valid_pdf(tmp_path):
    source = make_source(tmp_path, ["10.1/valid", "10.1/missing"])
    install_pdfs(tmp_path, source, skip={"10.1/missing"})
    output = result_path(tmp_path, source)
    output.parent.mkdir(parents=True)
    output.write_text(
        json.dumps(
            {
                "all": [
                    {"doi": "10.1/valid", "label": "not_stylized"},
                    {"doi": "10.1/missing", "label": "not_stylized"},
                ]
            }
        )
    )

    coverage = corpus_coverage([source], tmp_path)

    assert coverage["classified_dois"] == 1
    assert coverage["terminal_download_failures"] == 0
    assert coverage["transient_failure_dois"] == []
    assert coverage["uncovered_dois"] == ["10.1/missing"]


def test_coverage_partitions_active_classified_and_failure_dois(tmp_path):
    source = make_source(
        tmp_path,
        ["10.1/a", "10.1/b", "10.1/c", "10.1/d"],
    )
    install_pdfs(tmp_path, source, skip={"10.1/b", "10.1/c"})
    output = result_path(tmp_path, source)
    output.parent.mkdir(parents=True)
    output.write_text(
        json.dumps(
            {
                "all": [
                    {"doi": "10.1/a", "label": "not_stylized"},
                    {"doi": "10.1/d", "label": "not_stylized"},
                ]
            }
        )
    )
    failure_path = tmp_path / "status/ms_full_v2_download_failures.json"
    failure_path.parent.mkdir(parents=True)
    failure_path.write_text(
        json.dumps(
            {
                "failed": [
                    {
                        "doi": "10.1/a",
                        "reason": "ebsco_exact_not_found",
                        "transient": False,
                    },
                    {
                        "doi": "10.1/b",
                        "reason": "search_results_timeout",
                        "transient": True,
                    },
                    {
                        "doi": "10.1/c",
                        "reason": "ebsco_exact_not_found",
                        "transient": False,
                    },
                    {
                        "doi": "10.1/d",
                        "reason": "search_results_timeout",
                        "transient": True,
                    },
                    {
                        "doi": "10.1/out-of-scope",
                        "reason": "search_results_timeout",
                        "transient": True,
                    },
                ]
            }
        )
    )

    coverage = corpus_coverage([source], tmp_path)

    assert coverage == {
        "total_dois": 4,
        "classified_dois": 2,
        "terminal_download_failures": 1,
        "transient_failure_dois": ["10.1/b"],
        "uncovered_dois": ["10.1/b"],
    }


def test_exclusive_lock_rejects_second_owner(tmp_path):
    path = tmp_path / "status/test.lock"

    with exclusive_lock(path):
        with pytest.raises(RuntimeError, match="already running"):
            with exclusive_lock(path):
                pass


def test_concurrent_lanes_write_separate_atomic_status_files(tmp_path):
    write_status(tmp_path, {"done": 3}, lane="download")
    write_status(tmp_path, {"classified": 2}, lane="classification")
    write_status(tmp_path, {"state": "running"}, lane="orchestrator")

    assert json.loads(
        (tmp_path / "status/ms_full_v2_download.json").read_text()
    )["done"] == 3
    assert json.loads(
        (tmp_path / "status/ms_full_v2_classification.json").read_text()
    )["classified"] == 2
    assert json.loads(
        (tmp_path / "status/ms_full_v2_orchestrator.json").read_text()
    )["state"] == "running"


def test_default_classifier_uses_only_primary_account(
    tmp_path, monkeypatch
):
    source = make_source(tmp_path, [])
    observed = []

    class FakeSupervisor:
        def __init__(self, **kwargs):
            observed.append(kwargs)

        def run(self, _prompt, _schema):
            raise AssertionError("empty source must not call Claude")

    monkeypatch.setattr("stylized_papers.classification.full_runner.ClaudeSupervisor", FakeSupervisor)

    classify_sources([source], tmp_path)

    assert observed == [
        {
            "accounts": (Account("primary", {}),),
            "state_path": tmp_path / "status/ms_full_v2_accounts.json",
        }
    ]


def test_parser_exposes_no_secondary_controls():
    help_text = runner._parser().format_help()

    assert "secondary" not in help_text.casefold()


def test_completed_batch_is_checkpointed_before_later_batch_failure(tmp_path):
    source = make_source(tmp_path, ["10.1/a", "10.1/b", "10.1/c"])
    install_pdfs(tmp_path, source)
    calls = 0

    def failing_second_batch(items):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("provider stopped")
        return accepted(items)

    with pytest.raises(RuntimeError, match="provider stopped"):
        classify_sources(
            [source], tmp_path, batch_classifier=failing_second_batch, batch_size=2
        )

    saved = json.loads(result_path(tmp_path, source).read_text())
    assert [record["doi"] for record in saved["all"]] == ["10.1/a", "10.1/b"]


def test_resume_is_idempotent_and_skips_completed_dois(tmp_path):
    source = make_source(tmp_path, ["10.1/a", "10.1/b"])
    install_pdfs(tmp_path, source)
    classify_sources([source], tmp_path, batch_classifier=accepted, batch_size=1)
    calls = []

    def should_not_run(items):
        calls.append(items)
        return accepted(items)

    summary = classify_sources(
        [source],
        tmp_path,
        batch_classifier=should_not_run,
        batch_size=1,
        resume=True,
    )

    assert calls == []
    assert summary["classified"] == 2


def test_resume_refuses_version_incompatible_output(tmp_path):
    source = make_source(tmp_path, [])
    output = result_path(tmp_path, source)
    output.parent.mkdir(parents=True)
    output.write_text(json.dumps({"schema_version": "old", "all": []}))

    with pytest.raises(ValueError, match="version-incompatible"):
        classify_sources(
            [source], tmp_path, batch_classifier=accepted, resume=True
        )
