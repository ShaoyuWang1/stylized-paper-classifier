import json
from pathlib import Path

import pytest

from stylized_papers.classification.reference_set import (
    ANCHOR_DOIS,
    audit_record_is_complete,
    is_research_record,
    load_legacy_records,
    sample_reference_records,
)
from stylized_papers.tools.reference_audit import (
    attach_codex_audits,
    build_reference_records,
    candidate_is_current,
    candidate_versions_are_current,
    estimated_judge_calls,
    resolve_reference_pdfs,
    run_candidates,
    select_pending_candidates,
    summarize_records,
    write_checkpoint_atomic,
)


def records() -> list[dict]:
    output = []
    rules = [
        "S1_abstract_positive",
        "S1_abstract_negative",
        "S2_department",
        "S3_llm",
    ]
    labels = ["stylized", "not_stylized", "uncertain"]
    for index in range(48):
        output.append(
            {
                "doi": f"10.0000/{index:03d}",
                "title": f"Paper {index}",
                "abstract": "Abstract",
                "label": labels[index % len(labels)],
                "rule": rules[index % len(rules)],
                "pdf_path": f"paper-{index}.pdf" if index % 2 else None,
                "_journal": ["ms", "msom", "poms"][index % 3],
                "_year": 2020 + index % 4,
                "_month": 1 + index % 12,
                "_pdf_available": bool(index % 2),
            }
        )
    output.append(
        {
            "doi": ANCHOR_DOIS[0],
            "title": "Anchor",
            "abstract": "Anchor abstract",
            "label": "stylized",
            "rule": "S2_department",
            "pdf_path": None,
            "_journal": "ms",
            "_year": 2022,
            "_month": 6,
            "_pdf_available": False,
        }
    )
    return output


def test_sampling_is_deterministic_and_input_order_independent():
    forward = sample_reference_records(records(), n=30, seed=20260713)
    reverse = sample_reference_records(list(reversed(records())), n=30, seed=20260713)

    assert [item["doi"] for item in forward] == [item["doi"] for item in reverse]


def test_front_matter_is_excluded_without_filtering_real_research_titles():
    assert not is_research_record({"title": "Editorial Board"})
    assert not is_research_record({"title": "Issue Information"})
    assert not is_research_record({"title": "Erratum to “A Paper”"})
    assert not is_research_record({"title": "Editorial Statement—Finance"})
    assert not is_research_record({"title": "2023 Reviewers and Editors"})
    assert not is_research_record(
        {"title": "Acknowledgment to Editors and Reviewers (2021)"}
    )
    assert not is_research_record(
        {"title": "Acknowledgments to Editors and Reviewers (2024)"}
    )
    assert not is_research_record({"title": "Research and Management Insights"})
    assert not is_research_record({"title": "From the Editor"})
    assert not is_research_record(
        {"title": "From the Editor—A Vision for Increasing Our Impact"}
    )
    assert is_research_record(
        {"title": "The Value of Editorial Reviews for a Content Platform"}
    )
    assert is_research_record(
        {"title": "The Editor and the Algorithm: Recommendation Technology in Online News"}
    )


def test_call_for_papers_heading_is_excluded_without_matching_research_topic():
    assert not is_research_record(
        {
            "title": (
                "Call for Papers—Management Science Virtual Special Issue "
                "on Digital Finance"
            )
        }
    )
    assert not is_research_record(
        {"title": "Call for Papers: Special Issue on Market Design"}
    )
    assert is_research_record(
        {"title": "Call for Papers Markets and Research Diversity"}
    )
    assert is_research_record(
        {"title": "Do Calls for Papers Increase Submission Diversity?"}
    )


def test_annual_service_awards_are_excluded_without_matching_award_research():
    assert not is_research_record(
        {"title": "2015 <i>Management Science</i> Service Awards"}
    )
    assert not is_research_record(
        {
            "title": (
                "2025\n                    <i>Management Science</i>\n"
                "                    Service Awards"
            )
        }
    )
    assert not is_research_record(
        {"title": "2026 Management Science Service Awards"}
    )
    assert is_research_record(
        {"title": "How Service Awards Affect Employee Retention"}
    )
    assert is_research_record(
        {"title": "2025 Management Science Service Awards and Employee Motivation"}
    )


def test_in_memoriam_heading_is_excluded_without_matching_research_topic():
    assert not is_research_record({"title": "In Memoriam"})
    assert not is_research_record(
        {
            "title": (
                "In Memoriam: The Pioneering Contributions of Martin K. Starr, "
                "Editor-in-Chief of Management Science"
            )
        }
    )
    assert is_research_record(
        {"title": "In Memoriam Practices and Organizational Identity"}
    )
    assert is_research_record(
        {"title": "The In Memoriam Effect on Organizational Identity"}
    )


def test_sampling_has_no_duplicate_dois_and_includes_available_anchors():
    duplicated = records() + [dict(records()[0])]
    sample = sample_reference_records(duplicated, n=30, seed=20260713)
    dois = [item["doi"] for item in sample]

    assert len(dois) == len(set(dois))
    assert ANCHOR_DOIS[0] in dois


def test_sampling_represents_each_high_level_rule_family_when_n_permits():
    sample = sample_reference_records(records(), n=30, seed=20260713)

    assert {item["_rule_family"] for item in sample} >= {
        "S1_positive",
        "S1_negative",
        "S2",
        "S3",
    }


def test_sampling_fills_proportionally_after_each_stratum_is_represented():
    skewed = []
    for index in range(100):
        skewed.append(
            {
                "doi": f"10.9/{index}",
                "title": f"Paper {index}",
                "label": "stylized" if index < 90 else "not_stylized",
                "rule": "S3_llm",
                "_journal": "ms",
                "_pdf_available": True,
            }
        )

    sample = sample_reference_records(skewed, n=50, seed=20260713)
    counts = {
        label: sum(item["label"] == label for item in sample)
        for label in {"stylized", "not_stylized"}
    }

    assert counts == {"stylized": 45, "not_stylized": 5}


def test_load_legacy_records_adds_provenance_and_real_pdf_status(tmp_path):
    existing_pdf = tmp_path / "paper.pdf"
    existing_pdf.write_bytes(b"pdf")
    result_file = tmp_path / "2024-04.json"
    result_file.write_text(
        json.dumps(
            {
                "journal_abbr": "MS",
                "year": 2024,
                "month": 4,
                "all": [
                    {
                        "doi": "10.1/a",
                        "title": "A",
                        "abstract": "",
                        "label": "stylized",
                        "rule": "S3_llm",
                        "pdf_path": str(existing_pdf),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded = load_legacy_records([result_file])

    assert loaded[0]["_journal"] == "ms"
    assert loaded[0]["_year"] == 2024
    assert loaded[0]["_month"] == 4
    assert loaded[0]["_pdf_available"] is True
    assert loaded[0]["_result_file"] == str(result_file)


def test_reference_record_requires_independent_codex_audit():
    candidate_only = {
        "doi": "10.1/a",
        "input_fingerprint": "fp",
        "candidate_judging": {"judge_a": {}, "judge_b": {}},
        "codex_audit": None,
    }
    completed = {
        **candidate_only,
        "codex_audit": {
            "label": "stylized_core",
            "evidence": [{"page": 6, "text": "Consider two firms."}],
            "rationale": "Analytical model is the primary contribution.",
        },
    }

    assert not audit_record_is_complete(candidate_only)
    assert audit_record_is_complete(completed)


def test_attach_codex_audits_requires_matching_order_and_doi():
    records = [
        {"sample_order": 1, "doi": "10.1/a", "codex_audit": None},
        {"sample_order": 2, "doi": "10.1/b", "codex_audit": None},
    ]
    audit = {
        "pilot_order": 1,
        "doi": "10.1/a",
        "label": "stylized_core",
        "evidence": [{"source": "pdf", "page": 4, "text": "Two firms."}],
        "rationale": "The analytical model is the primary contribution.",
        "audit_status": "complete",
    }

    attached = attach_codex_audits(records, [audit])

    assert attached == 1
    assert records[0]["codex_audit"] == audit
    assert records[1]["codex_audit"] is None

    mismatched = {**audit, "doi": "10.1/wrong"}
    with pytest.raises(ValueError, match="order/DOI mismatch"):
        attach_codex_audits(records, [mismatched])


def test_build_reference_records_is_stable_and_preserves_existing_audit():
    prior = {
        "doi": ANCHOR_DOIS[0],
        "codex_audit": {
            "label": "not_stylized",
            "evidence": [{"page": 5, "text": "field experiment"}],
            "rationale": "The primary contribution is experimental.",
        },
        "candidate_judging": {"input_fingerprint": "old"},
    }

    built = build_reference_records(
        records(),
        n=20,
        seed=20260713,
        existing=[prior],
    )

    assert [item["sample_order"] for item in built] == list(range(1, 21))
    anchor = next(item for item in built if item["doi"] == ANCHOR_DOIS[0])
    assert anchor["codex_audit"] == prior["codex_audit"]
    assert anchor["candidate_judging"] == prior["candidate_judging"]


def test_current_candidate_requires_fingerprint_and_all_versions():
    versions = {
        "schema_version": "2",
        "parser_version": "p",
        "classifier_version": "c",
        "rubric_version": "r",
        "judge_config": {"model": "x"},
    }
    record = {
        "candidate_judging": {
            "input_fingerprint": "fp",
            **versions,
            "decision": {"label": "stylized_core"},
        }
    }

    assert candidate_is_current(record, "fp", versions)
    assert not candidate_is_current(record, "changed", versions)
    assert not candidate_is_current(record, "fp", {**versions, "rubric_version": "r2"})
    assert candidate_versions_are_current(record, versions)
    assert not candidate_versions_are_current(
        record,
        {**versions, "rubric_version": "r2"},
    )


def test_pending_selection_and_estimate_are_explicit_and_rate_safe():
    sample = [{"doi": f"10.1/{index}"} for index in range(10)]

    selected = select_pending_candidates(sample, limit=8, rate=12)

    assert len(selected) == 4  # reserve worst-case three calls per paper
    assert estimated_judge_calls(selected) == (8, 12)
    assert estimated_judge_calls(sample) == (20, 30)


def test_summary_reports_strata_missing_pdf_and_anchor_coverage():
    sample = sample_reference_records(records(), n=20, seed=20260713)

    summary = summarize_records(sample)

    assert summary["total"] == 20
    assert summary["missing_pdf"] > 0
    assert summary["anchors_present"] == [ANCHOR_DOIS[0]]
    assert sum(summary["strata"].values()) == 20


def test_checkpoint_write_is_atomic_json(tmp_path):
    path = tmp_path / "checkpoint.json"
    write_checkpoint_atomic(path, {"pending_doi": "10.1/a", "calls": 2})

    assert json.loads(path.read_text()) == {
        "pending_doi": "10.1/a",
        "calls": 2,
    }
    assert not Path(str(path) + ".tmp").exists()


def test_reference_pdf_status_uses_resolved_canonical_path(tmp_path):
    pdf = tmp_path / "work/ms/2024-04/24MS-A Paper.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"pdf")
    raw = {
        "doi": "10.1/a",
        "title": "A Paper",
        "pdf_path": "stale/a.pdf",
        "_journal": "ms",
        "_year": 2024,
        "_month": 4,
        "_pdf_available": False,
    }

    resolved = resolve_reference_pdfs([raw], root=tmp_path)

    assert resolved[0]["_recorded_pdf_path"] == "stale/a.pdf"
    assert resolved[0]["pdf_path"] == str(pdf)
    assert resolved[0]["_pdf_available"] is True


def test_total_transport_failure_preserves_previous_candidate(tmp_path):
    previous = {"decision": {"label": "stylized_core"}, "parser_version": "old"}
    record = {
        "doi": "10.1/a",
        "title": "A",
        "abstract": "Abstract",
        "keywords": [],
        "pdf_path": None,
        "candidate_judging": previous,
    }

    def unavailable(*_):
        raise RuntimeError("session limit")

    with pytest.raises(RuntimeError, match="all judge attempts failed"):
        run_candidates(
            [record],
            tmp_path / "audit.jsonl",
            tmp_path / "checkpoint.json",
            limit=1,
            rate=3,
            transport=unavailable,
        )

    assert record["candidate_judging"] is previous
    checkpoint = json.loads((tmp_path / "checkpoint.json").read_text())
    assert checkpoint["status"] == "transport_failed"
    assert "session limit" in checkpoint["attempt_errors"]["judge_a"]
