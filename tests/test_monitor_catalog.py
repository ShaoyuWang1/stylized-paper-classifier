import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pypdf import PdfWriter

from stylized_papers.classification.models import CLASSIFIER_VERSION, SCHEMA_VERSION
import stylized_papers.monitoring.catalog as catalog_module
from stylized_papers.monitoring.catalog import (
    V2_MONTH_CACHE_LIMIT,
    CatalogRepository,
    make_record_id,
    summarize_reason,
)
from stylized_papers.download.pdf_locator import candidate_pdf_paths
from stylized_papers.download.pdf_validator import PdfValidation


def install_legacy_month(
    root: Path,
    journal: str,
    period: str,
    records: list[dict],
    *,
    journal_name: str | None = None,
) -> Path:
    path = root / "results" / journal / f"{period}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    year, month = (int(value) for value in period.split("-"))
    path.write_text(
        json.dumps(
            {
                "journal": journal_name,
                "journal_abbr": journal.upper(),
                "year": year,
                "month": month,
                "all": records,
            }
        ),
        encoding="utf-8",
    )
    return path


def install_metadata_month(
    root: Path,
    journal: str,
    period: str,
    records: list[dict],
    *,
    journal_name: str | None = None,
) -> Path:
    path = root / "metadata_v2" / journal / f"{period}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    year, month = (int(value) for value in period.split("-"))
    path.write_text(
        json.dumps(
            {
                "journal": journal_name,
                "journal_abbr": journal.upper(),
                "year": year,
                "month": month,
                "all": records,
            }
        ),
        encoding="utf-8",
    )
    return path


def install_v2_month(
    root: Path,
    journal: str,
    period: str,
    records: list[dict],
    *,
    namespace: str = CLASSIFIER_VERSION,
    classifier_version: str = CLASSIFIER_VERSION,
    schema_version: str = SCHEMA_VERSION,
) -> Path:
    path = root / "results_v2" / namespace / journal / f"{period}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "classifier_version": classifier_version,
                "schema_version": schema_version,
                "all": records,
            }
        ),
        encoding="utf-8",
    )
    return path


def v2_record(
    doi: str,
    *,
    title: str = "A",
    label: str = "hybrid",
    reason: str = "Final v2 reason",
) -> dict:
    judge = {
        "label": label,
        "rationale": "Judge rationale",
        "primary_contribution": "Analytical model with empirical validation",
        "actors": ["firm", "consumer"],
        "decisions": ["price"],
        "analytical_tools": ["Nash equilibrium"],
        "empirical_role": "validation",
        "missing_evidence": ["payoff table"],
        "supporting_evidence": [
            {
                "kind": "model",
                "page": 7,
                "text": "The firm chooses price before demand realizes.",
                "heading": "3. Model",
                "page_text": "must not escape",
                "quote_id": "Q1",
            }
        ],
        "opposing_evidence": [
            {
                "kind": "empirical",
                "page": 15,
                "text": "We estimate the demand parameters.",
                "heading": "5. Estimation",
                "model_text": "must not escape",
            }
        ],
        "has_substantive_analytical_model": True,
        "technical_method_is_contribution": False,
        "conclusion_text": "must not escape",
    }
    return {
        "doi": doi,
        "title": title,
        "label": label,
        "evidence": {
            "page_text": {"7": "raw extracted corpus"},
            "model_text": "raw model dump",
            "conclusion_text": "raw conclusion dump",
        },
        "decision": {
            "label": label,
            "reason": reason,
            "judge_a": judge,
            "judge_b": {**judge, "rationale": "Second judge rationale"},
            "adjudication": None,
            "evidence_valid": True,
            "abstained": False,
            "attempt_errors": {"judge_a": "one recoverable warning"},
            "page_text": "must not escape",
        },
    }


def write_valid_pdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def install_failure_ledger(
    root: Path,
    journal: str,
    records: list[dict],
) -> Path:
    path = root / "status" / f"{journal}_full_v2_download_failures.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"failed": records}), encoding="utf-8")
    return path


def test_catalog_discovers_data_backed_journals_and_deduplicates(tmp_path):
    install_legacy_month(
        tmp_path,
        "ms",
        "2015-01",
        [
            {"doi": "10.1/A", "title": "Research A"},
            {"doi": "", "title": "No DOI Paper"},
            {"doi": "10.1/front", "title": "Editorial Board"},
        ],
        journal_name="Management Science",
    )
    install_legacy_month(
        tmp_path,
        "ms",
        "2015-02",
        [{"doi": " 10.1/a ", "title": "Duplicate A"}],
    )

    repo = CatalogRepository(tmp_path)
    payload = repo.catalog()
    january = repo.month_records("ms", 2015, 1)
    february = repo.month_records("ms", 2015, 2)

    assert [item["key"] for item in payload["journals"]] == ["ms"]
    assert payload["journals"][0]["name"] == "Management Science"
    assert [row["title"] for row in january] == ["Research A", "No DOI Paper"]
    assert february == []
    assert january[0]["doi"] == "10.1/a"
    assert january[1]["doi"] == ""
    assert len(january[1]["record_id"]) == 32
    assert january[0]["_baseline"]["title"] == "Research A"
    assert january[0]["_classification"] is None


def test_catalog_reports_compact_dynamic_journal_summaries_without_full_validation(
    tmp_path,
    monkeypatch,
):
    ms_records = [
        {"doi": "10.1/recovered", "title": "Recovered"},
        {"doi": "10.1/pending", "title": "Pending"},
    ]
    install_metadata_month(tmp_path, "ms", "2026-01", ms_records)
    install_v2_month(
        tmp_path,
        "ms",
        "2026-01",
        [v2_record("10.1/recovered", title="Recovered")],
    )
    recovered = write_valid_pdf(
        candidate_pdf_paths(
            ms_records[0],
            "ms",
            2026,
            1,
            root=tmp_path,
        )[0]
    )
    physical = recovered.parent / "physical-but-invalid.pdf"
    physical.write_bytes(b"not a validated PDF")
    second_physical = tmp_path / "papers/ms/2026/2026-01/another-invalid.pdf"
    second_physical.parent.mkdir(parents=True)
    second_physical.write_bytes(b"also not a validated PDF")
    external = write_valid_pdf(tmp_path / "private/external.pdf")
    (recovered.parent / "external-link.pdf").symlink_to(external)
    install_failure_ledger(
        tmp_path,
        "ms",
        [
            {
                "doi": "10.1/recovered",
                "title": "Recovered",
                "year": 2026,
                "month": 1,
                "reason": "ebsco_exact_not_found",
                "transient": False,
                "attempts": 1,
            },
            {
                "doi": "10.1/missing",
                "title": "Missing",
                "year": 2026,
                "month": 1,
                "reason": "ebsco_exact_not_found",
                "transient": False,
                "attempts": 1,
            },
        ],
    )
    install_legacy_month(
        tmp_path,
        "poms",
        "2026-01",
        [
            {
                "doi": "10.2/classified",
                "title": "Classified",
                "label": "stylized",
            },
            {"doi": "10.2/pending", "title": "Pending"},
        ],
        journal_name="Production and Operations Management",
    )
    validation_calls = []
    original_validate = catalog_module.validate_pdf

    def counting_validate(path):
        validation_calls.append(Path(path))
        return original_validate(path)

    monkeypatch.setattr(catalog_module, "validate_pdf", counting_validate)
    repo = CatalogRepository(tmp_path)

    def forbidden_paper_rows(*_args, **_kwargs):
        raise AssertionError("catalog summary must not enumerate month paper APIs")

    monkeypatch.setattr(repo, "paper_rows", forbidden_paper_rows)

    catalog = repo.catalog()
    journals = {journal["key"]: journal for journal in catalog["journals"]}

    assert set(journals) == {"ms", "poms"}
    summary_fields = (
        "canonical_papers",
        "classified_papers",
        "pending_papers",
        "local_files",
        "local_files_validated",
        "unresolved_failures",
        "ledger_available",
    )
    assert {key: journals["ms"][key] for key in summary_fields} == {
        "canonical_papers": 2,
        "classified_papers": 1,
        "pending_papers": 1,
        "local_files": 3,
        "local_files_validated": False,
        "unresolved_failures": 1,
        "ledger_available": True,
    }
    assert {key: journals["poms"][key] for key in summary_fields} == {
        "canonical_papers": 2,
        "classified_papers": 1,
        "pending_papers": 1,
        "local_files": 0,
        "local_files_validated": False,
        "unresolved_failures": None,
        "ledger_available": False,
    }
    assert validation_calls == [recovered.resolve()]


def test_catalog_classification_summary_overlays_only_canonical_identities(tmp_path):
    repeated_id = make_record_id("ms", 2026, 1, "", "Repeated", 0)
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [
            {"doi": "10.1/a", "title": "A"},
            {"doi": "10.1/b", "title": "B"},
            {"doi": "", "title": "Title matched"},
            {"doi": "", "title": "Repeated"},
            {"doi": "", "title": "Repeated"},
        ],
    )
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-02",
        [{"doi": "10.1/d", "title": "D"}],
    )
    explicit_no_doi = v2_record("", title="Repeated")
    explicit_no_doi["record_id"] = repeated_id
    install_v2_month(
        tmp_path,
        "ms",
        "2026-01",
        [
            v2_record("10.1/a", title="A"),
            v2_record("10.1/a", title="A duplicate"),
            v2_record("10.1/stale", title="Noncanonical"),
            v2_record("", title="Title matched"),
            v2_record("", title="Wrong title"),
            explicit_no_doi,
            v2_record("", title="Repeated"),
        ],
    )
    install_v2_month(
        tmp_path,
        "ms",
        "2026-02",
        [
            v2_record("10.1/a", title="A copied into wrong month"),
            v2_record("10.1/stale", title="Still noncanonical"),
        ],
    )

    summary = CatalogRepository(tmp_path).catalog()["journals"][0]

    assert summary["canonical_papers"] == 6
    assert summary["classified_papers"] == 4
    assert summary["pending_papers"] == 2


def test_overview_classification_keeps_v2_and_legacy_positive_schemas_separate(
    tmp_path,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [
            {"doi": "10.1/core", "title": "Core"},
            {"doi": "10.1/hybrid", "title": "Hybrid"},
            {"doi": "10.1/pending", "title": "Pending"},
        ],
    )
    install_v2_month(
        tmp_path,
        "ms",
        "2026-01",
        [
            v2_record("10.1/core", title="Core", label="stylized_core"),
            v2_record("10.1/hybrid", title="Hybrid", label="hybrid"),
        ],
    )
    install_legacy_month(
        tmp_path,
        "poms",
        "2026-01",
        [
            {"doi": "10.2/legacy", "title": "Legacy", "label": "stylized"},
            {
                "doi": "10.2/no",
                "title": "No",
                "label": "not_stylized",
            },
        ],
    )

    payload = CatalogRepository(tmp_path).overview_projection(
        include_full_text=False
    )
    journals = {row["key"]: row for row in payload["journals"]}

    assert journals["ms"]["classified"] == 2
    assert journals["ms"]["pending"] == 1
    assert journals["ms"]["labels"] == {
        "stylized_core": 1,
        "hybrid": 1,
        "legacy_stylized": 0,
        "not_stylized": 0,
        "uncertain": 0,
    }
    assert journals["poms"]["labels"]["stylized_core"] is None
    assert journals["poms"]["labels"]["hybrid"] is None
    assert journals["poms"]["labels"]["legacy_stylized"] == 1
    assert payload["aggregate"]["labels"]["stylized_core"] == 1
    assert payload["aggregate"]["labels"]["legacy_stylized"] == 1


def test_catalog_classification_summary_cache_tracks_inode_and_reuses_files(
    tmp_path,
    monkeypatch,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A"}],
    )
    result = install_v2_month(
        tmp_path,
        "ms",
        "2026-01",
        [v2_record("10.1/a", label="hybrid")],
    )
    loads = 0
    original_loader = CatalogRepository._load_json_object

    def counting_loader(path):
        nonlocal loads
        if "results_v2" in Path(path).parts:
            loads += 1
        return original_loader(path)

    monkeypatch.setattr(
        CatalogRepository,
        "_load_json_object",
        staticmethod(counting_loader),
    )
    repo = CatalogRepository(tmp_path)

    first = repo.catalog()["journals"][0]
    second = repo.catalog()["journals"][0]

    assert first["classified_papers"] == 1
    assert second["classified_papers"] == 1
    assert loads == 1

    original = result.stat()
    replacement = result.with_suffix(".replacement")
    replacement.write_text(
        result.read_text(encoding="utf-8").replace("hybrid", "xxxxxx"),
        encoding="utf-8",
    )
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(result)
    current = result.stat()
    assert (current.st_size, current.st_mtime_ns) == (
        original.st_size,
        original.st_mtime_ns,
    )
    assert (current.st_dev, current.st_ino) != (
        original.st_dev,
        original.st_ino,
    )

    third = repo.catalog()["journals"][0]

    assert third["classified_papers"] == 0
    assert third["pending_papers"] == 1
    assert loads == 2


def test_catalog_classification_summary_abstains_after_two_unstable_loads(
    tmp_path,
    monkeypatch,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A", "label": "stylized"}],
    )
    result = install_v2_month(
        tmp_path,
        "ms",
        "2026-01",
        [v2_record("10.1/a", label="hybrid")],
    )

    def payload(label):
        return {
            "classifier_version": CLASSIFIER_VERSION,
            "schema_version": SCHEMA_VERSION,
            "all": [v2_record("10.1/a", label=label)],
        }

    replacements = []
    for index, label in enumerate(("uncertain", "xxxxxx"), start=1):
        replacement = result.with_name(f"replacement-{index}")
        replacement.write_text(json.dumps(payload(label)), encoding="utf-8")
        replacements.append(replacement)
    original_loader = CatalogRepository._load_json_object
    loads = 0

    def racing_loader(path):
        nonlocal loads
        loaded = original_loader(path)
        if "results_v2" in Path(path).parts:
            replacements[loads].replace(result)
            loads += 1
        return loaded

    monkeypatch.setattr(
        CatalogRepository,
        "_load_json_object",
        staticmethod(racing_loader),
    )

    summary = CatalogRepository(tmp_path).catalog()["journals"][0]

    assert loads == 2
    assert summary["classified_papers"] == 0
    assert summary["pending_papers"] == 1


def test_overview_classification_abstains_after_two_unstable_loads(
    tmp_path,
    monkeypatch,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A", "label": "stylized"}],
    )
    result = install_v2_month(
        tmp_path,
        "ms",
        "2026-01",
        [v2_record("10.1/a", label="hybrid")],
    )

    def payload(label):
        return {
            "classifier_version": CLASSIFIER_VERSION,
            "schema_version": SCHEMA_VERSION,
            "all": [v2_record("10.1/a", label=label)],
        }

    replacements = []
    for index, label in enumerate(("uncertain", "xxxxxx"), start=1):
        replacement = result.with_name(f"overview-replacement-{index}")
        replacement.write_text(json.dumps(payload(label)), encoding="utf-8")
        replacements.append(replacement)
    original_loader = CatalogRepository._load_json_object
    loads = 0

    def racing_loader(path):
        nonlocal loads
        loaded = original_loader(path)
        if "results_v2" in Path(path).parts:
            replacements[loads].replace(result)
            loads += 1
        return loaded

    monkeypatch.setattr(
        CatalogRepository,
        "_load_json_object",
        staticmethod(racing_loader),
    )

    summary = CatalogRepository(tmp_path).overview_projection(
        include_full_text=False
    )["journals"][0]

    assert loads == 2
    assert summary["classified"] is None
    assert summary["pending"] is None
    assert all(value is None for value in summary["labels"].values())


def test_overview_strict_coverage_uses_canonical_records_and_failure_ledger(
    tmp_path,
):
    valid = {"doi": "10.1/valid", "title": "Valid"}
    corrupt = {"doi": "10.1/corrupt", "title": "Corrupt"}
    missing = {"doi": "10.1/missing", "title": "Missing"}
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [
            {"doi": "10.1/front", "title": "Editorial Board"},
            valid,
            corrupt,
        ],
    )
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-02",
        [
            {"doi": " 10.1/VALID ", "title": "Duplicate Valid"},
            missing,
        ],
    )
    install_metadata_month(
        tmp_path,
        "poms",
        "2026-01",
        [{"doi": "10.2/no-ledger", "title": "No Ledger"}],
    )

    valid_pdf = write_valid_pdf(
        candidate_pdf_paths(valid, "ms", 2026, 1, root=tmp_path)[0]
    )
    corrupt_pdf = candidate_pdf_paths(
        corrupt,
        "ms",
        2026,
        1,
        root=tmp_path,
    )[0]
    corrupt_pdf.parent.mkdir(parents=True, exist_ok=True)
    corrupt_pdf.write_bytes(b"not a valid PDF")
    write_valid_pdf(valid_pdf.parent / "orphan.pdf")
    install_failure_ledger(
        tmp_path,
        "ms",
        [
            {
                "doi": "10.1/valid",
                "title": "Valid",
                "year": 2026,
                "month": 1,
                "reason": "ebsco_exact_not_found",
                "transient": False,
                "attempts": 1,
            },
            {
                "doi": "10.1/missing",
                "title": "Missing",
                "year": 2026,
                "month": 2,
                "reason": "ebsco_exact_not_found",
                "transient": False,
                "attempts": 1,
            },
            {
                "doi": "10.1/orphan",
                "title": "Orphan",
                "year": 2026,
                "month": 1,
                "reason": "ebsco_exact_not_found",
                "transient": False,
                "attempts": 1,
            },
        ],
    )

    repo = CatalogRepository(tmp_path)
    cheap = repo.overview_projection(include_full_text=False)
    strict = repo.overview_projection(include_full_text=True)
    strict_journals = {row["key"]: row for row in strict["journals"]}
    strict_journal = strict_journals["ms"]

    assert cheap["journals"][0]["full_text"] is None
    assert cheap["journals"][0]["download_unresolved"] is None
    assert strict_journal["papers"] == 3
    assert strict_journal["full_text"] == 1
    assert strict_journal["download_unresolved"] == 1
    assert strict_journals["poms"]["download_unresolved"] is None
    assert strict["aggregate"]["papers"] == sum(
        row["papers"] for row in strict["journals"]
    )
    assert strict["aggregate"]["full_text"] == sum(
        row["full_text"] for row in strict["journals"]
    )
    assert strict["aggregate"]["download_unresolved"] is None
    assert all(
        "orphan" not in str(value)
        for value in strict["aggregate"].values()
    )


def test_overview_strict_abstains_when_pdf_root_cannot_be_enumerated(
    tmp_path,
    monkeypatch,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A"}],
    )
    blocked = tmp_path / "work" / "ms"
    blocked.mkdir(parents=True)
    original_scandir = os.scandir

    def deny_scandir(path):
        if Path(path).resolve() == blocked.resolve():
            raise PermissionError(13, "Permission denied", str(blocked.resolve()))
        return original_scandir(path)

    monkeypatch.setattr(catalog_module.os, "scandir", deny_scandir)

    payload = CatalogRepository(tmp_path).overview_projection(
        include_full_text=True
    )
    journal = payload["journals"][0]
    serialized = json.dumps(payload, ensure_ascii=False)

    assert journal["full_text"] is None
    assert journal["download_unresolved"] is None
    assert payload["data_warnings"]
    assert "ms" in payload["data_warnings"][0]
    assert str(tmp_path.resolve()) not in serialized


@pytest.mark.parametrize(
    "filename",
    [
        "ms_full_v2_download.json",
        "ms_full_v2_classification.json",
        "ms_full_v2_accounts.json",
        "ms_full_v2_orchestrator.json",
    ],
)
@pytest.mark.parametrize("mutation", ["create", "mtime", "atomic_replace"])
def test_overview_signature_ignores_activity_status_files(
    tmp_path,
    filename,
    mutation,
):
    status = tmp_path / "status"
    status.mkdir()
    path = status / filename
    if mutation != "create":
        path.write_text('{"state":"running"}', encoding="utf-8")
    repo = CatalogRepository(tmp_path)
    before = repo.overview_signature()

    if mutation == "create":
        path.write_text('{"state":"running"}', encoding="utf-8")
    elif mutation == "mtime":
        original = path.stat()
        os.utime(
            path,
            ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000_000),
        )
        assert path.stat().st_mtime_ns != original.st_mtime_ns
    else:
        original = path.stat()
        replacement = status / f".{filename}.replacement"
        replacement.write_bytes(path.read_bytes())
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

    assert repo.overview_signature() == before


def test_overview_signature_tracks_canonical_failure_ledger_lifecycle(tmp_path):
    repo = CatalogRepository(tmp_path)
    before = repo.overview_signature()

    ledger = install_failure_ledger(tmp_path, "ms", [])
    created = repo.overview_signature()
    ledger.write_text(
        json.dumps(
            {
                "failed": [
                    {
                        "doi": "10.1/a",
                        "title": "A",
                        "year": 2026,
                        "month": 1,
                        "reason": "download_failed",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    content_changed = repo.overview_signature()

    original = ledger.stat()
    replacement = ledger.with_name(".failure-ledger.replacement")
    replacement.write_bytes(ledger.read_bytes())
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(ledger)
    current = ledger.stat()
    assert (current.st_size, current.st_mtime_ns) == (
        original.st_size,
        original.st_mtime_ns,
    )
    assert (current.st_dev, current.st_ino) != (
        original.st_dev,
        original.st_ino,
    )
    identity_changed = repo.overview_signature()

    ledger.unlink()
    deleted = repo.overview_signature()

    assert created != before
    assert content_changed != created
    assert identity_changed != content_changed
    assert deleted != identity_changed
    assert deleted == before


def test_overview_signature_tracks_rejected_failure_ledger_symlink_lifecycle(
    tmp_path,
):
    status = tmp_path / "status"
    status.mkdir()
    target = status / "ledger.data"
    target.write_text('{"failed":[]}', encoding="utf-8")
    link = status / "ms_full_v2_download_failures.json"
    repo = CatalogRepository(tmp_path)

    before = repo.overview_signature()
    link.symlink_to(target)
    linked = repo.overview_signature()
    target.write_text('{"failed":[{}]}', encoding="utf-8")
    target_changed = repo.overview_signature()
    link.unlink()
    restored = repo.overview_signature()

    assert linked != before
    assert target_changed == linked
    assert restored == before


def test_overview_signature_ignores_irrelevant_status_symlink_lifecycle(tmp_path):
    status = tmp_path / "status"
    status.mkdir()
    target = status / "activity.data"
    target.write_text('{"state":"running"}', encoding="utf-8")
    link = status / "ms_full_v2_orchestrator.json"
    repo = CatalogRepository(tmp_path)

    before = repo.overview_signature()
    link.symlink_to(target)
    linked = repo.overview_signature()
    target.write_text('{"state":"stopped"}', encoding="utf-8")
    target_changed = repo.overview_signature()
    link.unlink()

    assert linked == before
    assert target_changed == before
    assert repo.overview_signature() == before


def test_overview_signature_probes_irrelevant_status_subdirectories(
    tmp_path,
    monkeypatch,
):
    blocked = tmp_path / "status" / "archive"
    blocked.mkdir(parents=True)
    original_scandir = os.scandir

    def deny_status_subdirectory(path):
        if Path(path) == blocked:
            raise PermissionError(13, "Permission denied", str(blocked))
        return original_scandir(path)

    monkeypatch.setattr(catalog_module.os, "scandir", deny_status_subdirectory)

    with pytest.raises(OSError, match="overview source cannot be enumerated") as error:
        CatalogRepository(tmp_path).overview_signature()

    assert str(tmp_path.resolve()) not in str(error.value)


def test_overview_signature_detects_same_size_same_mtime_atomic_replacement(
    tmp_path,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A"}],
    )
    result = install_v2_month(
        tmp_path,
        "ms",
        "2026-01",
        [v2_record("10.1/a", label="hybrid")],
    )
    repo = CatalogRepository(tmp_path)

    before = repo.overview_signature()
    original = result.stat()
    replacement = result.with_suffix(".replacement")
    replacement.write_bytes(result.read_bytes().replace(b"hybrid", b"xxxxxx"))
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(result)

    assert repo.overview_signature() != before


def test_overview_classification_does_not_fall_back_from_corrupt_v2_to_legacy(
    tmp_path,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A", "label": "stylized"}],
    )
    result = install_v2_month(
        tmp_path,
        "ms",
        "2026-01",
        [v2_record("10.1/a", label="hybrid")],
    )
    result.write_text("{not-json", encoding="utf-8")

    payload = CatalogRepository(tmp_path).overview_projection(
        include_full_text=False
    )
    journal = payload["journals"][0]

    assert journal["classified"] is None
    assert journal["pending"] is None
    assert all(value is None for value in journal["labels"].values())
    assert payload["data_warnings"]
    assert str(tmp_path.resolve()) not in json.dumps(payload, ensure_ascii=False)


def test_overview_classification_abstains_for_whole_journal_on_partial_v2_error(
    tmp_path,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A"}],
    )
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-02",
        [{"doi": "10.1/b", "title": "B"}],
    )
    install_v2_month(
        tmp_path,
        "ms",
        "2026-01",
        [v2_record("10.1/a", label="stylized_core")],
    )
    corrupt = install_v2_month(
        tmp_path,
        "ms",
        "2026-02",
        [v2_record("10.1/b", label="hybrid")],
    )
    corrupt.write_text("[]", encoding="utf-8")

    journal = CatalogRepository(tmp_path).overview_projection(
        include_full_text=False
    )["journals"][0]

    assert journal["classified"] is None
    assert journal["pending"] is None
    assert all(value is None for value in journal["labels"].values())


@pytest.mark.parametrize("mutation", ["corrupt", "failed_not_list", "malformed_row"])
def test_overview_unresolved_abstains_when_failure_ledger_is_incomplete(
    tmp_path,
    mutation,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A"}],
    )
    ledger = install_failure_ledger(tmp_path, "ms", [])
    if mutation == "corrupt":
        ledger.write_text("{not-json", encoding="utf-8")
    elif mutation == "failed_not_list":
        ledger.write_text(json.dumps({"failed": {}}), encoding="utf-8")
    else:
        ledger.write_text(
            json.dumps({"failed": [{"doi": "10.1/a", "title": "A"}]}),
            encoding="utf-8",
        )

    repo = CatalogRepository(tmp_path)
    download = repo.download_rows("ms")
    overview = repo.overview_projection(include_full_text=True)

    assert download["ledger_available"] is True
    assert overview["journals"][0]["download_unresolved"] is None
    assert overview["data_warnings"]


def test_overview_signature_sanitizes_source_probe_permission_error(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "results"
    source.mkdir()
    original_lstat = Path.lstat

    def deny_source(path):
        if Path(path) == source:
            raise PermissionError(13, "Permission denied", str(source))
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", deny_source)

    with pytest.raises(OSError, match="overview source cannot be enumerated") as error:
        CatalogRepository(tmp_path).overview_signature()

    assert str(tmp_path.resolve()) not in str(error.value)


def test_overview_signature_rejects_dangling_top_level_source_symlink(tmp_path):
    (tmp_path / "results").symlink_to(
        tmp_path / "missing-results",
        target_is_directory=True,
    )

    with pytest.raises(OSError, match="overview source is not a local directory"):
        CatalogRepository(tmp_path).overview_signature()


def test_internal_canonical_month_symlink_is_not_a_projection_input(tmp_path):
    directory = tmp_path / "metadata_v2" / "ms"
    directory.mkdir(parents=True)
    target = directory / "canonical.data"
    target.write_text(
        json.dumps({"journal": "MS", "all": [{"doi": "10.1/a", "title": "A"}]}),
        encoding="utf-8",
    )
    (directory / "2026-01.json").symlink_to(target)
    repo = CatalogRepository(tmp_path)

    before = repo.overview_signature()
    assert repo.catalog()["journals"] == []
    target.write_text(
        json.dumps({"journal": "MS", "all": [{"doi": "10.1/b", "title": "B"}]}),
        encoding="utf-8",
    )

    assert repo.overview_signature() == before
    assert repo.catalog()["journals"] == []


def test_internal_authoritative_v2_month_symlink_abstains_without_signature_drift(
    tmp_path,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A", "label": "stylized"}],
    )
    directory = tmp_path / "results_v2" / CLASSIFIER_VERSION / "ms"
    directory.mkdir(parents=True)
    target = directory / "classification.data"
    target.write_text(
        json.dumps(
            {
                "classifier_version": CLASSIFIER_VERSION,
                "schema_version": SCHEMA_VERSION,
                "all": [v2_record("10.1/a", label="hybrid")],
            }
        ),
        encoding="utf-8",
    )
    (directory / "2026-01.json").symlink_to(target)
    repo = CatalogRepository(tmp_path)

    before = repo.overview_signature()
    journal = repo.overview_projection(include_full_text=False)["journals"][0]
    target.write_text(target.read_text(encoding="utf-8").replace("hybrid", "xxxxxx"))

    assert journal["classified"] is None
    assert journal["pending"] is None
    assert repo.overview_signature() == before


def test_internal_ledger_symlink_is_rejected_without_signature_drift(tmp_path):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A"}],
    )
    status = tmp_path / "status"
    status.mkdir()
    target = status / "ledger.data"
    failure = {
        "doi": "10.1/a",
        "title": "A",
        "year": 2026,
        "month": 1,
        "reason": "download_failed",
    }
    target.write_text(json.dumps({"failed": [failure]}), encoding="utf-8")
    (status / "ms_full_v2_download_failures.json").symlink_to(target)
    repo = CatalogRepository(tmp_path)

    before = repo.overview_signature()
    download = repo.download_rows("ms")
    overview = repo.overview_projection(include_full_text=True)
    target.write_text(json.dumps({"failed": []}), encoding="utf-8")

    assert download["ledger_available"] is False
    assert overview["journals"][0]["download_unresolved"] is None
    assert repo.overview_signature() == before


def test_internal_pdf_file_symlink_is_rejected_without_signature_drift(tmp_path):
    entry = {"doi": "10.1/a", "title": "A"}
    install_metadata_month(tmp_path, "ms", "2026-01", [entry])
    candidate = candidate_pdf_paths(entry, "ms", 2026, 1, root=tmp_path)[0]
    target = candidate.parents[1] / "private" / "paper.data"
    write_valid_pdf(target)
    candidate.parent.mkdir(parents=True)
    candidate.symlink_to(target)
    repo = CatalogRepository(tmp_path)

    before = repo.overview_signature()
    journal = repo.overview_projection(include_full_text=True)["journals"][0]
    target.write_bytes(b"not a PDF")

    assert journal["full_text"] == 0
    assert repo.overview_signature() == before


def test_internal_pdf_intermediate_directory_symlink_is_rejected(tmp_path):
    entry = {"doi": "10.1/a", "title": "A"}
    install_metadata_month(tmp_path, "ms", "2026-01", [entry])
    candidate = candidate_pdf_paths(entry, "ms", 2026, 1, root=tmp_path)[0]
    linked_directory = candidate.parent
    target_directory = linked_directory.parent / "internal-month"
    write_valid_pdf(target_directory / candidate.name)
    linked_directory.parent.mkdir(parents=True, exist_ok=True)
    linked_directory.symlink_to(target_directory, target_is_directory=True)

    journal = CatalogRepository(tmp_path).overview_projection(
        include_full_text=True
    )["journals"][0]

    assert journal["full_text"] == 0


def test_overview_signature_tracks_rejected_v2_month_symlink_lifecycle(tmp_path):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A", "label": "stylized"}],
    )
    directory = tmp_path / "results_v2" / CLASSIFIER_VERSION / "ms"
    directory.mkdir(parents=True)
    target = directory / "classification.data"
    target.write_text(
        json.dumps(
            {
                "classifier_version": CLASSIFIER_VERSION,
                "schema_version": SCHEMA_VERSION,
                "all": [v2_record("10.1/a", label="hybrid")],
            }
        ),
        encoding="utf-8",
    )
    link = directory / "2026-01.json"
    repo = CatalogRepository(tmp_path)

    before = repo.overview_signature()
    before_journal = repo.overview_projection(include_full_text=False)["journals"][0]
    link.symlink_to(target)
    linked = repo.overview_signature()
    linked_journal = repo.overview_projection(include_full_text=False)["journals"][0]
    link.unlink()
    restored = repo.overview_signature()
    restored_journal = repo.overview_projection(include_full_text=False)["journals"][0]

    assert before_journal["classified"] == 1
    assert linked != before
    assert linked_journal["classified"] is None
    assert linked_journal["pending"] is None
    assert restored == before
    assert restored_journal["classified"] == 1


def test_overview_signature_tracks_rejected_v2_journal_directory_symlink(
    tmp_path,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A", "label": "stylized"}],
    )
    namespace = tmp_path / "results_v2" / CLASSIFIER_VERSION
    target = namespace / "internal-ms.data"
    target.mkdir(parents=True)
    link = namespace / "ms"
    repo = CatalogRepository(tmp_path)

    before = repo.overview_signature()
    link.symlink_to(target, target_is_directory=True)
    linked = repo.overview_signature()
    linked_journal = repo.overview_projection(include_full_text=False)["journals"][0]
    link.unlink()

    assert linked != before
    assert linked_journal["classified"] is None
    assert repo.overview_signature() == before
    assert repo.overview_projection(include_full_text=False)["journals"][0][
        "classified"
    ] == 1


@pytest.mark.parametrize("storage", ["work", "papers"])
def test_overview_strict_abstains_when_configured_pdf_root_probe_fails(
    tmp_path,
    monkeypatch,
    storage,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2026-01",
        [{"doi": "10.1/a", "title": "A"}],
    )
    install_failure_ledger(tmp_path, "ms", [])
    blocked = tmp_path / storage / "ms"
    blocked.mkdir(parents=True)
    original_lstat = Path.lstat

    def deny_pdf_root(path):
        if Path(path) == blocked:
            raise PermissionError(13, "Permission denied", str(blocked))
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", deny_pdf_root)

    payload = CatalogRepository(tmp_path).overview_projection(
        include_full_text=True
    )
    journal = payload["journals"][0]
    serialized = json.dumps(payload, ensure_ascii=False)

    assert journal["full_text"] is None
    assert journal["download_unresolved"] is None
    assert payload["data_warnings"]
    assert payload["data_warnings"][0].startswith("ms:")
    assert str(tmp_path.resolve()) not in serialized


def test_results_baseline_precedes_metadata_and_unsafe_directories_are_ignored(
    tmp_path,
):
    install_metadata_month(
        tmp_path,
        "poms",
        "2020-03",
        [{"doi": "10.1/metadata", "title": "Metadata Copy"}],
    )
    install_legacy_month(
        tmp_path,
        "poms",
        "2020-03",
        [{"doi": "10.1/result", "title": "Result Copy"}],
        journal_name="Production and Operations Management",
    )
    install_legacy_month(
        tmp_path,
        "UpperCase",
        "2020-03",
        [{"doi": "10.1/upper", "title": "Upper"}],
    )

    repo = CatalogRepository(tmp_path)

    assert [item["key"] for item in repo.catalog()["journals"]] == ["poms"]
    assert repo.catalog()["journals"][0]["name"] == (
        "Production and Operations Management"
    )
    assert [row["title"] for row in repo.month_records("poms", 2020, 3)] == [
        "Result Copy"
    ]


@pytest.mark.parametrize("source_name", ["results", "metadata_v2"])
def test_top_level_source_symlink_outside_root_is_rejected(tmp_path, source_name):
    outside_root = tmp_path.parent / f"{tmp_path.name}-outside-{source_name}"
    if source_name == "results":
        install_legacy_month(
            outside_root,
            "ms",
            "2020-01",
            [{"doi": "10.1/outside", "title": "Outside Source"}],
        )
    else:
        install_metadata_month(
            outside_root,
            "ms",
            "2020-01",
            [{"doi": "10.1/outside", "title": "Outside Source"}],
        )
    (tmp_path / source_name).symlink_to(
        outside_root / source_name,
        target_is_directory=True,
    )

    repo = CatalogRepository(tmp_path)

    assert repo.catalog()["journals"] == []
    assert repo.month_records("ms", 2020, 1) == []


def test_journal_directory_symlink_outside_source_root_is_rejected(tmp_path):
    outside_root = tmp_path.parent / f"{tmp_path.name}-outside-journal"
    external_journal = install_legacy_month(
        outside_root,
        "ms",
        "2020-01",
        [{"doi": "10.1/outside", "title": "Outside Journal"}],
    ).parent
    source_root = tmp_path / "results"
    source_root.mkdir()
    (source_root / "ms").symlink_to(external_journal, target_is_directory=True)

    assert CatalogRepository(tmp_path).catalog()["journals"] == []


def test_month_file_symlink_outside_journal_directory_is_rejected(tmp_path):
    outside_root = tmp_path.parent / f"{tmp_path.name}-outside-file"
    external_file = install_legacy_month(
        outside_root,
        "ms",
        "2020-01",
        [{"doi": "10.1/outside", "title": "Outside File"}],
    )
    journal_directory = tmp_path / "results" / "ms"
    journal_directory.mkdir(parents=True)
    (journal_directory / "2020-01.json").symlink_to(external_file)

    assert CatalogRepository(tmp_path).catalog()["journals"] == []


def test_corrupt_results_month_falls_back_to_valid_metadata(tmp_path):
    primary = install_legacy_month(
        tmp_path,
        "ms",
        "2022-07",
        [{"doi": "10.1/primary", "title": "Primary"}],
    )
    primary.write_text("{not-json", encoding="utf-8")
    install_metadata_month(
        tmp_path,
        "ms",
        "2022-07",
        [{"doi": "10.1/fallback", "title": "Metadata Fallback"}],
        journal_name="Management Science",
    )

    repo = CatalogRepository(tmp_path)
    payload = repo.catalog()

    assert [row["title"] for row in repo.month_records("ms", 2022, 7)] == [
        "Metadata Fallback"
    ]
    assert payload["journals"][0]["name"] == "Management Science"
    assert any(
        "results/ms/2022-07.json" in warning
        for warning in payload["data_warnings"]
    )


def test_corrupt_month_warns_without_hiding_readable_months(tmp_path):
    install_legacy_month(
        tmp_path,
        "isr",
        "2021-01",
        [{"doi": "10.1/good", "title": "Readable"}],
    )
    corrupt = tmp_path / "results" / "isr" / "2021-02.json"
    corrupt.write_text("{not-json", encoding="utf-8")

    payload = CatalogRepository(tmp_path).catalog()

    assert [item["key"] for item in payload["journals"]] == ["isr"]
    assert payload["journals"][0]["years"][0]["months"] == [
        {"month": 1, "period": "2021-01", "canonical_papers": 1}
    ]
    assert any("results/isr/2021-02.json" in warning for warning in payload["data_warnings"])


def test_repeated_doi_empty_titles_have_stable_distinct_opaque_ids(tmp_path):
    records = [
        {"doi": None, "title": "A Paper Without a DOI"},
        {"doi": "", "title": "  A   Paper Without a DOI  "},
    ]
    install_metadata_month(tmp_path, "msom", "2024-11", records)

    first = CatalogRepository(tmp_path).month_records("msom", 2024, 11)
    second = CatalogRepository(tmp_path).month_records("msom", 2024, 11)

    assert [row["record_id"] for row in first] == [
        row["record_id"] for row in second
    ]
    assert len({row["record_id"] for row in first}) == 2
    assert all(len(row["record_id"]) == 32 for row in first)
    assert first[0]["record_id"] == make_record_id(
        "msom", 2024, 11, "", "A Paper Without a DOI", 0
    )
    assert first[1]["record_id"] == make_record_id(
        "msom", 2024, 11, "", "A Paper Without a DOI", 1
    )


def test_invalid_month_arguments_do_not_alias_real_periods(tmp_path):
    install_legacy_month(
        tmp_path,
        "ms",
        "2015-01",
        [{"doi": "10.1/a", "title": "A"}],
    )
    repo = CatalogRepository(tmp_path)

    with pytest.raises(ValueError):
        repo.month_records("ms", 2015, 13)
    with pytest.raises(ValueError):
        repo.month_records("../ms", 2015, 1)


@pytest.mark.parametrize(
    ("value", "expected"),
    (
        (None, None),
        ("  ", None),
        ("  First   sentence.  Second sentence. ", "First sentence."),
        ("中文第一句。中文第二句。", "中文第一句。"),
        ("No terminal punctuation", "No terminal punctuation"),
    ),
)
def test_reason_summary_uses_first_nonempty_normalized_sentence(value, expected):
    assert summarize_reason(value) == expected


def test_reason_summary_caps_at_word_boundary_without_mutating_full_reason():
    full = "alpha " * 40
    summary = summarize_reason(full)

    assert summary is not None
    assert len(summary) <= 181
    assert summary.endswith("…")
    assert full == "alpha " * 40


def test_current_v2_is_authoritative_and_compact(tmp_path):
    install_legacy_month(
        tmp_path,
        "ms",
        "2015-01",
        [
            {
                "doi": "10.1/a",
                "title": "A",
                "label": "stylized",
                "reason": "old legacy reason",
            },
            {
                "doi": "10.1/b",
                "title": "B",
                "label": "not_stylized",
                "reason": "stale negative",
            },
        ],
    )
    install_v2_month(tmp_path, "ms", "2015-01", [v2_record("10.1/A")])
    install_v2_month(
        tmp_path,
        "ms",
        "2015-01",
        [v2_record("10.1/b", title="B", label="stylized_core")],
        namespace="classifier-v9",
        classifier_version="classifier-v9",
    )

    payload = CatalogRepository(tmp_path).paper_rows("ms", 2015, 1)

    row = payload["rows"][0]
    assert set(row) == {
        "record_id",
        "title",
        "classification",
        "download",
        "reason_summary",
    }
    assert row["classification"] == {
        "state": "classified",
        "label": "hybrid",
        "display_label": "hybrid",
    }
    assert row["reason_summary"] == "Final v2 reason"
    assert "doi" not in row
    assert "final_reason" not in row
    assert "reason" not in row["classification"]
    assert "source" not in row["classification"]
    assert "rule" not in row["classification"]
    assert "confidence" not in row["classification"]
    assert payload["rows"][1]["classification"] == {
        "state": "pending",
        "label": None,
        "display_label": "待识别",
    }
    assert payload["rows"][1]["reason_summary"] is None

    detail = CatalogRepository(tmp_path).paper_detail(
        "ms", 2015, 1, row["record_id"]
    )
    assert detail["doi"] == "10.1/a"
    assert detail["final_reason"] == "Final v2 reason"
    assert detail["classification"]["source"] == CLASSIFIER_VERSION

    serialized = json.dumps(payload, ensure_ascii=False)
    assert "old legacy reason" not in serialized
    assert "stale negative" not in serialized
    assert "page_text" not in serialized
    assert "model_text" not in serialized
    assert "conclusion_text" not in serialized
    assert any("classifier-v9" in warning for warning in payload["data_warnings"])


def test_legacy_only_journal_preserves_legacy_semantics(tmp_path):
    install_legacy_month(
        tmp_path,
        "poms",
        "2015-01",
        [
            {
                "doi": "10.1/p",
                "title": "P",
                "label": "stylized",
                "reason": "game model",
                "rule": "S3_llm",
                "confidence": "high",
            }
        ],
    )

    repo = CatalogRepository(tmp_path)
    row = repo.paper_rows("poms", 2015, 1)["rows"][0]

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
    assert row["reason_summary"] == "game model"
    assert "doi" not in row
    assert "final_reason" not in row
    assert "reason" not in row["classification"]
    assert "source" not in row["classification"]
    assert "rule" not in row["classification"]
    assert "confidence" not in row["classification"]

    detail = repo.paper_detail("poms", 2015, 1, row["record_id"])
    assert detail["doi"] == "10.1/p"
    assert detail["final_reason"] == "game model"
    assert detail["classification"]["source"] == "legacy"
    assert detail["classification"]["rule"] == "S3_llm"
    assert detail["classification"]["confidence"] == "high"


def test_compatible_v2_elsewhere_makes_missing_month_rows_pending(tmp_path):
    install_legacy_month(
        tmp_path,
        "ms",
        "2015-01",
        [
            {
                "doi": "10.1/a",
                "title": "A",
                "label": "stylized",
                "reason": "must not fall back",
            }
        ],
    )
    install_legacy_month(
        tmp_path,
        "ms",
        "2015-02",
        [{"doi": "10.1/b", "title": "B"}],
    )
    install_v2_month(tmp_path, "ms", "2015-02", [v2_record("10.1/b", title="B")])

    payload = CatalogRepository(tmp_path).paper_rows("ms", 2015, 1)

    assert payload["rows"][0]["classification"]["state"] == "pending"
    assert "must not fall back" not in json.dumps(payload, ensure_ascii=False)


def test_incompatible_or_alternate_v2_does_not_enable_journal(tmp_path):
    install_legacy_month(
        tmp_path,
        "poms",
        "2015-01",
        [
            {
                "doi": "10.1/p",
                "title": "P",
                "label": "not_stylized",
                "reason": "legacy remains authoritative",
                "rule": "R3",
                "confidence": "medium",
            }
        ],
    )
    install_v2_month(
        tmp_path,
        "poms",
        "2015-01",
        [v2_record("10.1/p", title="P", label="stylized_core")],
        schema_version="99.0",
    )
    install_v2_month(
        tmp_path,
        "poms",
        "2015-01",
        [v2_record("10.1/p", title="P", label="stylized_core")],
        namespace="classifier-shadow",
    )

    repo = CatalogRepository(tmp_path)
    payload = repo.paper_rows("poms", 2015, 1)
    row = payload["rows"][0]

    assert row["classification"]["label"] == "not_stylized"
    detail = repo.paper_detail("poms", 2015, 1, row["record_id"])
    assert detail["classification"]["source"] == "legacy"
    assert len(payload["data_warnings"]) >= 2
    assert any("99.0" in warning for warning in payload["data_warnings"])
    assert any("classifier-shadow" in warning for warning in payload["data_warnings"])


def test_doi_empty_v2_detail_projects_only_approved_fields(tmp_path):
    install_metadata_month(
        tmp_path,
        "msom",
        "2024-11",
        [{"doi": "", "title": "Paper Without DOI"}],
    )
    install_v2_month(
        tmp_path,
        "msom",
        "2024-11",
        [v2_record("", title="Paper Without DOI", label="stylized_core")],
    )
    repo = CatalogRepository(tmp_path)
    row = repo.paper_rows("msom", 2024, 11)["rows"][0]

    detail = repo.paper_detail("msom", 2024, 11, row["record_id"])

    assert detail is not None
    assert set(detail) == {
        "record_id",
        "title",
        "doi",
        "classification",
        "final_reason",
        "judge_a",
        "judge_b",
        "adjudication",
        "evidence_valid",
        "abstained",
        "attempt_errors",
    }
    assert detail["record_id"] == row["record_id"]
    assert detail["doi"] == ""
    assert detail["classification"]["label"] == "stylized_core"
    assert detail["judge_a"] == {
        "label": "stylized_core",
        "rationale": "Judge rationale",
        "primary_contribution": "Analytical model with empirical validation",
        "actors": ["firm", "consumer"],
        "decisions": ["price"],
        "analytical_tools": ["Nash equilibrium"],
        "empirical_role": "validation",
        "missing_evidence": ["payoff table"],
        "supporting_evidence": [
            {
                "kind": "model",
                "page": 7,
                "text": "The firm chooses price before demand realizes.",
                "heading": "3. Model",
            }
        ],
        "opposing_evidence": [
            {
                "kind": "empirical",
                "page": 15,
                "text": "We estimate the demand parameters.",
                "heading": "5. Estimation",
            }
        ],
    }
    assert detail["judge_b"]["rationale"] == "Second judge rationale"
    assert detail["adjudication"] is None
    assert detail["attempt_errors"] == {
        "judge_a": "one recoverable warning"
    }
    serialized = json.dumps(detail, ensure_ascii=False)
    assert "page_text" not in serialized
    assert "model_text" not in serialized
    assert "conclusion_text" not in serialized
    assert "quote_id" not in serialized
    assert "technical_method_is_contribution" not in serialized
    assert repo.paper_detail("msom", 2024, 11, "0" * 32) is None


def test_doi_empty_v2_overlay_uses_research_filtered_same_title_ordinal(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "stylized_papers.monitoring.catalog.is_research_record",
        lambda record: record.get("record_kind") != "front_matter",
    )
    install_metadata_month(
        tmp_path,
        "ms",
        "2025-03",
        [
            {
                "doi": "",
                "title": "Repeated title",
                "record_kind": "front_matter",
            },
            {
                "doi": "",
                "title": "Repeated title",
                "record_kind": "research",
            },
        ],
    )
    front_matter = v2_record(
        "",
        title="Repeated title",
        label="not_stylized",
        reason="front matter decision must be ignored",
    )
    front_matter["record_kind"] = "front_matter"
    research = v2_record(
        "",
        title="Repeated title",
        label="hybrid",
        reason="research decision",
    )
    research["record_kind"] = "research"
    install_v2_month(tmp_path, "ms", "2025-03", [front_matter, research])

    rows = CatalogRepository(tmp_path).paper_rows("ms", 2025, 3)["rows"]

    assert len(rows) == 1
    assert rows[0]["classification"]["label"] == "hybrid"
    assert rows[0]["reason_summary"] == "research decision"


def test_partial_duplicate_doi_empty_v2_group_remains_ambiguous(tmp_path):
    install_metadata_month(
        tmp_path,
        "msom",
        "2025-04",
        [
            {"doi": "", "title": "Repeated title"},
            {"doi": "", "title": "  Repeated   Title  "},
        ],
    )
    install_v2_month(
        tmp_path,
        "msom",
        "2025-04",
        [
            v2_record(
                "",
                title="Repeated title",
                label="stylized_core",
                reason="Cannot know which duplicate this belongs to",
            )
        ],
    )

    rows = CatalogRepository(tmp_path).paper_rows("msom", 2025, 4)["rows"]

    assert len(rows) == 2
    assert [row["classification"]["state"] for row in rows] == [
        "pending",
        "pending",
    ]
    assert all(row["reason_summary"] is None for row in rows)


def test_selected_v2_month_does_not_load_or_retain_all_months(
    tmp_path,
    monkeypatch,
):
    for month in (1, 2, 3):
        period = f"2025-{month:02d}"
        doi = f"10.1/{month}"
        title = f"Paper {month}"
        install_metadata_month(
            tmp_path,
            "ms",
            period,
            [{"doi": doi, "title": title}],
        )
        install_v2_month(
            tmp_path,
            "ms",
            period,
            [v2_record(doi, title=title)],
        )

    loaded_v2_paths = []
    original_loader = CatalogRepository._load_json_object

    def counting_loader(path):
        if "results_v2" in path.parts:
            loaded_v2_paths.append(path)
        return original_loader(path)

    monkeypatch.setattr(
        CatalogRepository,
        "_load_json_object",
        staticmethod(counting_loader),
    )
    repo = CatalogRepository(tmp_path)

    first = repo.paper_rows("ms", 2025, 2)
    second = repo.paper_rows("ms", 2025, 2)
    detail = repo.paper_detail(
        "ms",
        2025,
        2,
        first["rows"][0]["record_id"],
    )

    assert second == first
    assert detail is not None
    assert [path.name for path in loaded_v2_paths] == ["2025-02.json"]
    assert "page_text" not in repr(repo._v2_month_cache)
    assert "model_text" not in repr(repo._v2_month_cache)
    assert "conclusion_text" not in repr(repo._v2_month_cache)


def test_partial_duplicate_doi_empty_v2_can_use_explicit_record_id(tmp_path):
    install_metadata_month(
        tmp_path,
        "msom",
        "2025-05",
        [
            {"doi": "", "title": "Repeated title"},
            {"doi": "", "title": "Repeated title"},
        ],
    )
    repo = CatalogRepository(tmp_path)
    canonical = repo.month_records("msom", 2025, 5)
    classified = v2_record(
        "",
        title="Repeated title",
        label="hybrid",
        reason="Explicitly identifies the second duplicate",
    )
    classified["record_id"] = canonical[1]["record_id"]
    install_v2_month(tmp_path, "msom", "2025-05", [classified])

    rows = repo.paper_rows("msom", 2025, 5)["rows"]

    assert rows[0]["classification"]["state"] == "pending"
    assert rows[1]["classification"]["label"] == "hybrid"
    assert rows[1]["reason_summary"] == "Explicitly identifies the second duplicate"


def test_missing_selected_month_reuses_minimal_compatibility_sentinel(
    tmp_path,
    monkeypatch,
):
    install_metadata_month(
        tmp_path,
        "ms",
        "2025-01",
        [{"doi": "10.1/a", "title": "A"}],
    )
    install_metadata_month(
        tmp_path,
        "ms",
        "2025-02",
        [{"doi": "10.1/b", "title": "B"}],
    )
    install_v2_month(
        tmp_path,
        "ms",
        "2025-02",
        [v2_record("10.1/b", title="B")],
    )
    loaded_v2_paths = []
    original_loader = CatalogRepository._load_json_object

    def counting_loader(path):
        if "results_v2" in path.parts:
            loaded_v2_paths.append(path)
        return original_loader(path)

    monkeypatch.setattr(
        CatalogRepository,
        "_load_json_object",
        staticmethod(counting_loader),
    )
    repo = CatalogRepository(tmp_path)

    first = repo.paper_rows("ms", 2025, 1)
    second = repo.paper_rows("ms", 2025, 1)
    detail = repo.paper_detail(
        "ms",
        2025,
        1,
        first["rows"][0]["record_id"],
    )

    assert first["rows"][0]["classification"]["state"] == "pending"
    assert second == first
    assert detail is not None
    assert [path.name for path in loaded_v2_paths] == ["2025-02.json"]


def test_compact_v2_month_cache_is_bounded(tmp_path):
    repo = CatalogRepository(tmp_path)
    for offset in range(V2_MONTH_CACHE_LIMIT + 2):
        year = 2020 + offset // 12
        month = offset % 12 + 1
        period = f"{year:04d}-{month:02d}"
        doi = f"10.1/{offset}"
        title = f"Paper {offset}"
        install_metadata_month(
            tmp_path,
            "ms",
            period,
            [{"doi": doi, "title": title}],
        )
        install_v2_month(
            tmp_path,
            "ms",
            period,
            [v2_record(doi, title=title)],
        )
        repo.paper_rows("ms", year, month)

    assert len(repo._v2_month_cache) == V2_MONTH_CACHE_LIMIT


def test_metadata_only_record_finds_title_derived_pdf(tmp_path):
    entry = {"doi": "10.1/a", "title": "A New Paper"}
    install_metadata_month(tmp_path, "ms", "2026-01", [entry])
    expected = candidate_pdf_paths(entry, "ms", 2026, 1, root=tmp_path)[1]
    write_valid_pdf(expected)

    repo = CatalogRepository(tmp_path)
    row = repo.paper_rows("ms", 2026, 1)["rows"][0]

    assert row["download"] == {
        "state": "downloaded",
        "reason_code": None,
        "attempts": 0,
        "transient": False,
        "pdf_url": (
            f"/pdf?journal=ms&year=2026&month=1&id={row['record_id']}"
        ),
    }
    assert repo.resolve_pdf("ms", 2026, 1, row["record_id"]) == expected.resolve()


def test_header_only_corrupt_pdf_is_not_downloaded(tmp_path):
    entry = {"doi": "10.1/corrupt", "title": "Corrupt Paper"}
    install_metadata_month(tmp_path, "ms", "2026-02", [entry])
    candidate = candidate_pdf_paths(entry, "ms", 2026, 2, root=tmp_path)[0]
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"%PDF-1.7\ntruncated")
    repo = CatalogRepository(tmp_path)

    row = repo.paper_rows("ms", 2026, 2)["rows"][0]

    assert row["download"]["state"] == "pending"
    assert repo.resolve_pdf("ms", 2026, 2, row["record_id"]) is None


def test_external_recorded_pdf_path_is_rejected(tmp_path):
    external = write_valid_pdf(tmp_path.parent / f"{tmp_path.name}-external.pdf")
    entry = {
        "doi": "10.1/external",
        "title": "External Paper",
        "pdf_path": str(external),
    }
    install_legacy_month(tmp_path, "ms", "2026-03", [entry])
    repo = CatalogRepository(tmp_path)
    row = repo.paper_rows("ms", 2026, 3)["rows"][0]

    assert row["download"]["state"] == "pending"
    assert repo.resolve_pdf("ms", 2026, 3, row["record_id"]) is None


def test_external_recorded_path_falls_back_to_valid_derived_candidate(tmp_path):
    entry = {
        "doi": "10.1/fallback",
        "title": "Derived Fallback Paper",
        "pdf_path": "test/removed/old-copy.pdf",
    }
    install_legacy_month(tmp_path, "ms", "2026-03", [entry])
    derived = candidate_pdf_paths(entry, "ms", 2026, 3, root=tmp_path)[2]
    write_valid_pdf(derived)
    repo = CatalogRepository(tmp_path)

    row = repo.paper_rows("ms", 2026, 3)["rows"][0]

    assert row["download"]["state"] == "downloaded"
    assert repo.resolve_pdf("ms", 2026, 3, row["record_id"]) == derived.resolve()


def test_colliding_candidate_path_is_not_shared_by_distinct_records(tmp_path):
    common_prefix = "A" * 60
    entries = [
        {"doi": "10.1/first", "title": f"{common_prefix} first"},
        {"doi": "10.1/second", "title": f"{common_prefix} second"},
    ]
    install_metadata_month(tmp_path, "ms", "2026-03", entries)
    first_candidate = candidate_pdf_paths(
        entries[0], "ms", 2026, 3, root=tmp_path
    )[1]
    second_candidate = candidate_pdf_paths(
        entries[1], "ms", 2026, 3, root=tmp_path
    )[1]
    assert first_candidate == second_candidate
    write_valid_pdf(first_candidate)
    repo = CatalogRepository(tmp_path)

    rows = repo.paper_rows("ms", 2026, 3)["rows"]

    assert [row["download"]["state"] for row in rows] == ["pending", "pending"]
    assert all(
        repo.resolve_pdf("ms", 2026, 3, row["record_id"]) is None
        for row in rows
    )


def test_colliding_orphan_ledger_candidates_are_not_both_recovered(tmp_path):
    common_prefix = "O" * 60
    failures = [
        {
            "doi": "10.1/orphan-first",
            "title": f"{common_prefix} first",
            "year": 2026,
            "month": 3,
            "reason": "ebsco_exact_not_found",
            "transient": False,
            "attempts": 1,
        },
        {
            "doi": "10.1/orphan-second",
            "title": f"{common_prefix} second",
            "year": 2026,
            "month": 3,
            "reason": "ebsco_exact_not_found",
            "transient": False,
            "attempts": 1,
        },
    ]
    install_failure_ledger(tmp_path, "ms", failures)
    first_candidate = candidate_pdf_paths(
        failures[0], "ms", 2026, 3, root=tmp_path
    )[1]
    second_candidate = candidate_pdf_paths(
        failures[1], "ms", 2026, 3, root=tmp_path
    )[1]
    assert first_candidate == second_candidate
    write_valid_pdf(first_candidate)
    repo = CatalogRepository(tmp_path)

    payloads = [
        repo.download_rows("ms"),
        repo.download_rows("ms", year=2026, month=3),
    ]

    for payload in payloads:
        assert payload["counts"]["recovered"] == 0
        assert payload["counts"]["terminal_failure"] == 2
        assert [row["state"] for row in payload["rows"]] == [
            "terminal_failure",
            "terminal_failure",
        ]


@pytest.mark.parametrize(
    ("storage", "candidate_index"),
    [("work", 0), ("papers", 2)],
)
def test_top_level_pdf_allowlist_symlink_escape_is_rejected(
    tmp_path,
    storage,
    candidate_index,
):
    entry = {"doi": f"10.1/{storage}", "title": f"{storage} Paper"}
    install_metadata_month(tmp_path, "ms", "2026-04", [entry])
    candidate = candidate_pdf_paths(entry, "ms", 2026, 4, root=tmp_path)[
        candidate_index
    ]
    top_level = tmp_path / storage
    outside = tmp_path.parent / f"{tmp_path.name}-outside-{storage}"
    external_candidate = outside / candidate.relative_to(top_level)
    write_valid_pdf(external_candidate)
    top_level.symlink_to(outside, target_is_directory=True)

    repo = CatalogRepository(tmp_path)
    row = repo.paper_rows("ms", 2026, 4)["rows"][0]

    assert row["download"]["state"] == "pending"
    assert repo.resolve_pdf("ms", 2026, 4, row["record_id"]) is None


def test_journal_pdf_directory_symlink_escape_is_rejected(tmp_path):
    entry = {"doi": "10.1/journal-link", "title": "Journal Link Paper"}
    install_metadata_month(tmp_path, "ms", "2026-05", [entry])
    candidate = candidate_pdf_paths(entry, "ms", 2026, 5, root=tmp_path)[0]
    journal_root = tmp_path / "work" / "ms"
    outside = tmp_path.parent / f"{tmp_path.name}-outside-journal"
    write_valid_pdf(outside / candidate.relative_to(journal_root))
    journal_root.parent.mkdir(parents=True)
    journal_root.symlink_to(outside, target_is_directory=True)

    repo = CatalogRepository(tmp_path)
    row = repo.paper_rows("ms", 2026, 5)["rows"][0]

    assert row["download"]["state"] == "pending"
    assert repo.resolve_pdf("ms", 2026, 5, row["record_id"]) is None


def test_journal_pdf_directory_cross_journal_symlink_is_rejected(tmp_path):
    entry = {"doi": "10.1/cross-journal", "title": "Cross Journal Paper"}
    install_metadata_month(tmp_path, "ms", "2026-05", [entry])
    candidate = candidate_pdf_paths(entry, "ms", 2026, 5, root=tmp_path)[0]
    ms_root = tmp_path / "work" / "ms"
    poms_root = tmp_path / "work" / "poms"
    write_valid_pdf(poms_root / candidate.relative_to(ms_root))
    ms_root.symlink_to(poms_root, target_is_directory=True)

    repo = CatalogRepository(tmp_path)
    row = repo.paper_rows("ms", 2026, 5)["rows"][0]

    assert row["download"]["state"] == "pending"
    assert repo.resolve_pdf("ms", 2026, 5, row["record_id"]) is None


def test_pdf_candidate_symlink_escape_is_rejected(tmp_path):
    entry = {"doi": "10.1/file-link", "title": "File Link Paper"}
    install_metadata_month(tmp_path, "ms", "2026-06", [entry])
    candidate = candidate_pdf_paths(entry, "ms", 2026, 6, root=tmp_path)[0]
    external = write_valid_pdf(
        tmp_path.parent / f"{tmp_path.name}-outside-candidate.pdf"
    )
    candidate.parent.mkdir(parents=True)
    candidate.symlink_to(external)

    repo = CatalogRepository(tmp_path)
    row = repo.paper_rows("ms", 2026, 6)["rows"][0]

    assert row["download"]["state"] == "pending"
    assert repo.resolve_pdf("ms", 2026, 6, row["record_id"]) is None


def test_historical_failure_with_valid_pdf_is_recovered(tmp_path):
    entry = {"doi": "10.1/recovered", "title": "Recovered Paper"}
    install_metadata_month(tmp_path, "ms", "2026-07", [entry])
    install_failure_ledger(
        tmp_path,
        "ms",
        [
            {
                **entry,
                "year": 2026,
                "month": 7,
                "reason": "ebsco_exact_not_found",
                "transient": False,
                "attempts": 1,
            }
        ],
    )
    write_valid_pdf(candidate_pdf_paths(entry, "ms", 2026, 7, root=tmp_path)[0])
    repo = CatalogRepository(tmp_path)

    paper = repo.paper_rows("ms", 2026, 7)["rows"][0]
    payload = repo.download_rows("ms")

    assert paper["download"]["state"] == "downloaded"
    assert payload["counts"]["recovered"] == 1
    assert payload["counts"]["terminal_failure"] == 0
    assert payload["rows"][0]["state"] == "recovered"
    assert payload["rows"][0]["reason_code"] == "ebsco_exact_not_found"
    assert payload["rows"][0]["pdf_url"] == paper["download"]["pdf_url"]


def test_transient_failure_is_distinct_from_terminal_failure(tmp_path):
    entry = {"doi": "10.1/transient", "title": "Transient Paper"}
    install_metadata_month(tmp_path, "ms", "2026-08", [entry])
    install_failure_ledger(
        tmp_path,
        "ms",
        [
            {
                **entry,
                "year": 2026,
                "month": 8,
                "reason": "session_expired",
                "transient": True,
                "attempts": 3,
            }
        ],
    )
    repo = CatalogRepository(tmp_path)

    paper = repo.paper_rows("ms", 2026, 8)["rows"][0]
    payload = repo.download_rows("ms")

    assert paper["download"] == {
        "state": "transient_failure",
        "reason_code": "session_expired",
        "attempts": 3,
        "transient": True,
        "pdf_url": None,
    }
    assert payload["counts"]["transient_failure"] == 1
    assert payload["counts"]["terminal_failure"] == 0


def test_legacy_ebsco_failed_is_a_terminal_failure(tmp_path):
    entry = {
        "doi": "10.1/legacy",
        "title": "Legacy Failure",
        "reason": "classification rationale must not become a download code",
    }
    path = install_legacy_month(tmp_path, "poms", "2021-09", [entry])
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["ebsco_failed"] = [entry["doi"]]
    path.write_text(json.dumps(payload), encoding="utf-8")

    result = CatalogRepository(tmp_path).download_rows("poms")

    assert result["ledger_available"] is True
    assert result["counts"]["terminal_failure"] == 1
    assert result["rows"][0]["state"] == "terminal_failure"
    assert result["rows"][0]["reason_code"] == "legacy_ebsco_failed"
    assert result["rows"][0]["route"] == "ebsco"
    assert result["rows"][0]["telemetry_available"] is False


def test_v2_ledger_overrides_and_deduplicates_legacy_failure(tmp_path):
    entry = {"doi": "10.1/same-failure", "title": "Same Failure"}
    path = install_legacy_month(tmp_path, "ms", "2022-10", [entry])
    legacy = json.loads(path.read_text(encoding="utf-8"))
    legacy["ebsco_failed"] = [entry["doi"]]
    path.write_text(json.dumps(legacy), encoding="utf-8")
    install_failure_ledger(
        tmp_path,
        "ms",
        [
            {
                **entry,
                "year": 2022,
                "month": 10,
                "reason": "download_timeout",
                "transient": True,
                "attempts": 4,
                "route": "ebsco_sso",
            }
        ],
    )

    result = CatalogRepository(tmp_path).download_rows("ms")

    assert len(result["rows"]) == 1
    assert result["rows"][0]["state"] == "transient_failure"
    assert result["rows"][0]["reason_code"] == "download_timeout"
    assert result["rows"][0]["attempts"] == 4
    assert result["rows"][0]["route"] == "ebsco_sso"
    assert result["rows"][0]["telemetry_available"] is True


def test_global_download_scope_does_not_enumerate_corpus_pending(tmp_path):
    failed = {"doi": "10.1/failed", "title": "Failed"}
    pending = {"doi": "10.1/pending", "title": "Pending"}
    install_metadata_month(tmp_path, "ms", "2026-09", [failed, pending])
    install_failure_ledger(
        tmp_path,
        "ms",
        [
            {
                **failed,
                "year": 2026,
                "month": 9,
                "reason": "ebsco_exact_not_found",
                "transient": False,
                "attempts": 1,
            }
        ],
    )
    repo = CatalogRepository(tmp_path)

    global_payload = repo.download_rows("ms")
    pending_without_period = repo.download_rows("ms", state="pending")
    selected_pending = repo.download_rows(
        "ms", year=2026, month=9, state="pending"
    )

    assert [row["doi"] for row in global_payload["rows"]] == ["10.1/failed"]
    assert pending_without_period["rows"] == []
    assert pending_without_period["pending_requires_period"] is True
    assert [row["doi"] for row in selected_pending["rows"]] == [
        "10.1/pending"
    ]


def test_missing_failure_ledger_is_not_reported_as_zero_detailed_failures(tmp_path):
    install_metadata_month(
        tmp_path,
        "isr",
        "2025-01",
        [{"doi": "10.1/no-ledger", "title": "No Ledger"}],
    )
    repo = CatalogRepository(tmp_path)

    global_payload = repo.download_rows("isr")
    selected_payload = repo.download_rows("isr", year=2025, month=1)

    assert global_payload["ledger_available"] is False
    assert global_payload["rows"] == []
    assert global_payload["counts"] == {
        "downloaded": 0,
        "terminal_failure": 0,
        "transient_failure": 0,
        "pending": 0,
        "recovered": 0,
    }
    assert selected_payload["ledger_available"] is False
    assert selected_payload["counts"]["pending"] == 1


def test_public_warning_redacts_absolute_path_from_oserror(
    tmp_path,
    monkeypatch,
):
    ledger = install_failure_ledger(tmp_path, "ms", [])
    original_read_text = Path.read_text

    def deny_ledger(path, *args, **kwargs):
        if path.resolve() == ledger.resolve():
            raise PermissionError(13, "Permission denied", str(ledger.resolve()))
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny_ledger)

    payload = CatalogRepository(tmp_path).download_rows("ms")
    serialized = json.dumps(payload, ensure_ascii=False)

    assert str(tmp_path.resolve()) not in serialized
    assert "status/ms_full_v2_download_failures.json" in serialized
    assert "Permission denied" in serialized


def test_pdf_validation_cache_invalidates_on_size_or_mtime_change(
    tmp_path,
    monkeypatch,
):
    entry = {"doi": "10.1/cache", "title": "Cache Paper"}
    install_metadata_month(tmp_path, "ms", "2026-10", [entry])
    candidate = candidate_pdf_paths(entry, "ms", 2026, 10, root=tmp_path)[0]
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"valid-version-one")
    calls = []

    def fake_validate(path):
        calls.append(Path(path).read_bytes())
        valid = Path(path).read_bytes().startswith(b"valid")
        return PdfValidation(valid, 1 if valid else 0, "ok" if valid else "bad")

    monkeypatch.setattr(catalog_module, "validate_pdf", fake_validate, raising=False)
    repo = CatalogRepository(tmp_path)
    record_id = repo.month_records("ms", 2026, 10)[0]["record_id"]

    assert repo.resolve_pdf("ms", 2026, 10, record_id) == candidate.resolve()
    assert repo.resolve_pdf("ms", 2026, 10, record_id) == candidate.resolve()
    candidate.write_bytes(b"broken")
    os.utime(candidate, ns=(candidate.stat().st_atime_ns, time.time_ns()))

    assert repo.resolve_pdf("ms", 2026, 10, record_id) is None
    assert calls == [b"valid-version-one", b"broken"]


def test_pdf_validation_cache_invalidates_same_signature_atomic_replacement(
    tmp_path,
    monkeypatch,
):
    entry = {"doi": "10.1/inode-cache", "title": "Inode Cache Paper"}
    install_metadata_month(tmp_path, "ms", "2026-10", [entry])
    candidate = candidate_pdf_paths(entry, "ms", 2026, 10, root=tmp_path)[0]
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"valid-data")
    calls = []

    def fake_validate(path):
        content = Path(path).read_bytes()
        calls.append(content)
        valid = content.startswith(b"valid")
        return PdfValidation(valid, 1 if valid else 0, "ok" if valid else "bad")

    monkeypatch.setattr(catalog_module, "validate_pdf", fake_validate)
    repo = CatalogRepository(tmp_path)
    record_id = repo.month_records("ms", 2026, 10)[0]["record_id"]

    assert repo.resolve_pdf("ms", 2026, 10, record_id) == candidate.resolve()
    original = candidate.stat()
    replacement = candidate.with_suffix(".replacement")
    replacement.write_bytes(b"bad--data?")
    os.utime(
        replacement,
        ns=(original.st_atime_ns, original.st_mtime_ns),
    )
    replacement.replace(candidate)
    replaced = candidate.stat()
    assert (replaced.st_size, replaced.st_mtime_ns) == (
        original.st_size,
        original.st_mtime_ns,
    )
    assert (replaced.st_dev, replaced.st_ino) != (original.st_dev, original.st_ino)

    assert repo.resolve_pdf("ms", 2026, 10, record_id) is None
    assert calls == [b"valid-data", b"bad--data?"]


def test_pdf_replaced_during_validation_is_rejected_even_with_same_size_mtime(
    tmp_path,
    monkeypatch,
):
    entry = {"doi": "10.1/inflight-inode", "title": "Inflight Inode Paper"}
    install_metadata_month(tmp_path, "ms", "2026-10", [entry])
    candidate = candidate_pdf_paths(entry, "ms", 2026, 10, root=tmp_path)[0]
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"valid-data")
    calls = 0

    def replace_during_validation(path):
        nonlocal calls
        calls += 1
        current = Path(path)
        content = current.read_bytes()
        if calls == 1:
            original = current.stat()
            replacement = current.with_suffix(".replacement")
            replacement.write_bytes(b"bad--data?")
            os.utime(
                replacement,
                ns=(original.st_atime_ns, original.st_mtime_ns),
            )
            replacement.replace(current)
            return PdfValidation(True, 1, "ok")
        return PdfValidation(content.startswith(b"valid"), 0, "bad")

    monkeypatch.setattr(
        catalog_module,
        "validate_pdf",
        replace_during_validation,
    )
    repo = CatalogRepository(tmp_path)
    record_id = repo.month_records("ms", 2026, 10)[0]["record_id"]

    assert repo.resolve_pdf("ms", 2026, 10, record_id) is None
    assert calls == 1
    assert repo.resolve_pdf("ms", 2026, 10, record_id) is None
    assert calls == 2


def test_pdf_validation_cache_is_safe_under_concurrent_requests(
    tmp_path,
    monkeypatch,
):
    entry = {"doi": "10.1/concurrent", "title": "Concurrent Paper"}
    install_metadata_month(tmp_path, "ms", "2026-11", [entry])
    candidate = candidate_pdf_paths(entry, "ms", 2026, 11, root=tmp_path)[0]
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"concurrent-placeholder")
    counter_lock = threading.Lock()
    calls = 0

    def fake_validate(path):
        nonlocal calls
        with counter_lock:
            calls += 1
        time.sleep(0.01)
        return PdfValidation(True, 1, "ok")

    monkeypatch.setattr(catalog_module, "validate_pdf", fake_validate, raising=False)
    repo = CatalogRepository(tmp_path)
    record_id = repo.month_records("ms", 2026, 11)[0]["record_id"]

    with ThreadPoolExecutor(max_workers=12) as executor:
        resolved = list(
            executor.map(
                lambda _: repo.resolve_pdf("ms", 2026, 11, record_id),
                range(24),
            )
        )

    assert resolved == [candidate.resolve()] * 24
    calls_after_cold_race = calls
    assert 1 <= calls_after_cold_race <= 12
    assert repo.resolve_pdf("ms", 2026, 11, record_id) == candidate.resolve()
    assert calls == calls_after_cold_race


def test_pdf_disappearing_during_validation_is_not_cached_as_valid(
    tmp_path,
    monkeypatch,
):
    entry = {"doi": "10.1/race", "title": "Racing Paper"}
    install_metadata_month(tmp_path, "ms", "2026-12", [entry])
    candidate = candidate_pdf_paths(entry, "ms", 2026, 12, root=tmp_path)[0]
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"race-placeholder")

    def remove_during_validation(path):
        Path(path).unlink()
        return PdfValidation(True, 1, "ok")

    monkeypatch.setattr(
        catalog_module,
        "validate_pdf",
        remove_during_validation,
        raising=False,
    )
    repo = CatalogRepository(tmp_path)
    record_id = repo.month_records("ms", 2026, 12)[0]["record_id"]

    assert repo.resolve_pdf("ms", 2026, 12, record_id) is None


def test_open_validated_pdf_streams_the_same_validated_file_descriptor(tmp_path):
    entry = {"doi": "10.1/fd", "title": "FD Paper"}
    install_metadata_month(tmp_path, "ms", "2026-12", [entry])
    candidate = write_valid_pdf(
        candidate_pdf_paths(entry, "ms", 2026, 12, root=tmp_path)[0]
    )
    expected = candidate.read_bytes()
    repo = CatalogRepository(tmp_path)
    record_id = repo.month_records("ms", 2026, 12)[0]["record_id"]
    resolved = repo.resolve_pdf("ms", 2026, 12, record_id)

    handle = repo.open_validated_pdf("ms", resolved)
    try:
        assert handle is not None
        assert handle.read() == expected
    finally:
        if handle is not None:
            handle.close()


@pytest.mark.parametrize("mutation", ["symlink", "directory", "invalid_header"])
def test_open_validated_pdf_rejects_post_validation_races_and_nonregular_files(
    tmp_path,
    mutation,
):
    entry = {"doi": f"10.1/{mutation}", "title": f"Race {mutation}"}
    install_metadata_month(tmp_path, "ms", "2026-12", [entry])
    candidate = write_valid_pdf(
        candidate_pdf_paths(entry, "ms", 2026, 12, root=tmp_path)[0]
    )
    repo = CatalogRepository(tmp_path)
    record_id = repo.month_records("ms", 2026, 12)[0]["record_id"]
    resolved = repo.resolve_pdf("ms", 2026, 12, record_id)
    assert resolved == candidate.resolve()
    original = candidate.stat()

    if mutation == "symlink":
        external = write_valid_pdf(tmp_path / "private/external.pdf")
        candidate.unlink()
        candidate.symlink_to(external)
    elif mutation == "directory":
        candidate.unlink()
        candidate.mkdir()
    else:
        candidate.write_bytes(b"NOT-PDF" + b"x" * (original.st_size - 7))
        os.utime(candidate, ns=(original.st_atime_ns, original.st_mtime_ns))
        current = candidate.stat()
        assert (
            current.st_dev,
            current.st_ino,
            current.st_size,
            current.st_mtime_ns,
        ) == (
            original.st_dev,
            original.st_ino,
            original.st_size,
            original.st_mtime_ns,
        )

    assert repo.open_validated_pdf("ms", resolved) is None
