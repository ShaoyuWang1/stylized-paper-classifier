# Stylized Paper Downloader

Download, validate, classify, and inspect academic papers whose main contribution
is economic insight from an intentionally simplified analytical model.

The active Management Science workflow uses four labels:
`stylized_core`, `hybrid`, `not_stylized`, and `uncertain`.

## Pipeline

```text
CrossRef metadata
  -> journal-specific PDF download
  -> strict PDF validation
  -> page-aware evidence extraction
  -> two independent Claude judges
  -> disagreement adjudication
  -> versioned checkpoint
```

Important invariants:

- A valid full-text PDF is required before semantic judging.
- Missing PDFs and transport failures are missing evidence, never negative evidence.
- Positive v2 labels require page-grounded model evidence.
- v2 outputs never overwrite the legacy `results/` tree.

## Classification contract

A positive paper must contain a substantive analytical model with identifiable
actors, decisions, incentives, and derived managerial or economic implications.
The four v2 labels mean:

- `stylized_core`: the simplified analytical model is the paper's primary
  contribution.
- `hybrid`: a substantive analytical model appears alongside coequal or primary
  empirical, experimental, or structural-estimation work.
- `not_stylized`: the paper does not make a substantive stylized analytical-model
  contribution.
- `uncertain`: the available evidence is missing, contradictory, or insufficient.

For each valid PDF, the pipeline extracts page-numbered evidence, asks two Claude
judges independently under a typed JSON schema, validates every cited passage
against the source pages, and adjudicates disagreements. Monthly JSON checkpoints
make the process resumable without turning transport or quota failures into
negative labels.

## One CLI

```bash
python -m stylized_papers --help
python -m stylized_papers download --help
python -m stylized_papers classify --help
python -m stylized_papers monitor --help
```

The commands have deliberately separate meanings:

- `download`: validated corpus acquisition. MS uses the integrated v2 downloader;
  standalone MSOM/POMS downloads use their journal-specific routes.
- `classify`: active Management Science v2 full-corpus runner.
- `monitor`: read-only localhost dashboard.
- `legacy-classify`: explicitly isolated v1 classifier for MSOM, POMS,
  Marketing Science, or ISR.

Examples:

```bash
# Active MS classify-only resume
python -m stylized_papers classify \
  --start 2015-01-01 --end 2026-07-14 --root . \
  --classify-only --resume

# Future or explicitly reopened downloads
python -m stylized_papers download --journal ms \
  --start 2026-07-15 --end 2026-12-31 --root . --resume
python -m stylized_papers download --journal msom --phase primary \
  --start 2026-07-15 --end 2026-12-31 --root . --resume
python -m stylized_papers download --journal poms --phase primary \
  --start 2026-07-15 --end 2026-12-31 --root . --resume

# Isolated legacy classification
python -m stylized_papers legacy-classify --journal msom --year 2025 --month 3

# Dashboard
python -m stylized_papers monitor --root . --host 127.0.0.1 --port 8765
```

Do not restart the closed 2015-2026 download corpus merely to resume
classification. Confirm the classification lock is free before launching a worker.

## Repository map

```text
stylized_papers/
  cli.py, __main__.py        unified command surface
  classification/           active v2 evidence, judging, and orchestration
  download/                 sources, corpus inventory, validation, and locks
  monitoring/               read-only catalog and dashboard server
  legacy/                   isolated v1 multi-journal classifier
  tools/                    offline reference audit and evaluation helpers

tests/                       supported regression suite

work/                        validated source PDF corpus
papers/                      selected historical PDF collection
metadata_v2/                 normalized corpus metadata
results/                     legacy classification results
results_v2/                  versioned v2 results
status/, logs/               runtime checkpoints and diagnostics
audit/, archive/             local evaluation and recoverable history
```

The root intentionally contains no operational `run_*.py` scripts. Production
code is imported through the `stylized_papers` package; legacy code cannot be
selected accidentally through a journal-named wrapper.

`work/` is source data for v2, despite its name. It is not disposable scratch
space and must not be removed during repository cleanup.

## Download routing

- MS, MSOM, Marketing Science, ISR: EBSCO through CUHK Shenzhen SSO.
- POMS: SAGE CNPeReading first, then a separately requested EBSCO fallback phase.
- EBSCO accepts only exact normalized DOI/title candidates and validates journal
  identity before installing a PDF.
- Every installed file must pass PDF validation.

The closed 2015-2026 corpus must remain closed unless a recovery task explicitly
reopens it.

## Data and access boundary

The repository contains source code and tests only. It does **not** include paper
PDFs, normalized metadata, classification results, credentials, runtime state, or
institutional-access artifacts. This keeps licensed papers and local research data
out of Git history.

To run corpus acquisition, provide a sibling `paper-downloader/` checkout that
exports the `downloader` Python package and a Playwright environment:

```text
parent-directory/
  stylized-paper-classifier/
  paper-downloader/
```

The downloader integration is intentionally not vendored into this repository.
EBSCO access also requires valid institutional credentials supplied through the
sibling project's `.env` file.

## Runtime

Use Python 3.12 or later. The source imports `requests`, `python-dotenv`,
`pdfplumber`, and `pypdf`; corpus downloads additionally require Playwright and
the sibling `downloader` package.

```bash
python -m stylized_papers --help
```

The CLI discovers `../paper-downloader` automatically. Override the Python used
for integrated downloads when needed:

```bash
export STYLIZED_DOWNLOADER_PYTHON=/path/to/paper-downloader/venv/bin/python
python -m stylized_papers download --help
```

Classification uses an authenticated local Claude CLI session. If `claude` is not
on `PATH`, set `STYLIZED_CLAUDE_BIN`. The active full-corpus runner is explicitly
single-account; it does not perform account failover.

## Live state

For the current MS classify-only run, these are authoritative:

```text
status/ms_full_v2_classification.json
status/ms_full_v2_accounts.json
status/ms_full_v2_classification.lock
results_v2/classifier-v2.0.0/ms/YYYY-MM.json
logs/ms_full_v2.log
```

The orchestrator/download status files are historical artifacts from the closed
download stage.

## Verification

```bash
python -m pytest -q
```

Git tracks code, tests, and documentation only. PDF corpora, generated metadata,
results, runtime state, audits, and archives remain ignored local data and need a
separate backup policy.
