"""Dependency-light lookup for project PDF storage conventions."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from pathlib import Path

from downloader.models import PaperMeta
from downloader.namer import make_filename

from .pdf_validator import validate_pdf


_TITLE_MARKUP_RE = re.compile(r"</?[A-Za-z][^<>]*>")


def _normalize_doi(value: object) -> str:
    normalized = html.unescape(str(value or "")).strip().casefold()
    normalized = re.sub(
        r"^(?:doi\s*:\s*|https?://(?:dx\.)?doi\.org/)", "", normalized
    )
    return normalized.rstrip(".,;:)]}")


def _normalize_title(value: object) -> str:
    plain_text = _TITLE_MARKUP_RE.sub(
        "", html.unescape(str(value or ""))
    )
    normalized = unicodedata.normalize("NFKC", plain_text).casefold()
    pieces: list[str] = []
    for character in normalized:
        category = unicodedata.category(character)
        if category[0] in {"L", "N"}:
            pieces.append(character)
        elif character in {"'", "’", "`"}:
            continue
        else:
            pieces.append(" ")
    return " ".join("".join(pieces).split())


def stable_record_key(entry: dict, year: int, month: int) -> str:
    doi = _normalize_doi(entry.get("doi"))
    if doi:
        return f"doi:{doi}"
    title = _normalize_title(entry.get("title"))
    if not title:
        raise ValueError("record identity requires DOI or nonempty title")
    return f"title:{year:04d}-{month:02d}:{title}"


def canonical_pdf_path(
    entry: dict,
    journal: str,
    year: int,
    month: int,
    root: str | Path = ".",
    *,
    journal_name: str | None = None,
    journal_abbr: str | None = None,
) -> Path:
    journal_key = journal.lower()
    meta = PaperMeta(
        title=str(entry.get("title", "")),
        doi=entry.get("doi"),
        year=year,
        journal=journal_name or journal_key,
        journal_abbr=journal_abbr or journal.upper(),
        is_working_paper=False,
    )
    identity = stable_record_key(entry, year, month)
    suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return (
        Path(root)
        / "work"
        / journal_key
        / f"{year:04d}-{month:02d}"
        / f"{make_filename(meta)}--{suffix}.pdf"
    )


def candidate_pdf_paths(
    entry: dict,
    journal: str,
    year: int,
    month: int,
    root: str | Path = ".",
) -> list[Path]:
    project = Path(root)
    journal_key = journal.lower()
    journal_abbr = journal.upper()
    candidates: list[Path] = [
        canonical_pdf_path(entry, journal_key, year, month, project)
    ]
    recorded_raw = entry.get("pdf_path")
    if recorded_raw:
        recorded = Path(str(recorded_raw)).expanduser()
        if not recorded.is_absolute():
            recorded = project / recorded
        candidates.append(recorded)

    meta = PaperMeta(
        title=str(entry.get("title", "")),
        doi=entry.get("doi"),
        year=year,
        journal=journal_key,
        journal_abbr=journal_abbr,
        is_working_paper=False,
    )
    filename = make_filename(meta) + ".pdf"
    year_month = f"{year:04d}-{month:02d}"
    candidates.extend(
        [
            project / "work" / journal_key / year_month / filename,
            project / "papers" / journal_key / str(year) / year_month / filename,
            project / "papers" / journal_key / year_month / filename,
        ]
    )
    return list(dict.fromkeys(candidates))


def resolve_existing_pdf(
    entry: dict,
    journal: str,
    year: int,
    month: int,
    root: str | Path = ".",
) -> Path | None:
    return next(
        (
            candidate
            for candidate in candidate_pdf_paths(
                entry, journal, year, month, root=root
            )
            if candidate.is_file()
        ),
        None,
    )


def resolve_valid_pdf(
    entry: dict,
    journal: str,
    year: int,
    month: int,
    root: str | Path = ".",
) -> Path | None:
    return next(
        (
            candidate
            for candidate in candidate_pdf_paths(
                entry, journal, year, month, root=root
            )
            if validate_pdf(candidate).valid
        ),
        None,
    )
