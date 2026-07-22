"""Page-aware evidence extraction for stylized-paper classification."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pdfplumber

from .models import EvidencePacket, EvidenceSpan, PARSER_VERSION


NUMBERED = r"(?:\d+(?:\.\d+)*\.?\s+)?"
MODEL_TITLE = re.compile(
    rf"^{NUMBERED}(?:the\s+)?(?:model|model setup|model solution|analytical model|"
    rf"theoretical framework|conceptual\s*framework|hypothesis development|"
    rf"framework|problem formulation|setup)$",
    re.IGNORECASE,
)
COMPACT_MODEL_PREFIX = re.compile(
    rf"^(?P<heading>{NUMBERED}(?:conceptual\s*framework|"
    rf"hypothesis\s+development))\s*[.:]",
    re.IGNORECASE,
)
MODEL_SUBSECTION = re.compile(
    rf"^{NUMBERED}(?:the\s+)?(?:products?|consumers?|firms?|agents?|"
    rf"players?|platform|timing|sequence of events|benchmark model)$",
    re.IGNORECASE,
)
EMPIRICAL_TITLE = re.compile(
    rf"^{NUMBERED}(?:the\s+)?(?:data|empirical analysis|empirical strategy|"
    rf"field experiment|laboratory experiment|experiment|estimation|"
    rf"methodology|research design)$",
    re.IGNORECASE,
)
CONCLUSION_TITLE = re.compile(
    rf"^{NUMBERED}(?:conclusion|conclusions|concluding remarks|discussion|"
    rf"discussion and conclusion)$",
    re.IGNORECASE,
)
INTRODUCTION_TITLE = re.compile(
    rf"^{NUMBERED}(?:introduction|overview)$",
    re.IGNORECASE,
)


def detect_heading(line: str) -> tuple[str, str] | None:
    """Return a semantic heading type only for heading-shaped full lines."""
    clean = re.sub(r"\s+", " ", line).strip()
    if not clean or len(clean) > 90 or len(clean.split()) > 12:
        return None
    full_heading = clean[:-1].strip() if clean.endswith(".") else clean
    if MODEL_TITLE.fullmatch(full_heading) or MODEL_SUBSECTION.fullmatch(full_heading):
        return "model", full_heading
    compact_model = COMPACT_MODEL_PREFIX.match(clean)
    if compact_model:
        return "model", compact_model.group("heading").strip()
    if clean.endswith((".", ";", ":")):
        return None
    if EMPIRICAL_TITLE.fullmatch(clean):
        return "empirical", clean
    if INTRODUCTION_TITLE.fullmatch(clean):
        return "introduction", clean
    if CONCLUSION_TITLE.fullmatch(clean):
        return "conclusion", clean
    return None


def _heading_lines(page) -> list[str]:
    """Return full-page and column-isolated lines for heading detection."""
    sources = [page.extract_text(layout=True) or ""]
    midpoint = page.width / 2
    sources.extend(
        [
            page.crop((0, 0, midpoint, page.height)).extract_text(layout=True) or "",
            page.crop((midpoint, 0, page.width, page.height)).extract_text(layout=True)
            or "",
        ]
    )
    return [line for source in sources for line in source.splitlines()]


def _metadata_digest(
    doi: str,
    title: str,
    abstract: str,
    keywords: list[str],
) -> hashlib._Hash:
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {
                "parser": PARSER_VERSION,
                "doi": doi,
                "title": title,
                "abstract": abstract,
                "keywords": keywords,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    )
    return digest


def _fingerprint_stream(
    handle,
    doi: str,
    title: str,
    abstract: str,
    keywords: list[str],
) -> str:
    digest = _metadata_digest(doi, title, abstract, keywords)
    handle.seek(0)
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    handle.seek(0)
    return digest.hexdigest()


def _stream_signature(handle) -> tuple[int, int, int, int]:
    stat = os.fstat(handle.fileno())
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def extract_evidence(
    pdf_path: str | Path,
    doi: str,
    title: str,
    abstract: str,
    keywords: list[str] | None,
) -> EvidencePacket:
    """Extract page-grounded section evidence without flattening the PDF."""
    path = Path(pdf_path)
    normalized_keywords = keywords or []
    if not path.is_file():
        return EvidencePacket(
            doi=doi,
            title=title,
            abstract=abstract,
            keywords=normalized_keywords,
            pdf_path=str(path),
            page_text={},
            spans=[],
            headings=[],
            warnings=["pdf_missing"],
            input_fingerprint=_metadata_digest(
                doi,
                title,
                abstract,
                normalized_keywords,
            ).hexdigest(),
        )

    page_text: dict[int, str] = {}
    headings: list[EvidenceSpan] = []
    warnings: list[str] = []
    pdf = None
    parse_error: Exception | None = None
    read_error: OSError | None = None
    source_changed = False
    input_fingerprint = _metadata_digest(
        doi,
        title,
        abstract,
        normalized_keywords,
    ).hexdigest()
    try:
        with path.open("rb") as source:
            try:
                initial_signature = _stream_signature(source)
                input_fingerprint = _fingerprint_stream(
                    source,
                    doi,
                    title,
                    abstract,
                    normalized_keywords,
                )
            except OSError as exc:
                read_error = exc

            if read_error is None:
                try:
                    pdf = pdfplumber.open(source)
                    for page_number, page in enumerate(pdf.pages, start=1):
                        text = page.extract_text(layout=True) or ""
                        page_text[page_number] = text
                        if not text.strip():
                            warnings.append(f"page_{page_number}_empty")
                        seen_on_page: set[tuple[str, str]] = set()
                        for line in _heading_lines(page):
                            detected = detect_heading(line)
                            if detected and detected not in seen_on_page:
                                kind, normalized = detected
                                headings.append(
                                    EvidenceSpan(
                                        kind,
                                        page_number,
                                        normalized,
                                        normalized,
                                    )
                                )
                                seen_on_page.add(detected)
                # pdfplumber/pdfminer expose malformed-file failures through
                # several built-in exception classes, so this parse boundary
                # is broad without catching BaseException.
                except Exception as exc:
                    parse_error = exc
                finally:
                    if pdf is not None:
                        try:
                            # Avoid ``with`` here: pdfplumber.__exit__ reparses
                            # pages in close(), masking malformed-page errors.
                            pdf.close()
                        except Exception as exc:
                            if parse_error is None:
                                parse_error = exc
                            if getattr(pdf, "stream_is_external", True) is False:
                                stream = getattr(pdf, "stream", None)
                                if stream is not None:
                                    try:
                                        stream.close()
                                    except Exception:
                                        pass

                try:
                    source_changed = _stream_signature(source) != initial_signature
                except OSError as exc:
                    read_error = exc
    except OSError as exc:
        read_error = exc

    if read_error is not None:
        warning = (
            "pdf_missing"
            if isinstance(read_error, FileNotFoundError)
            else f"pdf_read_failed:{type(read_error).__name__}"
        )
        return EvidencePacket(
            doi=doi,
            title=title,
            abstract=abstract,
            keywords=normalized_keywords,
            pdf_path=str(path),
            page_text={},
            spans=[],
            headings=[],
            warnings=[warning],
            input_fingerprint=input_fingerprint,
        )

    if source_changed:
        return EvidencePacket(
            doi=doi,
            title=title,
            abstract=abstract,
            keywords=normalized_keywords,
            pdf_path=str(path),
            page_text={},
            spans=[],
            headings=[],
            warnings=["pdf_changed_during_parse"],
            input_fingerprint=input_fingerprint,
        )

    if parse_error is not None:
        return EvidencePacket(
            doi=doi,
            title=title,
            abstract=abstract,
            keywords=normalized_keywords,
            pdf_path=str(path),
            page_text={},
            spans=[],
            headings=[],
            warnings=[f"pdf_parse_failed:{type(parse_error).__name__}"],
            input_fingerprint=input_fingerprint,
        )

    spans: list[EvidenceSpan] = []
    if page_text:
        last_page = max(page_text)
        for heading in headings:
            page_window = 2 if heading.kind == "model" else 1
            end_page = min(heading.page + page_window, last_page)
            for page in range(heading.page, end_page + 1):
                spans.append(
                    EvidenceSpan(
                        heading.kind,
                        page,
                        page_text[page][:12000],
                        heading.text,
                    )
                )

    return EvidencePacket(
        doi=doi,
        title=title,
        abstract=abstract,
        keywords=normalized_keywords,
        pdf_path=str(path),
        page_text=page_text,
        spans=spans,
        headings=headings,
        warnings=warnings,
        input_fingerprint=input_fingerprint,
    )
