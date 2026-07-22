"""Strict local validation for PDFs used by semantic classification."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PdfValidation:
    valid: bool
    pages: int
    reason: str


def validate_pdf(path: str | Path) -> PdfValidation:
    candidate = Path(path)
    if not candidate.is_file():
        return PdfValidation(False, 0, "missing")

    try:
        with candidate.open("rb") as handle:
            if handle.read(5) != b"%PDF-":
                return PdfValidation(False, 0, "invalid_header")
    except OSError:
        return PdfValidation(False, 0, "unreadable")

    try:
        info = subprocess.run(
            ["pdfinfo", str(candidate)],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return PdfValidation(False, 0, "unreadable")
    if info.returncode != 0:
        return PdfValidation(False, 0, "unreadable")
    match = re.search(r"^Pages:\s+(\d+)\s*$", info.stdout, flags=re.MULTILINE)
    pages = int(match.group(1)) if match else 0
    if pages < 1:
        return PdfValidation(False, 0, "no_pages")

    return PdfValidation(True, pages, "ok")
