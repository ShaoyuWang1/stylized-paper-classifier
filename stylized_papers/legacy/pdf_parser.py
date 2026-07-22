"""
PDF parser for Management Science papers.
Extracts: department (from History line), keywords, model section, and conclusion.
"""

import re
import pdfplumber
from pathlib import Path
from typing import List, Optional, Union


# ─── Department extraction ───────────────────────────────────────────────────

# Pattern: "History: Accepted by [Editor Name], [Department]."
# In PDF text, spaces may be collapsed, so be flexible.
_HISTORY_RE = re.compile(
    r"History\s*:.*?Accepted\s*by\s*[^,]+,\s*([^.\n]+)",
    re.IGNORECASE | re.DOTALL,
)


def extract_department(pdf_path: Union[str, Path]) -> Optional[str]:
    """Extract editorial department from the History line on page 1."""
    with pdfplumber.open(pdf_path) as pdf:
        text = pdf.pages[0].extract_text() or ""

    m = _HISTORY_RE.search(text)
    if m:
        dept = m.group(1).strip().rstrip(".")
        # normalize whitespace (PDF text can have collapsed spaces)
        dept = re.sub(r"\s+", " ", dept)
        return dept
    return None


# ─── Keywords extraction ────────────────────────────────────────────────────

# Pattern: "Keywords: kw1 • kw2 • kw3" on page 1 of MS papers.
_KEYWORDS_RE = re.compile(r"Keywords?\s*:\s*(.+)", re.IGNORECASE)


def extract_keywords(pdf_path: Union[str, Path]) -> Optional[List[str]]:
    """Extract author keywords from page 1. Returns list of lowercase strings, or None."""
    with pdfplumber.open(pdf_path) as pdf:
        text = pdf.pages[0].extract_text() or ""

    m = _KEYWORDS_RE.search(text)
    if not m:
        return None
    raw = m.group(1)
    # Keywords are separated by • or ; or ,
    parts = re.split(r"[•;,]", raw)
    return [p.strip().lower() for p in parts if p.strip()]


# ─── Model section extraction ────────────────────────────────────────────────

# Section headings that indicate the model description starts here.
# Supports both numbered ("2. Model", "3.1 Setup") and unnumbered ("Model", "The Model").
# Key terms checked via lookahead anywhere in the heading line.
_MODEL_HEADING_RE = re.compile(
    r"^\s*"
    r"(?:\d+(?:\.\d+)*\s*[.:\-]?\s*)?"  # optional section number
    # lookahead: heading line must contain a key term
    r"(?=[^\n]{0,120}\b(?:"
    r"model"                             # Model, Model Setup, Analytical Model, Base Model, ...
    r"|framework"                        # Framework, Theoretical Framework, ...
    r"|setup"                            # Setup, Experimental Setup (filtered by next-section)
    r"|problem\s+(?:formulation|setup|description|statement)"
    r"|preliminaries"
    r"|formulation"                      # Formulation, Problem Formulation
    r")\b)"
    r"[^\n]{1,120}$",                    # consume the heading line
    re.IGNORECASE | re.MULTILINE,
)

# Headings that signal the model section has ended.
# Matches numbered headings ("3. Analysis") and common unnumbered ALL-CAPS or
# Title-Case headings that start a new section.
_NEXT_SECTION_RE = re.compile(
    r"^\s*(?:"
    r"\d+(?:\.\d+)*\s*[.:\-]?\s+\S"     # numbered: "3. Analysis", "4 Results"
    r"|[A-Z][A-Z ]{3,}"                  # ALL-CAPS line: "ANALYSIS", "RESULTS"
    r")",
    re.MULTILINE,
)


def extract_model_section(pdf_path: Union[str, Path], max_chars: int = 1500) -> Optional[str]:
    """
    Find the 'Model' section and return the opening text (up to max_chars).
    Searches across all pages.
    """
    with pdfplumber.open(pdf_path) as pdf:
        full_text = "\n".join(
            page.extract_text() or "" for page in pdf.pages
        )

    m = _MODEL_HEADING_RE.search(full_text)
    if not m:
        return None

    # text after the heading
    after_heading = full_text[m.end():]

    # find where next section starts (to avoid reading too far)
    next_sec = _NEXT_SECTION_RE.search(after_heading)
    section_text = after_heading[: next_sec.start()] if next_sec else after_heading

    # clean up and truncate
    section_text = re.sub(r"\s+", " ", section_text).strip()
    return section_text[:max_chars]


# ─── Conclusion section extraction ───────────────────────────────────────────

_CONCLUSION_HEADING_RE = re.compile(
    r"^\s*"
    r"(?:\d+(?:\.\d+)*\s*[.:\-]?\s*)?"  # optional section number
    r"(?=[^\n]{0,120}\b(?:"
    r"conclusion"                         # Conclusion, Conclusions
    r"|concluding\s+remarks?"
    r"|discussion(?:\s+and\s+conclusion)?"
    r"|summary(?:\s+and\s+conclusion)?"
    r")\b)"
    r"[^\n]{1,120}$",
    re.IGNORECASE | re.MULTILINE,
)


def extract_conclusion(pdf_path: Union[str, Path], max_chars: int = 1500) -> Optional[str]:
    """
    Find the 'Conclusion' section and return the text (up to max_chars).
    Searches across all pages.
    """
    with pdfplumber.open(pdf_path) as pdf:
        full_text = "\n".join(
            page.extract_text() or "" for page in pdf.pages
        )

    m = _CONCLUSION_HEADING_RE.search(full_text)
    if not m:
        return None

    after_heading = full_text[m.end():]

    # end at next section or references
    end_re = re.compile(
        r"^\s*(?:"
        r"\d+(?:\.\d+)*\s*[.:\-]?\s+\S"
        r"|[A-Z][A-Z ]{3,}"
        r"|References?\s*$"
        r"|REFERENCES?\s*$"
        r"|Appendix"
        r"|APPENDIX"
        r")",
        re.MULTILINE,
    )
    next_sec = end_re.search(after_heading)
    section_text = after_heading[: next_sec.start()] if next_sec else after_heading

    section_text = re.sub(r"\s+", " ", section_text).strip()
    return section_text[:max_chars]


# ─── Quick test ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else (
        "test/22MS-A Model of Search with Two Stages of Information Acquisition.pdf"
    )

    print(f"PDF: {path}\n")

    dept = extract_department(path)
    print(f"Department : {dept!r}\n")

    model = extract_model_section(path)
    if model:
        print(f"Model section (first 600 chars):\n{model[:600]}")
    else:
        print("Model section: not found")
