"""Dependency-light CrossRef and EBSCO helpers for Management Science."""

from __future__ import annotations

import html
import math
import os
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urljoin

import requests
from dotenv import load_dotenv


EBSCO_URL = "https://research.ebsco.com/c/ygnjta/search"
MS_PRINT_ISSN = "0025-1909"
MS_EISSN = "1526-5501"
_DOWNLOADER_DIR = Path(__file__).resolve().parents[3] / "paper-downloader"
_TITLE_MARKUP_RE = re.compile(r"</?[A-Za-z][^<>]*>")
_MONTH_PATTERN = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_BIBLIOGRAPHIC_SUFFIX_RE = re.compile(
    rf"^(?:{_MONTH_PATTERN}(?:\s+{_MONTH_PATTERN})?\s*\d{{4}}|\d{{4}})"
    r"(?:\s+(?:vol(?:ume)?|issue|no|number|pages?|pp?|"
    r"\d+[a-z]?|[eps]\d+))*$"
)
_CROSSREF_MAX_ATTEMPTS = 4
_CROSSREF_MAX_DELAY_SECONDS = 30.0
load_dotenv(_DOWNLOADER_DIR / ".env")

BOUNDED_REPAIR_REJECTED_REASON = "bounded_repair_candidate_rejected"

TERMINAL_FAILURE_REASONS = frozenset(
    {
        BOUNDED_REPAIR_REJECTED_REASON,
        "ebsco_exact_not_found",
        "detail_title_mismatch",
        "detail_doi_mismatch",
        "journal_mismatch",
    }
)


@dataclass(frozen=True)
class JournalIdentity:
    names: tuple[str, ...]
    issns: tuple[str, ...]
    qualified_prefixes: tuple[str, ...] = ()


MS_IDENTITY = JournalIdentity(
    ("Management Science",),
    ("0025-1909", "1526-5501"),
    ("Management Science (INFORMS)",),
)
MSOM_IDENTITY = JournalIdentity(
    (
        "Manufacturing & Service Operations Management",
        "Manufacturing and Service Operations Management",
    ),
    ("1523-4614", "1526-5498"),
    (
        "Manufacturing & Service Operations Management (INFORMS)",
        "Manufacturing & Service Operations Management (M&SOM) (INFORMS)",
    ),
)
POMS_IDENTITY = JournalIdentity(
    ("Production and Operations Management",),
    ("1059-1478", "1937-5956"),
    (
        "Production and Operations Management (Wiley)",
        "Production and Operations Management (SAGE)",
        "Production & Operations Management",
    ),
)


@dataclass(frozen=True)
class DownloadOutcome:
    success: bool
    reason: str
    transient: bool

    def __bool__(self) -> bool:
        return self.success


@dataclass(frozen=True)
class SearchCandidate:
    title: str
    href: str
    publication: str = ""
    record_type: str = ""


@dataclass(frozen=True)
class DetailIdentity:
    title: str
    doi: str
    source: str
    issn: str
    record_type: str


class SearchResultsTimeout(RuntimeError):
    pass


def normalize_doi(value: str) -> str:
    normalized = html.unescape(str(value or "")).strip().casefold()
    normalized = re.sub(
        r"^(?:doi\s*:\s*|https?://(?:dx\.)?doi\.org/)", "", normalized
    )
    return normalized.rstrip(".,;:)]}")


def normalize_title(value: str) -> str:
    plain_text = _TITLE_MARKUP_RE.sub(
        "", html.unescape(str(value or ""))
    )
    normalized = unicodedata.normalize(
        "NFKC", plain_text
    ).casefold()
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


def journal_matches(
    text: str, identity: JournalIdentity = MS_IDENTITY
) -> bool:
    raw = str(text or "").casefold()
    if any(
        re.search(
            rf"(?<![0-9a-z]){re.escape(issn.casefold())}(?![0-9a-z])",
            raw,
        )
        for issn in identity.issns
    ):
        return True
    normalized = normalize_title(raw)
    if normalized in {normalize_title(name) for name in identity.names}:
        return True
    for prefix in identity.qualified_prefixes:
        normalized_prefix = normalize_title(prefix)
        if normalized == normalized_prefix:
            return True
        marker = f"{normalized_prefix} "
        if normalized.startswith(marker):
            suffix = normalized[len(marker) :]
            if _BIBLIOGRAPHIC_SUFFIX_RE.fullmatch(suffix):
                return True
    return False


def _is_manuscript(publication: str, record_type: str) -> bool:
    normalized = normalize_title(f"{record_type} {publication}")
    return any(
        marker in normalized
        for marker in (
            "working paper",
            "preprint",
            "manuscript",
            "ssrn",
        )
    )


def _exact_candidates(
    candidates: list[SearchCandidate],
    target_title: str,
    identity: JournalIdentity = MS_IDENTITY,
) -> list[SearchCandidate]:
    title = normalize_title(target_title)
    exact: list[SearchCandidate] = []
    for candidate in candidates:
        if not title or normalize_title(candidate.title) != title:
            continue
        if candidate.publication and not (
            journal_matches(candidate.publication, identity)
            or _is_manuscript(candidate.publication, candidate.record_type)
        ):
            continue
        exact.append(candidate)

    def rank(candidate: SearchCandidate) -> int:
        if journal_matches(candidate.publication, identity):
            return 0
        if _is_manuscript(candidate.publication, candidate.record_type):
            return 1
        return 2

    return sorted(exact, key=rank)


def exact_candidate_hrefs(
    candidates: list[SearchCandidate],
    target_doi: str,
    target_title: str,
    identity: JournalIdentity = MS_IDENTITY,
) -> list[str]:
    """Return hrefs for structured exact-title candidates only."""
    del target_doi
    hrefs: list[str] = []
    for candidate in _exact_candidates(candidates, target_title, identity):
        if candidate.href and candidate.href not in hrefs:
            hrefs.append(candidate.href)
    return hrefs


def _clean(raw: str) -> str:
    return re.sub(r"<[^>]+>", " ", raw or "").strip()


def _crossref_contact() -> str:
    for variable in ("CROSSREF_EMAIL", "UNPAYWALL_EMAIL"):
        contact = os.environ.get(variable, "").strip()
        if contact:
            return contact
    return ""


def _crossref_retry_delay(response, failure_index: int) -> float:
    backoff = min(2.0**failure_index, _CROSSREF_MAX_DELAY_SECONDS)
    if response is None or response.status_code != 429:
        return backoff
    raw_retry_after = response.headers.get("Retry-After")
    try:
        retry_after = float(raw_retry_after)
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(raw_retry_after)
        except (TypeError, ValueError, OverflowError):
            return backoff
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        retry_after = max(
            0.0, (retry_at - datetime.now(timezone.utc)).total_seconds()
        )
    if retry_after < 0 or not math.isfinite(retry_after):
        return backoff
    return min(retry_after, _CROSSREF_MAX_DELAY_SECONDS)


def fetch_papers(year: int, month: int, issn: str) -> list[dict]:
    date_str = f"{year}-{month:02d}"
    params = {
        "filter": f"issn:{issn},from-pub-date:{date_str},until-pub-date:{date_str}",
        "rows": 200,
        "select": "DOI,title,abstract,published",
    }
    contact = _crossref_contact()
    user_agent = "stylized-classifier/2.0"
    if contact:
        params["mailto"] = contact
        user_agent = f"{user_agent} (mailto:{contact})"

    for attempt in range(_CROSSREF_MAX_ATTEMPTS):
        try:
            response = requests.get(
                "https://api.crossref.org/works",
                params=params,
                headers={"User-Agent": user_agent},
                timeout=30,
            )
        except (requests.Timeout, requests.ConnectionError):
            if attempt + 1 == _CROSSREF_MAX_ATTEMPTS:
                raise
            time.sleep(_crossref_retry_delay(None, attempt))
            continue

        retryable = response.status_code == 429 or (
            500 <= response.status_code < 600
        )
        if retryable and attempt + 1 < _CROSSREF_MAX_ATTEMPTS:
            time.sleep(_crossref_retry_delay(response, attempt))
            continue
        response.raise_for_status()
        break

    return [
        {
            "doi": item.get("DOI", ""),
            "title": (item.get("title") or [""])[0],
            "abstract": _clean(item.get("abstract", "") or ""),
        }
        for item in response.json()["message"]["items"]
    ]


def login(page) -> bool:
    try:
        page.goto(EBSCO_URL)
        page.wait_for_load_state("domcontentloaded", timeout=15000)
        page.wait_for_timeout(2000)
    except Exception:
        return False
    try:
        page.wait_for_selector("input[placeholder*='Search']", timeout=5000)
        return True
    except Exception:
        pass
    try:
        page.get_by_label("账号", exact=True).fill(os.environ["SCHOOL_USERNAME"])
        page.get_by_label("密码").fill(os.environ["SCHOOL_PASSWORD"])
        page.get_by_role("button", name="登录").click()
        page.wait_for_load_state("domcontentloaded", timeout=20000)
        page.wait_for_timeout(2000)
    except Exception:
        return False
    content = page.content().casefold()
    if "information release" in content:
        try:
            page.eval_on_selector("input[value='Accept']", "el => el.click()")
            try:
                page.wait_for_url("https://research.ebsco.com/**", timeout=30000)
            except Exception:
                page.wait_for_load_state("domcontentloaded", timeout=15000)
            page.wait_for_timeout(2000)
        except Exception:
            return False
    try:
        page.goto(EBSCO_URL)
        page.wait_for_selector("input[placeholder*='Search']", timeout=20000)
        return True
    except Exception:
        return False


def _dismiss(page) -> bool:
    try:
        if page.locator(".nuc-session-expired-modal__overlay").is_visible(timeout=1000):
            try:
                page.locator(".nuc-session-expired-modal button").first.click(
                    timeout=3000
                )
            except Exception:
                pass
            return True
    except Exception:
        pass
    try:
        button = page.get_by_role("button", name="Sign in")
        if button.is_visible(timeout=1500):
            button.click(timeout=5000)
            page.wait_for_load_state("domcontentloaded", timeout=20000)
            page.wait_for_timeout(2000)
            return True
    except Exception:
        pass
    return False


def _search_candidates(page, query: str, timeout: int) -> list[SearchCandidate]:
    search = page.get_by_placeholder("Search articles, books,")
    search.fill(query)
    search.press("Enter")
    try:
        page.wait_for_url("**/search/results**", timeout=timeout)
        page.wait_for_selector("a[href*='/search/details/']", timeout=timeout)
    except Exception as error:
        raise SearchResultsTimeout(str(error)) from error

    links = page.locator("a[href*='/search/details/']")
    candidates: list[SearchCandidate] = []
    for index in range(links.count()):
        link = links.nth(index)
        href = link.get_attribute("href") or ""
        title = " ".join(link.inner_text().split())
        article = link.locator("xpath=ancestor::article[1]")
        publication = ""
        record_type = ""
        if article.count():
            published = article.first.locator(
                "[data-auto='result-item-metadata-content--published']"
            )
            kind = article.first.locator("[data-auto='article-type']")
            if published.count():
                publication = " ".join(published.first.inner_text().split())
            if kind.count():
                record_type = " ".join(kind.first.inner_text().split())
        candidates.append(
            SearchCandidate(title, href, publication, record_type)
        )
    return candidates


def validate_detail_identity(
    detail: DetailIdentity,
    target_doi: str,
    target_title: str,
    *,
    identity: JournalIdentity = MS_IDENTITY,
) -> DownloadOutcome:
    if normalize_title(detail.title) != normalize_title(target_title):
        return DownloadOutcome(False, "detail_title_mismatch", False)

    manuscript = _is_manuscript(detail.source, detail.record_type)
    if not manuscript and not any((detail.doi, detail.source, detail.issn)):
        return DownloadOutcome(False, "detail_metadata_missing", True)
    if (
        detail.doi
        and not manuscript
        and normalize_doi(detail.doi) != normalize_doi(target_doi)
    ):
        return DownloadOutcome(False, "detail_doi_mismatch", False)

    if detail.source and not (
        journal_matches(detail.source, identity) or manuscript
    ):
        return DownloadOutcome(False, "journal_mismatch", False)
    if detail.issn and not (
        journal_matches(detail.issn, identity) or manuscript
    ):
        return DownloadOutcome(False, "journal_mismatch", False)
    return DownloadOutcome(True, "identity_verified", False)


def _detail_text(page, selector: str) -> str:
    locator = page.locator(selector)
    if not locator.count():
        return ""
    return " ".join(locator.first.inner_text().split())


def _read_detail_identity(
    page, candidate: SearchCandidate
) -> DetailIdentity:
    return DetailIdentity(
        title=_detail_text(page, "[data-auto='hero-card-title']"),
        doi=_detail_text(page, "li#DOI"),
        source=_detail_text(page, "#Src + ul"),
        issn=_detail_text(page, "#ISSN + ul"),
        record_type=candidate.record_type,
    )


def _download_candidate(
    page,
    candidate: SearchCandidate,
    doi: str,
    title: str,
    output_path: Path,
    *,
    identity: JournalIdentity = MS_IDENTITY,
) -> DownloadOutcome:
    try:
        page.goto(urljoin(EBSCO_URL, candidate.href))
        page.wait_for_load_state("domcontentloaded", timeout=15000)
        page.wait_for_selector(
            "[data-auto='hero-card-title']", timeout=15000
        )
    except Exception:
        return DownloadOutcome(False, "detail_load_timeout", True)

    if _dismiss(page):
        return DownloadOutcome(False, "session_expired", True)
    try:
        detail = _read_detail_identity(page, candidate)
    except Exception:
        return DownloadOutcome(False, "detail_unavailable", True)
    validation = validate_detail_identity(
        detail, doi, title, identity=identity
    )
    if not validation.success:
        return validation

    try:
        button = page.locator(
            "button[data-auto='card-call-to-action-download-button']"
        )
        if not button.count():
            return DownloadOutcome(False, "download_button_missing", True)
        button.first.click(timeout=8000)
    except Exception:
        return DownloadOutcome(False, "download_button_missing", True)
    try:
        with page.expect_download(timeout=30000) as download_info:
            page.locator(
                "button[data-auto='bulk-download-modal-download-button']"
            ).first.click(timeout=10000)
        download_info.value.save_as(output_path)
        return DownloadOutcome(True, "downloaded", False)
    except Exception:
        return DownloadOutcome(False, "download_timeout", True)


def download_one(
    page,
    doi: str,
    title: str,
    output_path: Path,
    *,
    identity: JournalIdentity = MS_IDENTITY,
) -> DownloadOutcome:
    try:
        page.goto(EBSCO_URL)
        page.wait_for_load_state("domcontentloaded", timeout=15000)
        page.wait_for_timeout(2000)
    except Exception:
        return DownloadOutcome(False, "search_navigation_error", True)
    if _dismiss(page):
        return DownloadOutcome(False, "session_expired", True)
    try:
        page.wait_for_selector("input[placeholder*='Search']", timeout=5000)
    except Exception:
        return DownloadOutcome(False, "search_unavailable", True)

    visited: set[str] = set()
    saw_exact_candidate = False
    last_transient: DownloadOutcome | None = None
    last_deterministic: DownloadOutcome | None = None
    queries = [(doi, 10000), (title, 15000)]
    for query, timeout in queries:
        if not str(query).strip():
            continue
        try:
            page.goto(EBSCO_URL)
            page.wait_for_selector(
                "input[placeholder*='Search']", timeout=10000
            )
            candidates = _search_candidates(page, str(query), timeout)
        except SearchResultsTimeout:
            last_transient = DownloadOutcome(
                False, "search_results_timeout", True
            )
            continue
        except Exception:
            last_transient = DownloadOutcome(
                False, "search_results_error", True
            )
            continue
        if _dismiss(page):
            return DownloadOutcome(False, "session_expired", True)
        exact = _exact_candidates(candidates, title, identity)
        saw_exact_candidate = saw_exact_candidate or bool(exact)
        for candidate in exact:
            if candidate.href in visited:
                continue
            visited.add(candidate.href)
            outcome = _download_candidate(
                page,
                candidate,
                doi,
                title,
                output_path,
                identity=identity,
            )
            if outcome.success:
                return outcome
            if outcome.reason == "session_expired":
                return outcome
            if outcome.transient:
                last_transient = outcome
            else:
                last_deterministic = outcome

    if last_transient is not None:
        return last_transient
    if last_deterministic is not None:
        return last_deterministic

    reason = (
        "ebsco_pdf_not_available"
        if saw_exact_candidate
        else "ebsco_exact_not_found"
    )
    return DownloadOutcome(False, reason, False)
