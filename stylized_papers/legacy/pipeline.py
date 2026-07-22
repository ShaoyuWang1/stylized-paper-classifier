"""
Unified monthly pipeline for stylized model classification.

Supports MS, MSOM, and POMS.  Call run_month() with the journal abbreviation;
the pipeline selects the right ISSN, download routes, and PDF extraction flags.

    run_month(year, month, journal_abbr, on_progress=None) → results dict

Results are saved to results/{journal_abbr.lower()}/{year}-{month:02d}.json.
Stylized PDFs are copied to papers/{journal_abbr.lower()}/{year}-{month:02d}/.
"""

import sys, os, json, re, time, requests, shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional
from dotenv import load_dotenv

_DOWNLOADER_DIR = Path(__file__).resolve().parents[3] / "paper-downloader"
load_dotenv(_DOWNLOADER_DIR / ".env")
sys.path.insert(0, str(_DOWNLOADER_DIR))
sys.path.insert(0, ".")

from downloader.models import PaperMeta
from downloader.namer import make_filename
from downloader.sources import unpaywall
from downloader.downloader import download_pdf
from .pdf_parser import extract_department, extract_keywords, extract_model_section, extract_conclusion
from .classifier import Paper, Label, classify_by_rules, classify_with_llm

EBSCO_URL = "https://research.ebsco.com/c/ygnjta/search"

# ─── Journal registry ─────────────────────────────────────────────────────────

JOURNALS: Dict[str, dict] = {
    "MS": {
        "journal":        "Management Science",
        "journal_abbr":   "MS",
        "issn":           "0025-1909",
        "has_department": True,   # R1: extract dept line from PDF
        "use_unpaywall":  False,
    },
    "MSOM": {
        "journal":        "Manufacturing & Service Operations Management",
        "journal_abbr":   "MSOM",
        "issn":           "1523-4614",
        "has_department": False,
        "use_unpaywall":  False,
    },
    "POMS": {
        "journal":        "Production and Operations Management",
        "journal_abbr":   "POMS",
        "issn":           "1059-1478",
        "has_department": False,
        "use_unpaywall":  True,
    },
    "MKT": {
        "journal":        "Marketing Science",
        "journal_abbr":   "MKT",
        "issn":           "0732-2399",
        "has_department": False,
        "use_unpaywall":  False,
    },
    "ISR": {
        "journal":        "Information Systems Research",
        "journal_abbr":   "ISR",
        "issn":           "1047-7047",
        "has_department": False,
        "use_unpaywall":  False,
    },
}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _clean(raw: str) -> str:
    return re.sub(r"<[^>]+>", " ", raw or "").strip()


def _fetch_papers(year: int, month: int, issn: str) -> List[dict]:
    date_str = f"{year}-{month:02d}"
    r = requests.get(
        "https://api.crossref.org/works",
        params={
            "filter": f"issn:{issn},from-pub-date:{date_str},until-pub-date:{date_str}",
            "rows":   200,
            "select": "DOI,title,abstract,published",
        },
        headers={"User-Agent": "stylized-classifier/1.0"},
        timeout=30,
    )
    r.raise_for_status()
    return [
        {
            "doi":      item.get("DOI", ""),
            "title":    (item.get("title") or [""])[0],
            "abstract": _clean(item.get("abstract", "") or ""),
        }
        for item in r.json()["message"]["items"]
    ]


def _pdf_out(doi: str, title: str, year: int, month: int, journal_abbr: str) -> Path:
    cfg = JOURNALS[journal_abbr]
    d = Path(f"work/{journal_abbr.lower()}/{year}-{month:02d}")
    d.mkdir(parents=True, exist_ok=True)
    meta = PaperMeta(
        title=title, doi=doi, year=year,
        journal=cfg["journal"], journal_abbr=journal_abbr,
        is_working_paper=False,
    )
    return d / (make_filename(meta) + ".pdf")


def _try_unpaywall(doi: str, title: str, year: int, month: int, journal_abbr: str) -> Optional[Path]:
    email = os.environ.get("UNPAYWALL_EMAIL", "")
    if not email:
        return None
    url = unpaywall.find_pdf_url(doi, email=email)
    if not url:
        return None
    out = _pdf_out(doi, title, year, month, journal_abbr)
    try:
        download_pdf(url, out)
        return out
    except Exception:
        return None


def _try_sage(doi: str, title: str, year: int, month: int, journal_abbr: str) -> Optional[Path]:
    """SAGE CNPeReading — IP-based auth, no browser. Covers POMS (10.1177/*)."""
    if not doi.startswith("10.1177/"):
        return None
    try:
        from downloader.sources import sage as sage_src
        out = _pdf_out(doi, title, year, month, journal_abbr)
        return out if sage_src.download(doi, out) else None
    except Exception:
        return None


# ─── EBSCO browser helpers ────────────────────────────────────────────────────

def _login(page) -> bool:
    try:
        page.goto(EBSCO_URL)
        page.wait_for_load_state("domcontentloaded", timeout=15000)
        page.wait_for_timeout(2000)
    except Exception:
        return False
    if "research.ebsco.com" in page.url:
        return True
    try:
        page.get_by_label("账号", exact=True).fill(os.environ["SCHOOL_USERNAME"])
        page.get_by_label("密码").fill(os.environ["SCHOOL_PASSWORD"])
        page.get_by_role("button", name="登录").click()
        page.wait_for_load_state("domcontentloaded", timeout=20000)
        page.wait_for_timeout(2000)
    except Exception:
        return False
    if "Information Release" in page.content() or "information release" in page.content().lower():
        try:
            page.eval_on_selector("input[value='Accept']", "el => el.click()")
            try:
                page.wait_for_url("https://research.ebsco.com/**", timeout=30000)
            except Exception:
                page.wait_for_load_state("domcontentloaded", timeout=15000)
            page.wait_for_timeout(2000)
        except Exception:
            pass
    page.goto(EBSCO_URL)
    try:
        page.wait_for_selector("input[placeholder*='Search']", timeout=20000)
        return True
    except Exception:
        return False


def _dismiss(page) -> bool:
    try:
        if page.locator(".nuc-session-expired-modal__overlay").is_visible(timeout=1000):
            try:
                page.locator(".nuc-session-expired-modal button").first.click(timeout=3000)
            except Exception:
                pass
            return True
    except Exception:
        pass
    try:
        btn = page.get_by_role("button", name="Sign in")
        if btn.is_visible(timeout=1500):
            btn.click(timeout=5000)
            page.wait_for_load_state("domcontentloaded", timeout=20000)
            page.wait_for_timeout(2000)
            return True
    except Exception:
        pass
    return False


def _dl_one(page, doi: str, title: str, out_path: Path, journal_fragment: Optional[str] = None) -> bool:
    """
    Download one paper from EBSCO.
    Searches by DOI first; falls back to title.
    If journal_fragment (ISSN) provided, verifies the detail page before downloading.
    """
    try:
        page.goto(EBSCO_URL)
        page.wait_for_load_state("domcontentloaded", timeout=15000)
        page.wait_for_timeout(2000)
    except Exception:
        return False
    if _dismiss(page):
        return False
    try:
        page.wait_for_selector("input[placeholder*='Search']", timeout=5000)
    except Exception:
        return False

    search = page.get_by_placeholder("Search articles, books,")

    # Primary: DOI search
    search.fill(doi)
    search.press("Enter")
    found = False
    try:
        page.wait_for_selector("a[href*='/search/details/']", timeout=10000)
        found = True
    except Exception:
        pass

    # Fallback: title search
    if not found:
        search.fill(title)
        search.press("Enter")
        try:
            page.wait_for_selector("a[href*='/search/details/']", timeout=15000)
            found = True
        except Exception:
            return False

    if _dismiss(page):
        return False
    page.locator("a[href*='/search/details/']").first.click()
    page.wait_for_load_state("domcontentloaded", timeout=10000)
    page.wait_for_timeout(2000)
    _dismiss(page)

    if journal_fragment:
        try:
            if journal_fragment.lower() not in page.inner_text("body").lower():
                return False
        except Exception:
            pass

    try:
        page.locator("button[data-auto='card-call-to-action-download-button']").click(timeout=10000)
    except Exception:
        return False
    try:
        with page.expect_download(timeout=30000) as dl_info:
            page.locator("button[data-auto='bulk-download-modal-download-button']").click(timeout=10000)
        dl_info.value.save_as(out_path)
        return True
    except Exception:
        return False


# ─── Main pipeline ────────────────────────────────────────────────────────────

def run_month(
    year: int,
    month: int,
    journal_abbr: str,
    on_progress: Optional[Callable] = None,
    skip_s3: bool = False,
) -> dict:
    """
    Run full classification pipeline for one journal-month.

    Args:
        year, month:    Publication date to process.
        journal_abbr:   One of "MS", "MSOM", "POMS".
        on_progress:    Optional callback(stage, done, total).
        skip_s3:        If True, stop after S2 (no LLM). Uncertain papers stay uncertain.

    Returns:
        Results dict; also saved to results/{journal_abbr.lower()}/{year}-{month:02d}.json.
    """
    cfg = JOURNALS[journal_abbr]
    issn            = cfg["issn"]
    journal         = cfg["journal"]
    has_department  = cfg["has_department"]
    abbr_lower      = journal_abbr.lower()
    journal_fragment = issn  # used as EBSCO journal verifier

    results_dir  = Path(f"results/{abbr_lower}")
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / f"{year}-{month:02d}.json"

    if results_file.exists():
        return json.loads(results_file.read_text(encoding="utf-8"))

    def emit(stage: str, done: int, total: int):
        if on_progress:
            on_progress(stage, done, total)

    # ── Fetch ─────────────────────────────────────────────────────────────────
    emit("fetch", 0, 1)
    papers = _fetch_papers(year, month, issn)
    emit("fetch", 1, len(papers))

    # ── S1: abstract rules ────────────────────────────────────────────────────
    classified: List[dict] = []
    uncertain_s1: List[dict] = []
    for i, p in enumerate(papers):
        paper = Paper(doi=p["doi"], title=p["title"], abstract=p["abstract"])
        res = classify_by_rules(paper)
        entry = {
            "doi": p["doi"], "title": p["title"], "abstract": p["abstract"],
            "label": res.label.value, "rule": res.rule,
            "reason": res.reason, "confidence": res.confidence,
            "pdf_path": None, "department": None, "keywords": None,
            "model_text": None, "conclusion_text": None,
        }
        classified.append(entry)
        if res.label == Label.UNCERTAIN:
            uncertain_s1.append(p)
        emit("S1", i + 1, len(papers))

    # ── Download uncertain PDFs for classification ──────────────────────────
    pdf_map: Dict[str, Path] = {}
    still_need: List[dict] = []

    for p in uncertain_s1:
        existing = _pdf_out(p["doi"], p["title"], year, month, journal_abbr)
        if existing.exists():
            pdf_map[p["doi"]] = existing
        else:
            path = _try_unpaywall(p["doi"], p["title"], year, month, journal_abbr) if cfg["use_unpaywall"] else None
            if not path:
                path = _try_sage(p["doi"], p["title"], year, month, journal_abbr)
            if path:
                pdf_map[p["doi"]] = path
            else:
                still_need.append(p)

    # EBSCO for remaining uncertain papers (single browser session, resilient)
    ebsco_failed: List[str] = []  # DOIs that EBSCO couldn't download
    if still_need:
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                page = browser.new_page()
                logged_in = _login(page)
                if not logged_in:
                    print(f"    ⚠ EBSCO login failed, skipping {len(still_need)} papers")
                for i, p in enumerate(still_need):
                    if not logged_in:
                        ebsco_failed.append(p["doi"])
                        continue
                    out = _pdf_out(p["doi"], p["title"], year, month, journal_abbr)
                    ok = _dl_one(page, p["doi"], p["title"], out, journal_fragment)
                    # retry up to 2 more times with re-login
                    for attempt in range(2):
                        if ok:
                            break
                        time.sleep(3)
                        if _login(page):
                            ok = _dl_one(page, p["doi"], p["title"], out, journal_fragment)
                        else:
                            logged_in = False
                            break
                    if ok:
                        pdf_map[p["doi"]] = out
                    else:
                        ebsco_failed.append(p["doi"])
                    emit("download", i + 1, len(still_need))
                    time.sleep(1)
                browser.close()
        except Exception as e:
            print(f"    ⚠ EBSCO browser crashed: {e}")
            # mark all remaining as failed
            downloaded_dois = set(pdf_map.keys())
            for p in still_need:
                if p["doi"] not in downloaded_dois:
                    ebsco_failed.append(p["doi"])

    # ── S2: PDF rules (department + keywords) ─────────────────────────────────
    uncertain_s2: List[dict] = []
    for i, entry in enumerate(classified):
        if entry["label"] != Label.UNCERTAIN.value:
            continue
        pdf_path = pdf_map.get(entry["doi"])
        if pdf_path and pdf_path.exists():
            dept = kws = model_text = conclusion_text = None
            if has_department:
                try: dept = extract_department(pdf_path)
                except Exception: pass
            try: kws = extract_keywords(pdf_path)
            except Exception: pass
            try: model_text = extract_model_section(pdf_path)
            except Exception: pass
            try: conclusion_text = extract_conclusion(pdf_path)
            except Exception: pass
            paper = Paper(
                doi=entry["doi"], title=entry["title"], abstract=entry["abstract"],
                department=dept, keywords=kws, model_section_text=model_text,
            )
            res = classify_by_rules(paper)
            entry.update({
                "pdf_path": str(pdf_path), "department": dept,
                "keywords": kws, "model_text": model_text,
                "conclusion_text": conclusion_text,
                "label": res.label.value, "rule": res.rule,
                "reason": res.reason, "confidence": res.confidence,
            })
        if entry["label"] == Label.UNCERTAIN.value:
            uncertain_s2.append(entry)
        emit("S2", i + 1, len(classified))

    # ── S3: LLM ──────────────────────────────────────────────────────────────
    if not skip_s3:
        for i, entry in enumerate(uncertain_s2):
            paper = Paper(
                doi=entry["doi"], title=entry["title"], abstract=entry["abstract"],
                model_section_text=entry.get("model_text"),
                conclusion_text=entry.get("conclusion_text"),
            )
            res = classify_with_llm(paper)
            entry.update({
                "label": res.label.value, "rule": res.rule,
                "reason": res.reason, "confidence": res.confidence,
            })
            emit("S3", i + 1, len(uncertain_s2))

    # ── Collect ALL stylized papers ──────────────────────────────────────────
    stylized_dir = Path(f"papers/{abbr_lower}/{year}/{year}-{month:02d}")
    stylized_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[str] = []

    yes_final = [e for e in classified if e["label"] == Label.YES.value]
    for i, e in enumerate(yes_final):
        meta = PaperMeta(
            title=e["title"], doi=e["doi"], year=year,
            journal=journal, journal_abbr=journal_abbr,
            is_working_paper=False,
        )
        dst = stylized_dir / (make_filename(meta) + ".pdf")

        # Already collected?
        if dst.exists():
            downloaded.append(e["doi"])
            continue

        # Already in work/ from classification stage?
        work_pdf = pdf_map.get(e["doi"])
        if work_pdf and work_pdf.exists():
            shutil.copy2(work_pdf, dst)
            downloaded.append(e["doi"])
            continue

        # Try SAGE (POMS) / Unpaywall
        path = _try_sage(e["doi"], e["title"], year, month, journal_abbr)
        if not path and cfg["use_unpaywall"]:
            path = _try_unpaywall(e["doi"], e["title"], year, month, journal_abbr)
        if path:
            shutil.copy2(path, dst)
            downloaded.append(e["doi"])
            continue

        # EBSCO as last resort — only open browser if we actually need it
        emit("stylized_dl", i + 1, len(yes_final))

    # EBSCO batch for remaining stylized papers without PDFs
    need_ebsco = [e for e in yes_final if e["doi"] not in downloaded]
    if need_ebsco:
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                page = browser.new_page()
                logged_in = _login(page)
                for i, e in enumerate(need_ebsco):
                    if not logged_in:
                        break
                    meta = PaperMeta(
                        title=e["title"], doi=e["doi"], year=year,
                        journal=journal, journal_abbr=journal_abbr,
                        is_working_paper=False,
                    )
                    dst = stylized_dir / (make_filename(meta) + ".pdf")
                    ok = _dl_one(page, e["doi"], e["title"], dst, journal_fragment)
                    for attempt in range(2):
                        if ok:
                            break
                        time.sleep(3)
                        if _login(page):
                            ok = _dl_one(page, e["doi"], e["title"], dst, journal_fragment)
                        else:
                            logged_in = False
                            break
                    if ok:
                        downloaded.append(e["doi"])
                    emit("stylized_dl", i + 1, len(need_ebsco))
                    time.sleep(1)
                browser.close()
        except Exception as e:
            print(f"    ⚠ EBSCO browser crashed during stylized download: {e}")

    # ── Final counts ──────────────────────────────────────────────────────────
    no_final  = [e for e in classified if e["label"] == Label.NO.value]
    unc_final = [e for e in classified if e["label"] == Label.UNCERTAIN.value]

    result = {
        "journal":      journal,
        "journal_abbr": journal_abbr,
        "year":         year,
        "month":        month,
        "skip_s3":      skip_s3,
        "counts": {
            "total":        len(classified),
            "stylized":     len(yes_final),
            "not_stylized": len(no_final),
            "uncertain":    len(unc_final),
            "downloaded":   len(downloaded),
            "ebsco_failed": len(ebsco_failed),
        },
        "ebsco_failed": ebsco_failed,
        "all": classified,
    }

    results_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
