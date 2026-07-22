"""
Shared orchestrator + dashboard generator for all journals.

Invoked only through the explicit ``legacy-classify`` unified CLI command.
"""

import json, argparse
from pathlib import Path
from datetime import datetime
from .pipeline import run_month, JOURNALS

MONTH_NAMES = [
    "January","February","March","April","May","June",
    "July","August","September","October","November","December"
]

STAGE_LABELS = {
    "fetch":       "Fetching from CrossRef",
    "S1":          "Abstract rules",
    "download":    "Downloading PDFs",
    "S2":          "Keyword rules (PDF)",
    "S3":          "LLM classification",
    "stylized_dl": "Downloading stylized PDFs",
    "complete":    "Complete",
    "error":       "Error",
    "starting":    "Starting…",
}

RULE_COLORS = {
    "S1_abstract_positive": "#2563eb",
    "S1_abstract_negative": "#dc2626",
    "S2a_department":       "#7c3aed",
    "S2b_keywords":         "#0891b2",
    "S3_llm":               "#d97706",
}

HEADER_COLORS = {
    "MS":   ("135deg,#1e3a5f,#2563eb", "#1e3a5f"),
    "MSOM": ("135deg,#0f4c7a,#0ea5e9", "#0f4c7a"),
    "POMS": ("135deg,#134e4a,#0d9488", "#134e4a"),
    "MKT":  ("135deg,#4a1942,#9333ea", "#4a1942"),
    "ISR":  ("135deg,#1a3a2a,#16a34a", "#1a3a2a"),
}


# ─── Status helpers ───────────────────────────────────────────────────────────

def _status_file(journal_abbr: str, year: int) -> Path:
    return Path(f"status/{journal_abbr.lower()}_{year}.json")

def _dashboard_file(journal_abbr: str, year: int) -> Path:
    return Path(f"reports/{journal_abbr.lower()}_{year}_dashboard.html")

def _results_dir(journal_abbr: str) -> Path:
    return Path(f"results/{journal_abbr.lower()}")

def save_status(journal_abbr, year, month, stage, done, total, error=None):
    sf = _status_file(journal_abbr, year)
    sf.parent.mkdir(parents=True, exist_ok=True)
    sf.write_text(json.dumps({
        "journal": journal_abbr, "year": year,
        "current_month": month, "stage": stage,
        "done": done, "total": total,
        "error": error, "updated_at": datetime.now().isoformat(),
    }, indent=2, ensure_ascii=False))

def load_status(journal_abbr, year) -> dict:
    sf = _status_file(journal_abbr, year)
    if sf.exists():
        try: return json.loads(sf.read_text())
        except Exception: pass
    return {}

def load_all_results(journal_abbr, year) -> dict:
    rd = _results_dir(journal_abbr)
    results = {}
    for m in range(1, 13):
        rf = rd / f"{year}-{m:02d}.json"
        if rf.exists():
            try: results[m] = json.loads(rf.read_text())
            except Exception: pass
    return results


# ─── Dashboard generator ──────────────────────────────────────────────────────

def _badge(label):
    if label == "stylized":    return '<span class="badge yes">Stylized</span>'
    if label == "not_stylized": return '<span class="badge no">Not Stylized</span>'
    return '<span class="badge unc">Uncertain</span>'

def _rule_chip(rule):
    color = RULE_COLORS.get(rule or "", "#64748b")
    return f'<span class="rule" style="background:{color}">{rule or "—"}</span>'

def _row_class(label):
    return {"stylized": "row-yes", "not_stylized": "row-no"}.get(label, "row-unc")


def generate_dashboard(journal_abbr, year, results, status=None, errors=None):
    cfg = JOURNALS[journal_abbr]
    journal = cfg["journal"]
    grad, hdr = HEADER_COLORS.get(journal_abbr, ("135deg,#1e3a5f,#374151", "#1e3a5f"))

    errors = errors or {}
    status = status or {}

    tp = sum(r.get("counts",{}).get("total",0) for r in results.values())
    ts = sum(r.get("counts",{}).get("stylized",0) for r in results.values())
    tn = sum(r.get("counts",{}).get("not_stylized",0) for r in results.values())
    tu = sum(r.get("counts",{}).get("uncertain",0) for r in results.values())
    td = sum(r.get("counts",{}).get("downloaded",0) for r in results.values())
    rate = f"{ts/tp*100:.1f}%" if tp else "—"

    updated_at    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_m  = status.get("current_month", 0)
    run_st = status.get("stage", "")
    run_dn = status.get("done", 0)
    run_tt = status.get("total", 1) or 1

    # Monthly rows
    month_rows = []
    for m in range(1, 13):
        name = MONTH_NAMES[m - 1]
        if m in results:
            c = results[m].get("counts", {})
            s, n, u, t, d = c.get("stylized",0), c.get("not_stylized",0), c.get("uncertain",0), c.get("total",0), c.get("downloaded",0)
            pct = f"{s/t*100:.0f}%" if t else "—"
            month_rows.append(f'<tr><td><strong>{name}</strong></td><td class="c-yes">{s}</td><td class="c-no">{n}</td><td class="c-unc">{u}</td><td>{t}</td><td>{d}</td><td>{pct}</td><td><span class="status-done">✓ Done</span></td></tr>')
        elif m in errors:
            month_rows.append(f'<tr class="row-error"><td><strong>{name}</strong></td><td colspan="6" style="color:#dc2626;font-size:.8rem">⚠ {errors[m][:80]}</td><td><span class="status-error">✗ Error</span></td></tr>')
        elif m == run_m and run_st not in ("complete","error",""):
            sl = STAGE_LABELS.get(run_st, run_st)
            pv = int(run_dn / run_tt * 100)
            month_rows.append(f'<tr class="row-running"><td><strong>{name}</strong></td><td colspan="5"><div class="progress-wrap"><div class="progress-bar" style="width:{pv}%"></div></div><span style="font-size:.75rem;color:#64748b">{sl} — {run_dn}/{run_tt}</span></td><td>—</td><td><span class="status-running">⟳ Running</span></td></tr>')
        else:
            month_rows.append(f'<tr><td><strong>{name}</strong></td><td colspan="6" style="color:#94a3b8;font-size:.8rem">Not started</td><td><span class="status-pending">· Pending</span></td></tr>')

    # Paper rows
    paper_rows = []
    idx = 0
    for m in range(1, 13):
        if m not in results: continue
        for e in results[m].get("all", []):
            idx += 1
            lbl   = e.get("label","uncertain")
            doi   = e.get("doi","")
            abst  = (e.get("abstract") or "")[:200]
            doi_a = f'<a href="https://doi.org/{doi}" target="_blank">{doi}</a>' if doi else "—"
            paper_rows.append(
                f'<tr class="{_row_class(lbl)}" data-label="{lbl}" data-month="{m}">'
                f'<td class="idx">{idx}</td><td class="month-cell">{MONTH_NAMES[m-1][:3]}</td>'
                f'<td class="title-cell"><div class="title">{e.get("title","—")}</div>'
                f'<div class="doi">{doi_a}</div>'
                f'<div class="abstract">{abst}{"…" if len(e.get("abstract") or "")>200 else ""}</div></td>'
                f'<td>{_badge(lbl)}</td><td>{_rule_chip(e.get("rule",""))}</td>'
                f'<td class="reason">{e.get("reason","")}</td>'
                f'<td class="meta">{(e.get("confidence") or 0):.0%}</td></tr>'
            )

    paper_table = "\n".join(paper_rows) if paper_rows else '<tr><td colspan="7" style="text-align:center;padding:2rem;color:#94a3b8">No results yet — pipeline is running…</td></tr>'
    month_table = "\n".join(month_rows)
    months_done  = len(results)
    months_error = len(errors)

    prog_dots = "".join(
        f'<div class="prog-step"><div class="prog-dot dot-{"done" if m in results else "error" if m in errors else "running" if m==run_m and run_st not in ("complete","error","") else "pending"}"></div><span>{MONTH_NAMES[m-1][:3]}</span></div>'
        for m in range(1, 13)
    )
    month_btns = "".join(
        f'<button class="filter-btn" onclick="filterMonth({m}, this)">{MONTH_NAMES[m-1][:3]}</button>'
        for m in sorted(results.keys())
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="refresh" content="30">
<title>{journal_abbr} {year} — Live Dashboard</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#f1f5f9;color:#1e293b}}
.header{{background:linear-gradient({grad});color:white;padding:2rem 2.5rem;display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:1rem}}
.header h1{{font-size:1.7rem;font-weight:800;letter-spacing:-.02em}}
.header p{{opacity:.75;font-size:.9rem;margin-top:.35rem}}
.header-meta{{font-size:.8rem;opacity:.7;text-align:right}}
.header-meta .refresh-note{{font-size:.7rem;margin-top:.25rem}}
.progress-overview{{display:flex;gap:.75rem;padding:1rem 2.5rem;background:white;border-bottom:1px solid #e2e8f0;flex-wrap:wrap;align-items:center}}
.prog-step{{display:flex;align-items:center;gap:.4rem;font-size:.78rem}}
.prog-dot{{width:10px;height:10px;border-radius:50%}}
.dot-done{{background:#10b981}}.dot-error{{background:#ef4444}}.dot-running{{background:#f59e0b;animation:pulse 1s infinite}}.dot-pending{{background:#cbd5e1}}
@keyframes pulse{{0%,100%{{opacity:1}}50%{{opacity:.4}}}}
.summary-bar{{display:flex;gap:1rem;padding:1.5rem 2.5rem;flex-wrap:wrap;background:#fafafa;border-bottom:1px solid #e2e8f0}}
.stat{{text-align:center;padding:.5rem 1.5rem}}
.stat .n{{font-size:2.2rem;font-weight:800;line-height:1}}
.stat .l{{font-size:.7rem;color:#64748b;text-transform:uppercase;letter-spacing:.06em;margin-top:.2rem}}
.c-yes{{color:#059669}}.c-no{{color:#dc2626}}.c-unc{{color:#d97706}}.c-blue{{color:#0ea5e9}}.c-purple{{color:#7c3aed}}
.divider{{width:1px;background:#e2e8f0;margin:.25rem 0}}
.monthly-card{{margin:1.5rem 2.5rem 0;background:white;border-radius:12px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,.08)}}
.monthly-card h2{{padding:1rem 1.5rem;font-size:.85rem;color:#64748b;text-transform:uppercase;letter-spacing:.06em;border-bottom:1px solid #f1f5f9}}
.monthly-card table{{width:100%;border-collapse:collapse;font-size:.84rem}}
.monthly-card thead th{{padding:.6rem 1.2rem;text-align:left;color:#94a3b8;font-size:.72rem;text-transform:uppercase;background:#fafafa}}
.monthly-card tbody tr{{border-top:1px solid #f8fafc}}
.monthly-card tbody tr:hover{{background:#fafafa}}
.monthly-card td{{padding:.65rem 1.2rem;vertical-align:middle}}
.row-running{{background:#fffbeb}}.row-error{{background:#fff5f5}}
.status-done{{background:#d1fae5;color:#065f46;padding:.15rem .5rem;border-radius:8px;font-size:.72rem;font-weight:600}}
.status-running{{background:#fef3c7;color:#92400e;padding:.15rem .5rem;border-radius:8px;font-size:.72rem;font-weight:600}}
.status-error{{background:#fee2e2;color:#991b1b;padding:.15rem .5rem;border-radius:8px;font-size:.72rem;font-weight:600}}
.status-pending{{color:#94a3b8;font-size:.72rem}}
.progress-wrap{{height:6px;background:#f1f5f9;border-radius:3px;overflow:hidden;margin-bottom:.3rem;max-width:300px}}
.progress-bar{{height:100%;background:#f59e0b;border-radius:3px}}
.filters{{padding:1.2rem 2.5rem;display:flex;gap:.5rem;flex-wrap:wrap;align-items:center;margin-top:1rem}}
.filter-btn{{padding:.35rem .9rem;border:2px solid #e2e8f0;border-radius:16px;cursor:pointer;font-size:.78rem;background:white;transition:all .15s;white-space:nowrap}}
.filter-btn.active,.filter-btn:hover{{border-color:{hdr};background:#f0f9ff;color:{hdr};font-weight:600}}
.search{{padding:.35rem .85rem;border:2px solid #e2e8f0;border-radius:16px;font-size:.78rem;outline:none;min-width:240px}}
.search:focus{{border-color:{hdr}}}
.filter-sep{{width:1px;height:24px;background:#e2e8f0;margin:0 .25rem}}
.table-wrap{{overflow-x:auto;padding:0 2.5rem 3rem}}
table.main{{width:100%;border-collapse:collapse;background:white;border-radius:12px;overflow:hidden;box-shadow:0 1px 6px rgba(0,0,0,.08);font-size:.81rem}}
table.main thead th{{background:{hdr};color:white;padding:.7rem 1rem;text-align:left;font-weight:600;white-space:nowrap}}
table.main tbody tr{{border-bottom:1px solid #f1f5f9;transition:background .1s}}
table.main tbody tr:hover{{background:#f8fafc}}
.row-yes{{border-left:3px solid #10b981}}.row-no{{border-left:3px solid #f87171}}.row-unc{{border-left:3px solid #fbbf24}}
.idx,.month-cell{{color:#94a3b8;white-space:nowrap;padding:.7rem .6rem;font-size:.75rem}}
.title-cell{{padding:.7rem 1rem;max-width:280px}}
.title{{font-weight:600;color:#0f172a;line-height:1.4;margin-bottom:.2rem}}
.doi{{font-size:.68rem;color:#94a3b8}}.doi a{{color:{hdr};text-decoration:none}}
.abstract{{font-size:.72rem;color:#94a3b8;line-height:1.5;margin-top:.2rem}}
td{{padding:.7rem .9rem;vertical-align:top}}
.badge{{padding:.2rem .55rem;border-radius:10px;font-size:.7rem;font-weight:700;white-space:nowrap}}
.badge.yes{{background:#d1fae5;color:#065f46}}.badge.no{{background:#fee2e2;color:#991b1b}}.badge.unc{{background:#fef3c7;color:#92400e}}
.rule{{padding:.17rem .45rem;border-radius:4px;font-size:.67rem;color:white;font-family:monospace;white-space:nowrap}}
.reason{{max-width:230px;font-size:.76rem;color:#374151;line-height:1.5;padding:.7rem .9rem}}
.meta{{font-size:.7rem;color:#64748b;max-width:80px;white-space:nowrap}}
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>{journal_abbr} {year} — Live Classification Dashboard</h1>
    <p>{journal} &nbsp;·&nbsp; Full Year {year} &nbsp;·&nbsp; Stylized Model Identification</p>
  </div>
  <div class="header-meta">Last updated: {updated_at}<br><span class="refresh-note">Auto-refreshes every 30 s</span></div>
</div>
<div class="progress-overview">
  <span style="font-size:.78rem;font-weight:600;color:#64748b;margin-right:.5rem">PROGRESS</span>
  {prog_dots}
  <span style="margin-left:auto;font-size:.78rem;color:#64748b">{months_done}/12 months complete · {months_error} errors</span>
</div>
<div class="summary-bar">
  <div class="stat"><div class="n c-blue">{tp}</div><div class="l">Papers Processed</div></div>
  <div class="divider"></div>
  <div class="stat"><div class="n c-yes">{ts}</div><div class="l">Stylized ✅</div></div>
  <div class="stat"><div class="n c-no">{tn}</div><div class="l">Not Stylized</div></div>
  <div class="stat"><div class="n c-unc">{tu}</div><div class="l">Uncertain</div></div>
  <div class="divider"></div>
  <div class="stat"><div class="n c-purple">{rate}</div><div class="l">Stylized Rate</div></div>
  <div class="stat"><div class="n" style="color:{hdr}">{td}</div><div class="l">PDFs Downloaded</div></div>
</div>
<div class="monthly-card">
  <h2>Monthly Breakdown</h2>
  <table>
    <thead><tr><th>Month</th><th class="c-yes">Stylized</th><th class="c-no">Not Stylized</th><th class="c-unc">Uncertain</th><th>Total</th><th>Downloaded</th><th>Rate</th><th>Status</th></tr></thead>
    <tbody>{month_table}</tbody>
  </table>
</div>
<div class="filters">
  <button class="filter-btn active" onclick="filterLabel('all',this)">All</button>
  <button class="filter-btn" onclick="filterLabel('stylized',this)">Stylized Only</button>
  <button class="filter-btn" onclick="filterLabel('not_stylized',this)">Not Stylized</button>
  <button class="filter-btn" onclick="filterLabel('uncertain',this)">Uncertain</button>
  <div class="filter-sep"></div>
  {month_btns}
  <div class="filter-sep"></div>
  <input class="search" type="text" id="searchBox" placeholder="Search title or DOI…" oninput="applyFilter()">
</div>
<div class="table-wrap">
<table class="main">
  <thead><tr><th>#</th><th>Month</th><th>Title / Abstract</th><th>Label</th><th>Rule</th><th>Reason</th><th>Conf.</th></tr></thead>
  <tbody id="paperBody">{paper_table}</tbody>
</table>
</div>
<script>
let aL='all', aM=null;
function filterLabel(l,b){{aL=l;aM=null;document.querySelectorAll('.filter-btn').forEach(x=>x.classList.remove('active'));b.classList.add('active');applyFilter();}}
function filterMonth(m,b){{aM=m;aL='all';document.querySelectorAll('.filter-btn').forEach(x=>x.classList.remove('active'));b.classList.add('active');applyFilter();}}
function applyFilter(){{
  const q=document.getElementById('searchBox').value.toLowerCase();
  document.querySelectorAll('#paperBody tr[data-label]').forEach(r=>{{
    const ok=(aL==='all'||r.dataset.label===aL)&&(!aM||parseInt(r.dataset.month)===aM)&&(!q||r.textContent.toLowerCase().includes(q));
    r.style.display=ok?'':'none';
  }});
}}
</script>
</body>
</html>"""

    out = _dashboard_file(journal_abbr, year)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


# ─── Main orchestrator ────────────────────────────────────────────────────────

def _parse_year_range(raw: str) -> list:
    """Parse '2015-2024' or '2025' into a list of ints."""
    if "-" in raw:
        parts = raw.split("-", 1)
        return list(range(int(parts[0]), int(parts[1]) + 1))
    return [int(raw)]


def run_year(journal_abbr: str):
    parser = argparse.ArgumentParser()
    parser.add_argument("--year",      type=str, default="2025",
                        help="Single year or range, e.g. 2025 or 2015-2024")
    parser.add_argument("--month",     type=int, default=None, help="Single month (1-12)")
    parser.add_argument("--skip-s3",   action="store_true",    help="Stop after S2 (no LLM)")
    parser.add_argument("--dashboard", action="store_true",    help="Regenerate dashboard only")
    args = parser.parse_args()

    years  = _parse_year_range(args.year)
    skip_s3 = args.skip_s3

    # Dashboard-only mode (first year in range)
    if args.dashboard:
        for year in years:
            results = load_all_results(journal_abbr, year)
            out = generate_dashboard(journal_abbr, year, results, load_status(journal_abbr, year))
            print(f"Dashboard → {out}")
        return

    grand_total = 0
    grand_stylized = 0

    for year in years:
        months = [args.month] if args.month else list(range(1, 13))
        errors: dict = {}

        label = f"month {args.month}" if args.month else "full year"
        s3_note = " [skip S3]" if skip_s3 else ""
        print(f"\n{'='*60}")
        print(f"{journal_abbr} {year} — {label}{s3_note}")
        print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}\n")

        results = load_all_results(journal_abbr, year)
        generate_dashboard(journal_abbr, year, results, load_status(journal_abbr, year))

        for m in months:
            name = MONTH_NAMES[m - 1]
            rf = _results_dir(journal_abbr) / f"{year}-{m:02d}.json"

            if rf.exists():
                results[m] = json.loads(rf.read_text())
                c = results[m].get("counts", {})
                print(f"  [{name:10s}] cached ✓  {c.get('stylized',0)} stylized / {c.get('total',0)} total")
                continue

            print(f"  [{name:10s}] starting…", flush=True)
            save_status(journal_abbr, year, m, "starting", 0, 0)
            generate_dashboard(journal_abbr, year, results, load_status(journal_abbr, year), errors)

            def on_progress(stage, done, total, _m=m):
                save_status(journal_abbr, year, _m, stage, done, total)
                if stage in ("download", "S3", "stylized_dl"):
                    generate_dashboard(journal_abbr, year,
                                       load_all_results(journal_abbr, year),
                                       load_status(journal_abbr, year), errors)

            try:
                result = run_month(year, m, journal_abbr,
                                   on_progress=on_progress, skip_s3=skip_s3)
                results[m] = result
                c = result.get("counts", {})
                ef = c.get("ebsco_failed", 0)
                extra = f"  ({ef} EBSCO failed)" if ef else ""
                print(f"  [{name:10s}] done  ✓  {c.get('stylized',0)} stylized / {c.get('total',0)} total{extra}")
            except Exception as e:
                errors[m] = str(e)
                print(f"  [{name:10s}] ERROR: {e}")
                save_status(journal_abbr, year, m, "error", 0, 0, str(e))

            generate_dashboard(journal_abbr, year,
                               load_all_results(journal_abbr, year),
                               load_status(journal_abbr, year), errors)

        save_status(journal_abbr, year, 0, "complete", 0, 0)
        generate_dashboard(journal_abbr, year,
                           load_all_results(journal_abbr, year),
                           load_status(journal_abbr, year), errors)

        total    = sum(r.get("counts",{}).get("total",0) for r in results.values())
        stylized = sum(r.get("counts",{}).get("stylized",0) for r in results.values())
        grand_total += total
        grand_stylized += stylized
        print(f"\n  {year} done: {total} papers — {stylized} stylized" if total else f"\n  {year}: no papers.")
        if errors:
            print(f"  Errors in months: {sorted(errors)}")
        print(f"  Dashboard → {_dashboard_file(journal_abbr, year)}")

    # Grand summary for multi-year runs
    if len(years) > 1:
        print(f"\n{'='*60}")
        print(f"GRAND TOTAL ({journal_abbr} {years[0]}-{years[-1]})")
        print(f"  {grand_total} papers — {grand_stylized} stylized "
              f"({grand_stylized/grand_total*100:.1f}% rate)" if grand_total else "  No papers.")
        print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}")
