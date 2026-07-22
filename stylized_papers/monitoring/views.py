"""Accessible, dependency-free documents for the corpus monitor."""

from __future__ import annotations

from html import escape
from typing import Literal


PageName = Literal["overview", "papers", "downloads"]

_PAGES = {
    "overview": ("Overview", "Corpus Atlas"),
    "papers": ("Papers", "Paper Explorer"),
    "downloads": ("Downloads", "Download Center"),
}

_NAVIGATION = (
    ("overview", "/", "Overview"),
    ("papers", "/papers", "Papers"),
    ("downloads", "/downloads", "Downloads"),
)

_CSS = r"""
:root {
  --paper: #F6F7F4;
  --ink: #172338;
  --cobalt: #6556C7;
  --cobalt-text: #6556C7;
  --downloaded: #266C73;
  --failure: #B83A3A;
  --pending: #D8903A;
  --pending-text: #8A5C16;
  --muted: #596477;
  --line: #D9DEE7;
  --wash: rgba(255, 255, 255, .52);
  --title: "Iowan Old Style", "Palatino Linotype", Palatino, serif;
  --body: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --mono: "SFMono-Regular", SFMono-Regular, Consolas, monospace;
}
* { box-sizing: border-box; }
html { color-scheme: light; }
body {
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font-family: var(--body);
  line-height: 1.45;
}
body::before {
  background-image: linear-gradient(rgba(23, 35, 56, .025) 1px, transparent 1px);
  background-size: 100% 28px;
  content: "";
  inset: 0;
  pointer-events: none;
  position: fixed;
}
a { color: var(--ink); text-underline-offset: .2em; }
a:hover { color: var(--cobalt-text); }
button, select { font: inherit; }
button:focus-visible, select:focus-visible, a:focus-visible, summary:focus-visible {
  outline: 3px solid var(--cobalt);
  outline-offset: 3px;
}
.skip-link {
  background: var(--ink);
  color: var(--paper);
  left: 12px;
  padding: 8px 12px;
  position: fixed;
  top: -80px;
  z-index: 10;
}
.skip-link:focus { top: 12px; }
.shell {
  margin: 0 auto;
  max-width: 1480px;
  padding: 24px clamp(14px, 3vw, 42px) 48px;
  position: relative;
}
.masthead {
  align-items: end;
  border-bottom: 2px solid var(--ink);
  display: flex;
  gap: 24px;
  justify-content: space-between;
  padding-bottom: 15px;
}
.brand { min-width: 0; }
.mono, .tag, .machine, .doi { font-family: var(--mono); }
.eyebrow {
  color: var(--cobalt-text);
  font-size: 11px;
  letter-spacing: .14em;
  text-transform: uppercase;
}
h1, h2, h3 {
  font-family: var(--body);
  font-weight: 650;
  margin: 0;
}
h1 { font-size: clamp(32px, 5vw, 46px); letter-spacing: -.035em; }
h2 { font-size: clamp(22px, 3vw, 30px); letter-spacing: -.025em; }
h3 { font-size: 17px; }
.paper-title, .journal-title {
  font-family: var(--title);
  font-weight: 500;
  margin: 0;
}
.site-nav { display: flex; flex-wrap: wrap; gap: 4px; }
.site-nav a {
  border: 1px solid transparent;
  font-size: 13px;
  padding: 8px 11px;
  text-decoration: none;
}
.site-nav a[aria-current="page"] {
  border-color: var(--ink);
  box-shadow: 3px 3px 0 var(--cobalt);
}
.page-status {
  border-left: 3px solid var(--cobalt);
  color: var(--muted);
  font-family: var(--mono);
  font-size: 11px;
  margin: 16px 0;
  min-height: 2.1rem;
  padding: 8px 11px;
}
.page-status[data-tone="error"] { border-color: var(--failure); color: var(--failure); }
.page-status[data-tone="pending"] { border-color: var(--pending); }
.page-status[data-tone="success"] { border-color: var(--downloaded); }
.issue-layout {
  display: grid;
  gap: clamp(18px, 3vw, 42px);
  grid-template-columns: minmax(170px, 230px) minmax(0, 1fr);
  margin-top: 20px;
}
.corpus-spine {
  align-self: start;
  border-left: 2px solid var(--ink);
  min-width: 0;
  padding: 2px 0 8px 20px;
  position: sticky;
  top: 18px;
}
.spine-heading { color: var(--muted); font-size: 11px; margin: 0 0 18px; text-transform: uppercase; }
.spine-step { margin: 0 0 20px; position: relative; }
.spine-step::before {
  background: var(--paper);
  border: 2px solid var(--ink);
  content: "";
  height: 9px;
  left: -26px;
  position: absolute;
  top: 5px;
  width: 9px;
}
.spine-step.is-current::before { background: var(--cobalt); border-color: var(--cobalt); }
.spine-step label {
  color: var(--muted);
  display: block;
  font-size: 10px;
  letter-spacing: .1em;
  margin-bottom: 5px;
  text-transform: uppercase;
}
.spine-step select {
  background: transparent;
  border: 0;
  border-bottom: 1px solid var(--ink);
  color: var(--ink);
  max-width: 100%;
  padding: 4px 20px 5px 0;
  width: 100%;
}
.content { min-width: 0; }
.section-head {
  align-items: baseline;
  border-bottom: 1px solid var(--ink);
  display: flex;
  gap: 16px;
  justify-content: space-between;
  margin-bottom: 14px;
  padding-bottom: 9px;
}
.section-note { color: var(--muted); font-size: 11px; }
.tag {
  border: 1px solid currentColor;
  display: inline-block;
  font-size: 10px;
  padding: 4px 7px;
  text-transform: uppercase;
}
.tag.downloaded, .tag.recovered, .good { color: var(--downloaded); }
.tag.terminal_failure, .tag.transient_failure, .bad { color: var(--failure); }
.tag.pending, .tag.stale, .tag.interrupted, .warn { color: var(--pending-text); }
.muted { color: var(--muted); font-size: 12px; }
.warning-box, .instruction {
  border-left: 3px solid var(--pending);
  font-size: 11px;
  margin-top: 12px;
  padding: 10px 12px;
}
.warning-box { border-color: var(--failure); color: var(--failure); }
.paper-list { display: grid; gap: 0; }
.download-list { display: grid; gap: 12px; }
.paper-row { background: transparent; border: 0; border-bottom: 1px solid var(--line); }
.download-row { background: var(--wash); border: 1px solid var(--line); }
.paper-row > summary {
  cursor: pointer;
  display: grid;
  gap: 8px;
  grid-template-columns: minmax(0, 1fr) auto;
  list-style: none;
  min-height: 68px;
  padding: 8px 10px;
}
.paper-row > summary::-webkit-details-marker { display: none; }
.paper-row > summary::after { align-self: center; color: var(--cobalt); content: "+"; font: 20px var(--mono); }
.paper-row[open] > summary::after { content: "−"; }
.paper-title { font-size: clamp(19px, 2.3vw, 27px); line-height: 1.17; }
.paper-row > summary .paper-title {
  font-size: 18px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.paper-summary-line { align-items: center; display: flex; gap: 7px; margin-top: 5px; min-width: 0; }
.paper-summary-line .tag { flex: 0 0 auto; }
.download-meta { align-items: center; display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
.doi { font-size: 10px; overflow-wrap: anywhere; }
.paper-reason { color: var(--muted); flex: 1; font-size: 12px; margin: 0; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.paper-detail { background: var(--wash); border-top: 1px solid var(--line); padding: 14px; }
.paper-metadata { display: grid; gap: 8px 18px; grid-template-columns: repeat(2, minmax(0, 1fr)); margin: 12px 0 0; }
.paper-metadata > div { min-width: 0; }
.paper-metadata dt { color: var(--muted); font-size: 10px; text-transform: uppercase; }
.paper-metadata dd { font: 11px var(--mono); margin: 2px 0 0; overflow-wrap: anywhere; }
.audit-disclosure { border-top: 1px solid var(--line); margin-top: 14px; padding-top: 10px; }
.audit-disclosure > summary { color: var(--cobalt-text); cursor: pointer; font-size: 12px; width: fit-content; }
.audit-body { margin-top: 12px; }
.judge-grid { display: grid; gap: 12px; grid-template-columns: repeat(2, minmax(0, 1fr)); margin-top: 14px; }
.judge { border-left: 2px solid var(--cobalt); padding-left: 12px; }
.judge p, .evidence p { font-size: 12px; margin: 5px 0; }
.evidence-list { display: grid; gap: 8px; margin-top: 10px; }
.evidence { background: var(--paper); border: 1px solid var(--line); padding: 10px; }
.download-row { padding: 15px; }
.download-row header { display: grid; gap: 10px; grid-template-columns: minmax(0, 1fr) auto; }
.ledger-grid { display: grid; gap: 8px 16px; grid-template-columns: repeat(3, minmax(0, 1fr)); margin-top: 12px; }
.ledger-field span { color: var(--muted); display: block; font-size: 9px; text-transform: uppercase; }
.ledger-field b { font: 11px var(--mono); overflow-wrap: anywhere; }
.machine { overflow-wrap:anywhere; }
.empty { border-top: 1px solid var(--line); color: var(--muted); padding: 18px 0; }
.atlas { margin-top: 2px; }
.atlas-head {
  align-items: end;
  border-bottom: 1px solid var(--ink);
  display: flex;
  gap: 18px;
  justify-content: space-between;
  padding: 4px 0 11px;
}
.atlas-head .eyebrow { margin: 0 0 3px; }
.atlas-headline {
  align-items: end;
  display: flex;
  gap: clamp(18px, 4vw, 52px);
  justify-content: space-between;
  padding: 17px 0 18px;
}
.atlas-count-line { align-items: baseline; display: flex; gap: 10px; margin: 0; }
.atlas-total {
  font: 650 clamp(28px, 4vw, 42px) var(--body);
  font-variant-numeric: tabular-nums;
  letter-spacing: -.04em;
}
.atlas-count-label { color: var(--muted); font-size: 13px; }
.atlas-coverage-line { display: flex; flex-wrap: wrap; gap: 8px 24px; margin: 0; }
.atlas-coverage-line span { color: var(--muted); font-size: 12px; }
.atlas-coverage-line b { color: var(--ink); font: 600 13px var(--mono); }
.coverage-scroll { overflow-x: auto; }
.coverage-table {
  border-bottom: 1px solid var(--ink);
  border-collapse: collapse;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  min-width: 880px;
  width: 100%;
}
.coverage-table caption {
  color: var(--muted);
  font-size: 10px;
  letter-spacing: .08em;
  padding: 7px 0;
  text-align: left;
  text-transform: uppercase;
}
.coverage-table th, .coverage-table td {
  border-top: 1px solid var(--line);
  padding: 10px 12px;
  text-align: right;
  vertical-align: middle;
  white-space: nowrap;
}
.coverage-table thead th {
  color: var(--muted);
  font-size: 10px;
  font-weight: 650;
  letter-spacing: .045em;
  text-transform: uppercase;
}
.coverage-table th:first-child {
  left: 0;
  padding-left: 8px;
  position: sticky;
  text-align: left;
  z-index: 1;
}
.coverage-table thead th:first-child { background: var(--paper); z-index: 2; }
.coverage-table tbody th { background: var(--paper); border-left: 3px solid transparent; }
.coverage-table .journal-title { font-size: 15px; text-decoration-thickness: 1px; }
.coverage-table .aggregate-row th,
.coverage-table .aggregate-row td {
  background: rgba(101, 86, 199, .055);
  border-top: 2px solid var(--cobalt);
  font-weight: 650;
}
.coverage-table .aggregate-row th { border-left-color: var(--cobalt); font-family: var(--body); }
#configured-empty { line-height: 1.5; margin: 8px 0 0; min-height: 1.1rem; }
.coverage-gaps {
  align-items: baseline;
  border-bottom: 1px solid var(--line);
  display: grid;
  gap: 10px 22px;
  grid-template-columns: minmax(140px, .22fr) minmax(0, 1fr);
  padding: 13px 0;
}
.coverage-gaps h3 { font-size: 13px; letter-spacing: .01em; }
.gap-items { align-items: baseline; display: flex; flex-wrap: wrap; gap: 6px 18px; }
.gap-item { color: var(--muted); font-size: 12px; }
.gap-item b { color: var(--ink); font: 600 12px var(--mono); }
.run-toolbar {
  background: var(--wash);
  border: 1px solid var(--ink);
  border-left: 6px solid var(--cobalt);
  box-shadow: 7px 7px 0 rgba(101, 86, 199, .12);
  margin: 18px 7px 30px 0;
  padding: 15px 18px 13px;
}
.run-toolbar-head {
  align-items: center;
  border-bottom: 1px solid var(--line);
  display: flex;
  gap: 16px;
  justify-content: space-between;
  padding-bottom: 10px;
}
.run-toolbar-head h2 { font-size: 14px; letter-spacing: .01em; }
.telemetry-state {
  color: var(--muted);
  font: 650 10px var(--mono);
  letter-spacing: .08em;
  text-transform: uppercase;
}
.telemetry-state[data-tone="running"] { color: var(--downloaded); }
.telemetry-state[data-tone="waiting"] { color: var(--pending-text); }
.telemetry-state[data-tone="error"] { color: var(--failure); }
.run-toolbar-grid {
  display: grid;
  gap: 22px;
  grid-template-columns: minmax(0, 1.35fr) minmax(360px, 1fr);
  padding: 15px 0 10px;
}
.run-context { border-right: 1px solid var(--line); min-width: 0; padding-right: 22px; }
.run-context-line { align-items: baseline; display: flex; flex-wrap: wrap; gap: 7px 10px; }
.run-journal { color: var(--cobalt-text); font: 700 13px var(--mono); letter-spacing: .08em; }
.run-period { font: 500 clamp(24px, 3vw, 35px) var(--title); letter-spacing: -.025em; }
.run-stage { color: var(--muted); font-size: 12px; text-transform: capitalize; }
.run-progress-copy {
  align-items: baseline;
  display: flex;
  gap: 12px;
  justify-content: space-between;
  margin-top: 13px;
}
.run-progress-copy strong { font: 650 14px var(--mono); }
.run-progress-copy span { color: var(--muted); font-size: 11px; }
progress {
  appearance: none;
  background: transparent;
  border: 0;
  display: block;
  height: 8px;
  margin-top: 7px;
  width: 100%;
}
progress::-webkit-progress-bar { background: var(--line); }
progress::-webkit-progress-value { background: var(--cobalt); }
progress::-moz-progress-bar { background: var(--cobalt); }
.quota-panel { min-width: 0; }
.quota-head { align-items: baseline; display: flex; gap: 10px; justify-content: space-between; }
.quota-head h3 { font-size: 13px; }
.quota-lanes { display: grid; gap: 12px; margin-top: 11px; }
.quota-window { display: grid; gap: 3px 10px; grid-template-columns: 32px minmax(0, 1fr) auto; }
.quota-label { color: var(--cobalt-text); font: 700 11px var(--mono); }
.quota-value { font: 650 12px var(--mono); }
.quota-reset { color: var(--muted); font: 10px var(--mono); white-space: nowrap; }
.quota-meter { grid-column: 2 / -1; height: 6px; margin-top: 2px; }
.quota-meter::-webkit-progress-value { background: var(--downloaded); }
.quota-meter::-moz-progress-bar { background: var(--downloaded); }
.quota-updated { color: var(--muted); display: block; font: 9px var(--mono); margin-top: 10px; text-align: right; }
.system-details { border-top: 1px solid var(--line); min-width: 0; padding-top: 8px; }
.system-details summary {
  color: var(--cobalt-text);
  cursor: pointer;
  font-size: 11px;
  margin-top: 2px;
  width: fit-content;
}
.activity-detail-grid { display: grid; gap: 10px; margin-top: 11px; }
.activity-entry { border-left: 2px solid var(--line); min-width: 0; padding-left: 11px; }
.activity-entry h4 { font: 650 12px var(--body); margin: 0 0 5px; }
.activity-fields { display: flex; flex-wrap: wrap; gap: 5px 16px; }
.activity-field { color: var(--muted); font: 10px var(--mono); margin: 0; overflow-wrap: anywhere; }
.claude1-details { border-top: 1px solid var(--line); margin-top: 7px; padding-top: 7px; }
.claude1-details strong { font-size: 10px; }
.atlas > .warning-box { margin-bottom: 4px; }
@media (max-width: 850px) {
  .masthead { align-items: start; flex-direction: column; }
  .issue-layout { grid-template-columns: 1fr; }
  .corpus-spine {
    border-left: 0;
    border-top: 2px solid var(--ink);
    display: grid;
    gap: 12px;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    padding: 15px 0 0;
    position: static;
  }
  .spine-heading { grid-column: 1 / -1; margin: 0; }
  .spine-step { margin: 0; }
  .spine-step::before { display: none; }
  .judge-grid { grid-template-columns: 1fr; }
  .ledger-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .atlas-headline { align-items: start; flex-direction: column; gap: 8px; }
  .coverage-gaps { grid-template-columns: 1fr; }
  .run-toolbar-grid { grid-template-columns: 1fr; }
  .run-context { border-bottom: 1px solid var(--line); border-right: 0; padding: 0 0 16px; }
  .quota-lanes { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 520px) {
  .shell { padding-inline: 12px; }
  .corpus-spine { grid-template-columns: 1fr; }
  .ledger-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .download-row header { grid-template-columns: 1fr; }
  .paper-row > summary .paper-title, .paper-reason {
    display: -webkit-box;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: normal;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 2;
  }
  .paper-metadata { grid-template-columns: 1fr; }
  .run-toolbar { box-shadow: 4px 4px 0 rgba(101, 86, 199, .12); padding-inline: 13px; }
  .run-toolbar-head { align-items: start; flex-direction: column; gap: 5px; }
  .run-progress-copy { align-items: start; flex-direction: column; gap: 2px; }
  .quota-lanes { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; scroll-behavior: auto !important; transition: none !important; }
}
"""

_OVERVIEW_BODY = r"""
<div class="page-status" id="overview-status" role="status" aria-live="polite">正在载入 corpus atlas…</div>
<section id="run-toolbar" class="run-toolbar" aria-labelledby="activity-heading">
  <header class="run-toolbar-head">
    <div><p class="eyebrow">Live research operation</p><h2 id="activity-heading">Current classification</h2></div>
    <span id="activity-state" class="telemetry-state" aria-live="polite" aria-atomic="true">Loading</span>
  </header>
  <div class="run-toolbar-grid">
    <section id="activity-summary" class="run-context" aria-label="Current classification task">
      <div class="run-context-line"><span id="run-journal" class="run-journal">—</span><time id="run-period" class="run-period">—</time><span id="run-stage" class="run-stage">classification</span></div>
      <div class="run-progress-copy"><strong id="run-progress-value">— / — papers</strong><span>Checkpointed issue progress</span></div>
      <progress id="run-progress" max="1" aria-label="Current classification progress"></progress>
    </section>
    <section class="quota-panel" aria-labelledby="quota-heading">
      <header class="quota-head"><h3 id="quota-heading">Claude1 quota</h3><span id="quota-state" class="telemetry-state">Loading</span></header>
      <div class="quota-lanes">
        <div class="quota-window"><span class="quota-label">5h</span><strong id="quota-five-hour-value" class="quota-value">— remaining</strong><time id="quota-five-hour-reset" class="quota-reset">Reset —</time><progress id="quota-five-hour-meter" class="quota-meter" max="100" aria-label="Claude1 five-hour quota remaining"></progress></div>
        <div class="quota-window"><span class="quota-label">7d</span><strong id="quota-seven-day-value" class="quota-value">— remaining</strong><time id="quota-seven-day-reset" class="quota-reset">Reset —</time><progress id="quota-seven-day-meter" class="quota-meter" max="100" aria-label="Claude1 seven-day quota remaining"></progress></div>
      </div>
      <time id="quota-updated" class="quota-updated">Last telemetry · —</time>
    </section>
  </div>
  <details class="system-details"><summary>System details</summary><div id="activity-details"></div></details>
</section>
<section class="atlas" aria-labelledby="atlas-heading">
  <header class="atlas-head">
    <div><p class="eyebrow">Global research corpus</p><h2 id="atlas-heading">Corpus atlas</h2></div>
    <span class="section-note" id="atlas-updated">—</span>
  </header>
  <div class="atlas-headline" id="atlas-headline"></div>
  <div class="coverage-scroll">
    <table class="coverage-table">
      <caption>Cross-journal corpus coverage</caption>
      <thead><tr>
        <th scope="col">Journal</th><th scope="col">Papers</th>
        <th scope="col">Full text</th><th scope="col">Classified</th>
        <th scope="col">Core</th><th scope="col">Hybrid</th>
        <th scope="col">Stylized (legacy)</th><th scope="col">Uncertain</th>
      </tr></thead>
      <tbody id="coverage-body"></tbody>
    </table>
  </div>
  <p class="section-note" id="configured-empty"></p>
  <section class="coverage-gaps" aria-labelledby="gaps-heading">
    <h3 id="gaps-heading">Coverage gaps</h3><div id="gap-summary"></div>
  </section>
  <aside id="overview-warnings" class="warning-box" aria-live="polite" hidden></aside>
</section>
"""

_PAPERS_BODY = r"""
<div class="page-status" id="papers-status" role="status" aria-live="polite">正在载入可用期刊…</div>
<div class="issue-layout">
  <aside class="corpus-spine" aria-label="Journal, year, and month selection">
    <p class="spine-heading">Corpus spine</p>
    <div class="spine-step is-current"><label for="papers-journal">Journal</label><select id="papers-journal" name="journal"><option value="">载入中…</option></select></div>
    <div class="spine-step"><label for="papers-year">Year</label><select id="papers-year" name="year"><option value="">—</option></select></div>
    <div class="spine-step"><label for="papers-month">Month</label><select id="papers-month" name="month"><option value="">—</option></select></div>
  </aside>
  <section class="content" aria-labelledby="papers-heading">
    <div class="section-head"><div><h2 id="papers-heading">Selected issue</h2><p class="journal-title" id="papers-issue-title">—</p></div><span class="section-note" id="papers-period">—</span></div>
    <p class="section-note" id="papers-issue-summary">请选择 Journal → Year → Month</p>
    <div id="papers-results" class="paper-list"><div class="empty">请选择 Journal → Year → Month</div></div>
  </section>
</div>
"""

_DOWNLOADS_BODY = r"""
<div class="page-status" id="downloads-status" role="status" aria-live="polite">正在载入下载账本…</div>
<div class="issue-layout">
  <aside class="corpus-spine" aria-label="Download filters">
    <p class="spine-heading">Corpus spine</p>
    <div class="spine-step is-current"><label for="downloads-journal">Journal</label><select id="downloads-journal" name="journal"><option value="">载入中…</option></select></div>
    <div class="spine-step"><label for="downloads-year">Year</label><select id="downloads-year" name="year"><option value="">全部年份</option></select></div>
    <div class="spine-step"><label for="downloads-month">Month</label><select id="downloads-month" name="month"><option value="">全部月份</option></select></div>
    <div class="spine-step"><label for="downloads-state">State</label><select id="downloads-state" name="state"><option value="unresolved" selected>Unresolved</option><option value="terminal_failure">Terminal</option><option value="transient_failure">Transient</option><option value="recovered">Recovered</option><option value="downloaded">Downloaded</option><option value="pending">Pending</option><option value="">All ledger rows</option></select></div>
  </aside>
  <section class="content" aria-labelledby="downloads-heading">
    <div class="section-head"><h2 id="downloads-heading">Download ledger</h2><span class="section-note" id="downloads-period">all periods</span></div>
    <div class="instruction" id="pending-instruction" hidden>待下载需要先选择具体年月；未选择时不会枚举整个 corpus。</div>
    <div id="downloads-results" class="download-list"><div class="empty">正在载入 unresolved failures…</div></div>
  </section>
</div>
"""


_DISPLAY_TITLE_SCRIPT = r"""
// contract:displayTitle:start
const TITLE_ENTITIES=Object.freeze({amp:"&",lt:"<",gt:">",quot:'"',apos:"'",nbsp:" "});
function displayTitle(value,fallback='Untitled'){
  const source=value===null||value===undefined?'':String(value);
  const unformatted=source.replace(/<\/?(?:i|scp|sup|sub)\s*>/gi,'');
  const decoded=unformatted.replace(/&(?:#(\d+)|#x([0-9a-f]+)|([a-z]+));/gi,(entity,decimal,hex,name)=>{
    if(name){const key=name.toLowerCase();return Object.prototype.hasOwnProperty.call(TITLE_ENTITIES,key)?TITLE_ENTITIES[key]:entity}
    const codePoint=Number.parseInt(decimal||hex,decimal?10:16);
    return Number.isInteger(codePoint)&&codePoint>=0&&codePoint<=0x10ffff&&!(codePoint>=0xd800&&codePoint<=0xdfff)?String.fromCodePoint(codePoint):entity;
  });
  const plain=decoded.replace(/\s+/g,' ').trim();
  return plain||fallback;
}
// contract:displayTitle:end
"""


_OVERVIEW_SCRIPT = r"""
const $=id=>document.getElementById(id);
function element(tag,className,text){const item=document.createElement(tag);if(className)item.className=className;if(text!==undefined)item.textContent=String(text);return item}
function latestGeneration(){let current=0;return{next(){current+=1;return current},isCurrent(generation){return generation===current}}}
const overviewGate=latestGeneration();
let hasRenderedOverview=false,hasRenderedActivity=false;
function setOverviewStatus(message,tone=''){const status=$('overview-status');status.textContent=message;status.dataset.tone=tone}
// contract:formatCount:start
function formatCount(value){return Number.isInteger(value)?new Intl.NumberFormat('en-US').format(value):'—'}
// contract:formatCount:end
// contract:activityProjection:start
function applyActivityProjection(payload,journals,view){if(payload.activity_state==='ready'){view.render(payload,journals);view.markState('');return'rendered'}if(view.hasRendered()){view.markState('stale');return'preserved'}view.renderUnavailable();view.markState('unavailable');return'unavailable'}
// contract:activityProjection:end
// contract:shouldRenderAggregate:start
function shouldRenderAggregate(papers){return Number.isInteger(papers)}
// contract:shouldRenderAggregate:end
// contract:overviewFailureMessage:start
function overviewFailureMessage(hasRenderedOverview){return hasRenderedOverview?'Corpus atlas refresh failed · showing the last successful snapshot.':'Corpus atlas unavailable · refresh failed.'}
// contract:overviewFailureMessage:end
function ratio(value,total){return Number.isInteger(value)&&Number.isInteger(total)&&total>0?`${(value/total*100).toFixed(1)}%`:'—'}
function coverageCell(value,total=null){const text=total===null?formatCount(value):`${formatCount(value)} · ${ratio(value,total)}`;return element('td','mono',text)}
function strictCoverageCell(value,total,summaryState){return value===null&&summaryState==='computing'?element('td','mono','calculating'):coverageCell(value,total)}
function metricValue(value,summaryState,strict=false){return strict&&value===null&&summaryState==='computing'?'calculating':formatCount(value)}
function sameOriginHref(path,params={}){const url=new URL(path,window.location.origin);if(url.origin!==window.location.origin)return'/';Object.entries(params).forEach(([key,value])=>{if(value!==null&&value!==undefined)url.searchParams.set(key,String(value))});return url.pathname+url.search}
function journalName(journal){if(typeof journal?.name==='string'&&journal.name.trim())return journal.name.trim();if(typeof journal?.key==='string'&&journal.key.trim())return journal.key.trim().toUpperCase();return'Unnamed journal'}
function labelsOf(source){return source&&typeof source==='object'&&!Array.isArray(source)?source:{}}
function coverageStatement(label,value,total,summaryState,strict=false){const item=element('span');item.append(document.createTextNode(label+' '),element('b','',strict&&value===null&&summaryState==='computing'?'calculating':`${formatCount(value)} · ${ratio(value,total)}`));return item}
function renderHeadline(aggregate,summaryState){
  const target=$('atlas-headline'),countLine=element('p','atlas-count-line'),coverageLine=element('p','atlas-coverage-line');
  countLine.append(element('strong','atlas-total',metricValue(aggregate.papers,summaryState)),element('span','atlas-count-label','canonical research papers'));
  coverageLine.append(coverageStatement('Full text',aggregate.full_text,aggregate.papers,summaryState,true),coverageStatement('Classified',aggregate.classified,aggregate.papers,summaryState));
  target.replaceChildren(countLine,coverageLine);
}
function renderCoverageRow(journal,summaryState,isAggregate=false){
  const row=document.createElement('tr'),heading=document.createElement('th'),labels=labelsOf(journal.labels);heading.scope='row';
  if(isAggregate){row.className='aggregate-row';heading.textContent='All journals'}else{const link=element('a','journal-title',journalName(journal));link.href=sameOriginHref('/papers',{journal:journal.key});heading.append(link)}
  row.append(heading,coverageCell(journal.papers),strictCoverageCell(journal.full_text,journal.papers,summaryState),coverageCell(journal.classified,journal.papers),coverageCell(labels.stylized_core),coverageCell(labels.hybrid),coverageCell(labels.legacy_stylized),coverageCell(labels.uncertain));
  return row;
}
function renderCoverage(payload){
  const summaryState=payload.summary_state,journals=Array.isArray(payload.journals)?payload.journals.filter(journal=>journal&&typeof journal==='object'):[],visible=journals.filter(journal=>Number.isInteger(journal.papers)&&journal.papers>0),zero=journals.filter(journal=>journal.papers===0),unavailable=journals.filter(journal=>!Number.isInteger(journal.papers));
  const body=$('coverage-body');body.replaceChildren(...visible.map(journal=>renderCoverageRow(journal,summaryState)));
  const aggregate=payload.aggregate&&typeof payload.aggregate==='object'?payload.aggregate:{};if(shouldRenderAggregate(aggregate.papers))body.append(renderCoverageRow(aggregate,summaryState,true));
  const notes=[];if(zero.length)notes.push('Configured, no corpus yet · '+zero.map(journalName).join(', '));if(unavailable.length)notes.push('Coverage unavailable · '+unavailable.map(journalName).join(', '));$('configured-empty').textContent=notes.join(' · ');
  return visible;
}
function appendGap(items,label,value,summaryState,{strict=false,href=null}={}){const item=element('span','gap-item'),count=element('b','',metricValue(value,summaryState,strict));if(href){const link=element('a');link.href=href;link.append(count,document.createTextNode(' '+label));item.append(link)}else item.append(count,document.createTextNode(' '+label));items.append(item)}
function renderGaps(aggregate,visible,summaryState){
  const target=$('gap-summary'),items=element('div','gap-items'),missing=Number.isInteger(aggregate.papers)&&Number.isInteger(aggregate.full_text)?aggregate.papers-aggregate.full_text:null,onlyJournal=visible.length===1?visible[0]:null,unresolvedHref=onlyJournal?sameOriginHref('/downloads',{journal:onlyJournal.key,state:'unresolved'}):sameOriginHref('/downloads');
  appendGap(items,'missing full text',missing,summaryState,{strict:true});appendGap(items,'pending classification',aggregate.pending,summaryState);appendGap(items,'unresolved downloads',aggregate.download_unresolved,summaryState,{strict:true,href:unresolvedHref});target.replaceChildren(items);
}
// contract:quotaProjection:start
function quotaProjection(window){
  if(!window||typeof window!=='object')return null;
  if(typeof window.remaining_percent!=='number')return null;
  const remaining=window.remaining_percent;
  if(!Number.isFinite(remaining)||remaining<0||remaining>100)return null;
  const resetsAt=typeof window.resets_at==='string'&&window.resets_at?window.resets_at:null;
  return{remaining,label:`${remaining.toFixed(1)}% remaining`,resetsAt};
}
// contract:quotaProjection:end
function telemetryTime(value){if(typeof value!=='string'||!value)return'—';const parsed=new Date(value);return Number.isNaN(parsed.getTime())?'—':new Intl.DateTimeFormat(undefined,{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}).format(parsed)}
function renderQuotaWindow(window,valueId,meterId,resetId){
  const projected=quotaProjection(window),value=$(valueId),meter=$(meterId),reset=$(resetId);
  if(projected){value.textContent=projected.label;meter.value=projected.remaining;meter.setAttribute('aria-valuetext',projected.label+(projected.resetsAt?`; resets ${telemetryTime(projected.resetsAt)}`:''));reset.textContent='Reset '+telemetryTime(projected.resetsAt);if(projected.resetsAt)reset.dateTime=projected.resetsAt;else reset.removeAttribute('datetime');return}
  value.textContent='— remaining';meter.removeAttribute('value');meter.setAttribute('aria-valuetext','Quota temporarily unavailable');reset.textContent='Reset —';reset.removeAttribute('datetime');
}
function renderQuota(payload){
  const quota=payload&&typeof payload==='object'?payload:{},windows=quota.windows&&typeof quota.windows==='object'?quota.windows:{},state=typeof quota.state==='string'?quota.state:'unavailable',labels={ready:'Live',loading:'Loading',stale:'Stale',unavailable:'Unavailable'},tones={ready:'running',loading:'waiting',stale:'waiting',unavailable:'error'},status=$('quota-state');status.textContent=labels[state]||'Unavailable';status.dataset.tone=tones[state]||'error';
  renderQuotaWindow(windows.five_hour,'quota-five-hour-value','quota-five-hour-meter','quota-five-hour-reset');renderQuotaWindow(windows.seven_day,'quota-seven-day-value','quota-seven-day-meter','quota-seven-day-reset');
  const updated=typeof quota.last_success_at==='string'?quota.last_success_at:quota.last_attempt_at;$('quota-updated').textContent='Last telemetry · '+telemetryTime(updated);if(updated)$('quota-updated').dateTime=updated;else $('quota-updated').removeAttribute('datetime');
}
function activityValue(value){if(value===null||value===undefined||value==='')return'—';if(value&&typeof value==='object'){try{return JSON.stringify(value)}catch(_error){return'—'}}return String(value)}
function activityField(label,value){return element('p','activity-field',label+' · '+activityValue(value))}
function renderActivity(payload,journals){
  const activity=Array.isArray(payload.activity)?payload.activity.filter(item=>item&&typeof item==='object'):[],details=$('activity-details'),names=new Map(journals.filter(journal=>journal&&typeof journal.key==='string').map(journal=>[journal.key,journalName(journal)]));details.replaceChildren();
  if(!activity.length){$('run-journal').textContent='—';$('run-period').textContent='No active classification';$('run-period').removeAttribute('datetime');$('run-stage').textContent='waiting for activity';$('run-progress-value').textContent='— / — papers';$('run-progress').removeAttribute('value');$('run-progress').max=1;const status=$('activity-state');status.textContent='No activity';status.dataset.tone='waiting';details.append(element('p','section-note','No journal or Claude1 telemetry is available.'));return}
  const latest=activity[0],journalCode=typeof latest.journal==='string'?latest.journal.toUpperCase():'—',period=Number.isInteger(latest.year)&&Number.isInteger(latest.month)?`${latest.year}-${String(latest.month).padStart(2,'0')}`:'—',stage=typeof latest.stage==='string'?latest.stage:'activity',primary=latest.accounts&&typeof latest.accounts.primary==='object'?latest.accounts.primary:{},hasProgress=Number.isInteger(latest.done)&&Number.isInteger(latest.total)&&latest.total>0,status=$('activity-state');
  $('run-journal').textContent=journalCode;$('run-period').textContent=period;if(period!=='—')$('run-period').dateTime=period;else $('run-period').removeAttribute('datetime');$('run-stage').textContent=stage;$('run-progress-value').textContent=hasProgress?`${formatCount(latest.done)} / ${formatCount(latest.total)} papers`:'— / — papers';$('run-progress').max=hasProgress?latest.total:1;if(hasProgress)$('run-progress').value=latest.done;else $('run-progress').removeAttribute('value');
  if(latest.state==='running'||primary.state==='in_use'){status.textContent='Running · Claude1';status.dataset.tone='running'}else if(primary.state==='quota'){status.textContent='Waiting for quota';status.dataset.tone='waiting'}else if(latest.reported_state==='permanent_error'){status.textContent='Stopped';status.dataset.tone='error'}else{status.textContent='Last reported';status.dataset.tone='waiting'}
  const grid=element('div','activity-detail-grid');activity.forEach(item=>{const entry=element('section','activity-entry'),name=names.get(item.journal)||(typeof item.journal==='string'?item.journal.toUpperCase():'Unknown journal'),fields=element('div','activity-fields'),itemPeriod=Number.isInteger(item.year)&&Number.isInteger(item.month)?`${item.year}-${String(item.month).padStart(2,'0')}`:'—';entry.append(element('h4','',name+' · '+activityValue(item.stage)));fields.append(activityField('state',item.state),activityField('reported state',item.reported_state),activityField('progress',Number.isInteger(item.done)&&Number.isInteger(item.total)?`${formatCount(item.done)} / ${formatCount(item.total)}`:'—'),activityField('period',itemPeriod),activityField('reported at',item.reported_at));entry.append(fields);const claude1=item.accounts&&typeof item.accounts.primary==='object'?item.accounts.primary:null;if(claude1){const box=element('div','claude1-details'),accountFields=element('div','activity-fields');box.append(element('strong','','Claude1'));Object.entries(claude1).forEach(([label,value])=>accountFields.append(activityField(label,value)));box.append(accountFields);entry.append(box)}grid.append(entry)});details.append(grid);
}
const activityView={hasRendered:()=>hasRenderedActivity,render:(payload,journals)=>{renderActivity(payload,journals);hasRenderedActivity=true},renderUnavailable:()=>{renderActivity({activity:[]},[]);$('activity-details').replaceChildren(element('p','section-note','No reliable activity projection is available.'))},markState:state=>{if(state==='stale'){const status=$('activity-state');status.textContent='Telemetry stale';status.dataset.tone='waiting'}else if(state==='unavailable'){const status=$('activity-state');status.textContent='Telemetry unavailable';status.dataset.tone='error'}}};
function renderWarnings(payload){const warnings=Array.isArray(payload.data_warnings)?payload.data_warnings.filter(warning=>typeof warning==='string'):[],target=$('overview-warnings');target.replaceChildren(...warnings.map(warning=>element('div','',warning)));target.hidden=!warnings.length}
function renderOverview(payload){
  const source=payload&&typeof payload==='object'?payload:{},aggregate=source.aggregate&&typeof source.aggregate==='object'?source.aggregate:{},summaryState=typeof source.summary_state==='string'?source.summary_state:'unknown',journals=Array.isArray(source.journals)?source.journals:[];$('atlas-updated').textContent=typeof source.generated_at==='string'&&source.generated_at?'Last updated · '+source.generated_at:'Last updated · —';renderQuota(source.quota);renderHeadline(aggregate,summaryState);const visible=renderCoverage(source);renderGaps(aggregate,visible,summaryState);applyActivityProjection(source,journals,activityView);renderWarnings(source);
  const warningCount=Array.isArray(source.data_warnings)?source.data_warnings.filter(warning=>typeof warning==='string').length:0;if(summaryState==='ready')setOverviewStatus(`Corpus snapshot ready · ${formatCount(warningCount)} data warnings`,warningCount?'pending':'success');else if(summaryState==='computing')setOverviewStatus('Computing strict full-text coverage…','pending');else if(summaryState==='stale')setOverviewStatus('Showing the last complete corpus snapshot while coverage refreshes.','pending');else setOverviewStatus('Corpus snapshot state is unavailable.','error');
}
async function refreshOverview(){
  const overviewGeneration=overviewGate.next();
  try{const response=await fetch('/api/overview',{cache:'no-store'});if(!overviewGate.isCurrent(overviewGeneration))return;if(!response.ok)throw new Error(String(response.status));const payload=await response.json();if(!overviewGate.isCurrent(overviewGeneration))return;renderOverview(payload);hasRenderedOverview=true}catch(error){if(!overviewGate.isCurrent(overviewGeneration))return;setOverviewStatus(overviewFailureMessage(hasRenderedOverview),'error')}
}
refreshOverview();
setInterval(refreshOverview, 5000);
"""

_PAPERS_SCRIPT = _DISPLAY_TITLE_SCRIPT + r"""
const $=id=>document.getElementById(id);
const controls={journal:$('papers-journal'),year:$('papers-year'),month:$('papers-month')};
let catalog={journals:[]},catalogWarnings=[];
function element(tag,className,text){const item=document.createElement(tag);if(className)item.className=className;if(text!==undefined)item.textContent=String(text);return item}
// contract:latestGeneration:start
function latestGeneration(){let current=0;return{next(){current+=1;return current},isCurrent(generation){return generation===current}}}
// contract:latestGeneration:end
// contract:preferredJournalKey:start
function preferredJournalKey(journals,requested){const explicit=journals.find(journal=>journal.key===requested);if(explicit)return explicit.key;return(journals.find(journal=>Number(journal.canonical_papers)>0)||journals[0])?.key||''}
// contract:preferredJournalKey:end
const catalogGate=latestGeneration();
const papersGate=latestGeneration();
function option(value,label){const item=document.createElement('option');item.value=String(value);item.textContent=String(label);return item}
function setStatus(message,tone=''){const status=$('papers-status');status.textContent=message;status.dataset.tone=tone}
function appendDataWarnings(target,payload){const selected=Array.isArray(payload.data_warnings)?payload.data_warnings:[],warnings=[...new Set([...catalogWarnings,...selected])];warnings.forEach(warning=>target.append(element('div','warning-box',warning)));return warnings.length}
function selectedJournal(){return catalog.journals.find(item=>item.key===controls.journal.value)}
function selectedYear(){const journal=selectedJournal();return journal?.years?.find(item=>String(item.year)===controls.year.value)}
function replaceOptions(select,items,value){select.replaceChildren(...items);if(value!==null&&items.some(item=>item.value===String(value)))select.value=String(value)}
function fillYears(requested=null){const years=selectedJournal()?.years||[];replaceOptions(controls.year,years.map(item=>option(item.year,item.year)),requested);if(!controls.year.value&&years.length)controls.year.value=String(years.at(-1).year);fillMonths()}
function fillMonths(requested=null){const months=selectedYear()?.months||[];replaceOptions(controls.month,months.map(item=>option(item.month,String(item.month).padStart(2,'0'))),requested);if(!controls.month.value&&months.length)controls.month.value=String(months.at(-1).month)}
function currentSelection(){const journal=controls.journal.value,year=controls.year.value,month=controls.month.value;return journal&&year&&month?{journal,year,month}:null}
function selectionQuery(selection,id=null){const query=new URLSearchParams(selection);if(id)query.set('id',id);return query.toString()}
function updateURL(){const journal=controls.journal.value,year=controls.year.value,month=controls.month.value,values={};if(journal)values.journal=journal;if(year)values.year=year;if(month)values.month=month;const query=new URLSearchParams(values).toString();history.replaceState({},'',query?`/papers?${query}`:'/papers');$('papers-period').textContent=journal&&year&&month?`${journal.toUpperCase()} · ${year}-${String(month).padStart(2,'0')}`:(journal?`${journal.toUpperCase()} · partial scope`:'—')}
function safePdfUrl(value){if(typeof value!=='string')return null;try{const url=new URL(value,window.location.origin);return url.origin===window.location.origin&&url.pathname==='/pdf'?url.pathname+url.search:null}catch(_error){return null}}
function downloadLabel(state){const labels={downloaded:'已下载',terminal_failure:'下载失败',transient_failure:'下载失败',pending:'待下载',recovered:'已恢复'};return labels[state]||state||'待下载'}
function badge(state){return element('span',`tag ${state||'pending'}`,downloadLabel(state))}
// contract:issueCounts:start
function issueCounts(rows){
  const values=Array.isArray(rows)?rows:[],counts={papers:values.length,stylized_core:0,hybrid:0,legacy_stylized:0,not_stylized:0,uncertain:0,pending:0,pdfs:0};
  values.forEach(row=>{
    const classification=row&&typeof row.classification==='object'&&row.classification!==null?row.classification:{},label=classification.label;
    if(classification.state!=='classified')counts.pending+=1;
    else if(label==='stylized')counts.legacy_stylized+=1;
    else if(label==='stylized_core')counts.stylized_core+=1;
    else if(label==='hybrid')counts.hybrid+=1;
    else if(label==='not_stylized')counts.not_stylized+=1;
    else if(label==='uncertain')counts.uncertain+=1;
    if(['downloaded','recovered'].includes(row?.download?.state))counts.pdfs+=1;
  });
  return counts;
}
// contract:issueCounts:end
function selectedJournalName(){const journal=selectedJournal();return typeof journal?.name==='string'&&journal.name.trim()?journal.name.trim():(typeof journal?.key==='string'?journal.key.toUpperCase():'—')}
function issueTitle(selection){return`${selectedJournalName()} · ${selection.year}-${String(selection.month).padStart(2,'0')}`}
function resetIssueHeader(message='请选择完整的 Journal → Year → Month'){$('papers-issue-title').textContent='—';$('papers-issue-summary').textContent=message}
function showIssueLoading(selection){$('papers-issue-title').textContent=issueTitle(selection);$('papers-issue-summary').textContent='正在载入本期构成…'}
function renderIssueSummary(rows,selection){
  const counts=issueCounts(rows),parts=[`${counts.papers} papers`,`${counts.pdfs} PDFs`],labels=[['stylized_core','core'],['hybrid','hybrid'],['legacy_stylized','stylized (legacy)'],['not_stylized','not stylized'],['uncertain','uncertain'],['pending','pending']];
  labels.forEach(([key,label])=>{if(counts[key]>0)parts.push(`${counts[key]} ${label}`)});$('papers-issue-title').textContent=issueTitle(selection);$('papers-issue-summary').textContent=parts.join(' · ');
}
function addMetadata(parent,label,value){if(value===null||value===undefined||value==='')return;const line=element('p','machine');line.append(element('strong','',label+' · '),document.createTextNode(String(value)));parent.append(line)}
function metadataField(parent,label,value){const item=element('div'),term=element('dt','',label),description=element('dd','',value===null||value===undefined||value===''?'—':value);item.append(term,description);parent.append(item);return description}
function renderEvidence(title,spans,pdfUrl){const section=element('section','evidence-section'),heading=element('h3','',title),list=element('div','evidence-list');section.append(heading,list);const values=Array.isArray(spans)?spans:[];if(!values.length){list.append(element('p','muted','无'));return section}values.forEach(span=>{const item=element('article','evidence'),meta=element('div','machine',[span.kind,span.heading].filter(Boolean).join(' · ')||'evidence');item.append(meta);if(span.text)item.append(element('p','',span.text));const page=Number(span.page);if(Number.isInteger(page)&&page>0&&pdfUrl){const link=element('a','mono',`打开 PDF · p.${page}`);link.href=`${pdfUrl}#page=${page}`;link.target='_blank';link.rel='noopener';item.append(link)}list.append(item)});return section}
function renderJudge(name,judge,pdfUrl){const box=element('section','judge'),heading=element('h3','',name);box.append(heading);if(!judge){box.append(element('p','muted','无该轮判断'));return box}addMetadata(box,'label',judge.label);if(judge.rationale)box.append(element('p','',judge.rationale));box.append(renderEvidence('Supporting evidence',judge.supporting_evidence,pdfUrl),renderEvidence('Opposing evidence',judge.opposing_evidence,pdfUrl));return box}
function renderDetail(target,detail,pdfUrl,downloadState){
  target.replaceChildren();const source=detail&&typeof detail==='object'?detail:{},classification=source.classification&&typeof source.classification==='object'?source.classification:{};target.append(element('h3','','Final decision'),element('p',source.final_reason?'':'muted',source.final_reason||'暂无完整判断理由'));
  const metadata=element('dl','paper-metadata');metadataField(metadata,'Label',classification.display_label||classification.label||'待识别');const downloadValue=metadataField(metadata,'Download',downloadLabel(downloadState));if(pdfUrl){const link=element('a','mono','打开 PDF');link.href=pdfUrl;link.target='_blank';link.rel='noopener';downloadValue.append(document.createTextNode(' · '),link)}metadataField(metadata,'DOI',source.doi);metadataField(metadata,'Source',classification.source);metadataField(metadata,'Rule',classification.rule);metadataField(metadata,'Confidence',classification.confidence);target.append(metadata);
  const audit=document.createElement('details');audit.className='audit-disclosure';const auditSummary=document.createElement('summary');auditSummary.textContent='查看审计证据';const auditBody=element('div','audit-body');audit.append(auditSummary,auditBody);const errors=source.attempt_errors&&typeof source.attempt_errors==='object'&&!Array.isArray(source.attempt_errors)?source.attempt_errors:{},errorEntries=Object.entries(errors),hasEvidenceFlag=source.evidence_valid!==null&&source.evidence_valid!==undefined,hasAbstainedFlag=source.abstained!==null&&source.abstained!==undefined,hasAudit=Boolean(source.judge_a||source.judge_b||source.adjudication||hasEvidenceFlag||hasAbstainedFlag||errorEntries.length);
  if(!hasAudit)auditBody.append(element('p','muted','该记录没有结构化审计证据'));else{const judges=element('div','judge-grid');if(source.judge_a)judges.append(renderJudge('Judge A',source.judge_a,pdfUrl));if(source.judge_b)judges.append(renderJudge('Judge B',source.judge_b,pdfUrl));if(judges.childElementCount)auditBody.append(judges);if(source.adjudication)auditBody.append(renderJudge('Adjudication',source.adjudication,pdfUrl));if(hasEvidenceFlag)addMetadata(auditBody,'evidence_valid',source.evidence_valid);if(hasAbstainedFlag)addMetadata(auditBody,'abstained',source.abstained);errorEntries.forEach(([name,value])=>addMetadata(auditBody,`attempt ${name}`,value))}target.append(audit);
}
function renderPaper(row,selection,papersGeneration){
  const details=document.createElement('details');details.className='paper-row';
  const summary=document.createElement('summary'),copy=element('div'),cleanTitle=displayTitle(row.title),title=element('div','paper-title',cleanTitle),summaryLine=element('div','paper-summary-line'),classification=row.classification||{},classLabel=classification.display_label||classification.label||'待识别',download=row.download||{},downloadText=downloadLabel(download.state);summary.setAttribute('aria-label',[cleanTitle,classLabel,downloadLabel(download.state)].filter(value=>value!==null&&value!==undefined&&value!=='').join(' · '));copy.append(title);summaryLine.append(element('span','tag',classLabel));
  const pdfUrl=safePdfUrl(download.pdf_url);if(pdfUrl){const link=element('a',`tag ${download.state||'downloaded'}`,`PDF · ${downloadText}`);link.href=pdfUrl;link.target='_blank';link.rel='noopener';link.addEventListener('click',event=>event.stopPropagation());summaryLine.append(link)}else summaryLine.append(badge(download.state));const reason=typeof row.reason_summary==='string'&&row.reason_summary.trim()?row.reason_summary.trim():(classification.state==='classified'?'暂无简要判断理由':'尚待识别');summaryLine.append(element('p','paper-reason',reason));copy.append(summaryLine);summary.append(copy);const detail=element('div','paper-detail','展开后载入详细判断。');details.append(summary,detail);let loaded=false;
  details.addEventListener('toggle',async()=>{if(!details.open||loaded)return;loaded=true;detail.replaceChildren(element('p','muted','正在载入判断细节…'));try{const response=await fetch(`/api/paper?${selectionQuery(selection,row.record_id)}`,{cache:'no-store'});if(!papersGate.isCurrent(papersGeneration))return;if(!response.ok)throw new Error(String(response.status));const payload=await response.json();if(!papersGate.isCurrent(papersGeneration))return;renderDetail(detail,payload,pdfUrl,download.state)}catch(error){if(!papersGate.isCurrent(papersGeneration))return;loaded=false;detail.replaceChildren(element('p','bad','无法载入判断细节 · '+error))}});
  return details;
}
async function loadPapers(){
  const papersGeneration=papersGate.next();
  const selection=currentSelection(),results=$('papers-results');updateURL();
  if(!selection){resetIssueHeader();results.replaceChildren();const warningCount=appendDataWarnings(results,{});results.append(element('div','empty','请选择 Journal → Year → Month'));setStatus(`请选择完整的 Journal → Year → Month · ${warningCount} data warnings`,'pending');return}
  showIssueLoading(selection);
  setStatus('正在载入论文…','pending');results.replaceChildren(element('div','empty','正在载入论文…'));
  try{
    const response=await fetch(`/api/papers?${selectionQuery(selection)}`,{cache:'no-store'});
    if(!papersGate.isCurrent(papersGeneration))return;
    if(!response.ok)throw new Error(String(response.status));
    const payload=await response.json();
    if(!papersGate.isCurrent(papersGeneration))return;
    const rows=Array.isArray(payload.rows)?payload.rows:[];results.replaceChildren();renderIssueSummary(rows,selection);
    const warningCount=appendDataWarnings(results,payload);
    if(!rows.length){results.append(element('div','empty','本期没有可显示的论文'));setStatus(`本期没有可显示的论文 · ${warningCount} data warnings`,warningCount?'pending':'success');return}
    rows.forEach(row=>results.append(renderPaper(row,selection,papersGeneration)));
    setStatus(`已载入 ${rows.length} 篇论文 · ${warningCount} data warnings`,warningCount?'pending':'success');
  }catch(error){if(!papersGate.isCurrent(papersGeneration))return;resetIssueHeader('无法载入该期论文构成');results.replaceChildren(element('div','warning-box','无法载入论文 · '+error));setStatus('无法载入论文 · '+error,'error')}
}
async function loadCatalog(){
  const catalogGeneration=catalogGate.next();
  papersGate.next();
  setStatus('正在载入可用期刊…','pending');
  try{
    const response=await fetch('/api/catalog',{cache:'no-store'});
    if(!catalogGate.isCurrent(catalogGeneration))return;
    if(!response.ok)throw new Error(String(response.status));
    const payload=await response.json();
    if(!catalogGate.isCurrent(catalogGeneration))return;
    catalog=payload;catalogWarnings=Array.isArray(payload.data_warnings)?payload.data_warnings:[];
    const journals=Array.isArray(catalog.journals)?catalog.journals:[],params=new URLSearchParams(window.location.search),requestedJournal=params.get('journal'),selectedKey=preferredJournalKey(journals,requestedJournal);
    replaceOptions(controls.journal,journals.map(item=>option(item.key,item.name||item.key.toUpperCase())),selectedKey);
    fillYears(params.get('year'));fillMonths(params.get('month'));
    await loadPapers();
  }catch(error){if(!catalogGate.isCurrent(catalogGeneration))return;resetIssueHeader('无法载入期刊目录');setStatus('无法载入期刊目录 · '+error,'error');$('papers-results').replaceChildren(element('div','warning-box','无法载入论文目录'))}
}
controls.journal.addEventListener('change',()=>{fillYears();loadPapers()});controls.year.addEventListener('change',()=>{fillMonths();loadPapers()});controls.month.addEventListener('change',loadPapers);loadCatalog();
"""

_DOWNLOADS_SCRIPT = _DISPLAY_TITLE_SCRIPT + r"""
const $=id=>document.getElementById(id);
const controls={journal:$('downloads-journal'),year:$('downloads-year'),month:$('downloads-month'),state:$('downloads-state')};
let catalog={journals:[]},catalogWarnings=[];
function element(tag,className,text){const item=document.createElement(tag);if(className)item.className=className;if(text!==undefined)item.textContent=String(text);return item}
// contract:latestGeneration:start
function latestGeneration(){let current=0;return{next(){current+=1;return current},isCurrent(generation){return generation===current}}}
// contract:latestGeneration:end
// contract:preferredJournalKey:start
function preferredJournalKey(journals,requested){const explicit=journals.find(journal=>journal.key===requested);if(explicit)return explicit.key;return(journals.find(journal=>Number(journal.canonical_papers)>0)||journals[0])?.key||''}
// contract:preferredJournalKey:end
const catalogGate=latestGeneration();
const downloadsGate=latestGeneration();
function option(value,label){const item=document.createElement('option');item.value=String(value);item.textContent=String(label);return item}
function setStatus(message,tone=''){const status=$('downloads-status');status.textContent=message;status.dataset.tone=tone}
function appendDataWarnings(target,payload){const selected=Array.isArray(payload.data_warnings)?payload.data_warnings:[],warnings=[...new Set([...catalogWarnings,...selected])];warnings.forEach(warning=>target.append(element('div','warning-box',warning)));return warnings.length}
function selectedJournal(){return catalog.journals.find(item=>item.key===controls.journal.value)}
function selectedYear(){return selectedJournal()?.years?.find(item=>String(item.year)===controls.year.value)}
function replaceOptions(select,items,value){select.replaceChildren(...items);if(value!==null&&items.some(item=>item.value===String(value)))select.value=String(value)}
function fillYears(requested=''){const blank=option('','全部年份'),years=selectedJournal()?.years||[];replaceOptions(controls.year,[blank,...years.map(item=>option(item.year,item.year))],requested);fillMonths()}
function fillMonths(requested=''){const blank=option('','全部月份'),months=selectedYear()?.months||[];replaceOptions(controls.month,[blank,...months.map(item=>option(item.month,String(item.month).padStart(2,'0')))],requested)}
function query(){const values={journal:controls.journal.value},year=controls.year.value,month=controls.month.value,state=controls.state.value;if(year&&month){values.year=year;values.month=month}if(state)values.state=state;return new URLSearchParams(values)}
function updateURL(params){history.replaceState({},'',`/downloads?${params}`);$('downloads-period').textContent=controls.year.value&&controls.month.value?`${controls.journal.value.toUpperCase()} · ${controls.year.value}-${String(controls.month.value).padStart(2,'0')}`:'all periods'}
function safePdfUrl(value){if(typeof value!=='string')return null;try{const url=new URL(value,window.location.origin);return url.origin===window.location.origin&&url.pathname==='/pdf'?url.pathname+url.search:null}catch(_error){return null}}
function field(label,value){const item=element('div','ledger-field');item.append(element('span','',label),element('b','',value===null||value===undefined||value===''?'—':value));return item}
function renderRow(row){const article=element('article','download-row'),header=element('header'),copy=element('div'),title=element('h3','paper-title',displayTitle(row.title)),badge=element('span',`tag ${row.state||'pending'}`,row.state||'pending');copy.append(title);const meta=element('div','download-meta');if(row.doi)meta.append(element('span','doi',row.doi));meta.append(element('span','mono',row.period||`${row.year}-${row.month}`));copy.append(meta);header.append(copy,badge);const ledger=element('div','ledger-grid');ledger.append(field('reason',row.reason),field('reason_code',row.reason_code),field('attempts',row.attempts),field('route',row.route),field('transient',row.transient),field('terminal',row.terminal),field('telemetry',row.telemetry_available?'available':'unavailable'),field('provenance',row.state==='recovered'?'historical ledger + local PDF':'failure ledger + file reality'));article.append(header,ledger);const pdfUrl=safePdfUrl(row.pdf_url);if(pdfUrl){const link=element('a','mono','打开 PDF');link.href=pdfUrl;link.target='_blank';link.rel='noopener';article.append(link)}return article}
async function loadDownloads(){
  const downloadsGeneration=downloadsGate.next();
  const journal=controls.journal.value,year=controls.year.value,month=controls.month.value,state=controls.state.value,results=$('downloads-results'),instruction=$('pending-instruction');
  const params=query();updateURL(params);
  instruction.hidden=!(state==='pending'&&(!year||!month));
  if(!journal){results.replaceChildren();const warningCount=appendDataWarnings(results,{});results.append(element('div','instruction','请选择期刊'));setStatus(`请选择期刊 · ${warningCount} data warnings`,'pending');return}
  if(Boolean(year)!==Boolean(month)){results.replaceChildren();const warningCount=appendDataWarnings(results,{});results.append(element('div','instruction','请选择完整年月'));setStatus(`Year 与 Month 必须同时选择 · ${warningCount} data warnings`,'error');return}
  if(state==='pending'&&(!year||!month)){results.replaceChildren();const warningCount=appendDataWarnings(results,{});setStatus(`待下载需要先选择具体年月 · ${warningCount} data warnings`,'pending');return}
  setStatus('正在载入下载账本…','pending');results.replaceChildren(element('div','empty','正在载入下载记录…'));
  try{
    const response=await fetch(`/api/downloads?${params}`,{cache:'no-store'});
    if(!downloadsGate.isCurrent(downloadsGeneration))return;
    if(!response.ok)throw new Error(String(response.status));
    const payload=await response.json();
    if(!downloadsGate.isCurrent(downloadsGeneration))return;
    const rows=Array.isArray(payload.rows)?payload.rows:[];results.replaceChildren();
    const warningCount=appendDataWarnings(results,payload);
    if(payload.pending_requires_period){instruction.hidden=false;setStatus(`待下载需要先选择具体年月 · ${warningCount} data warnings`,'pending');return}
    if(payload.ledger_available===false)results.append(element('div','instruction','详细下载状态尚未接入'));
    if(!rows.length)results.append(element('div','empty','当前筛选下没有记录'));else rows.forEach(row=>results.append(renderRow(row)));
    setStatus(`已载入 ${rows.length} 条记录 · ${warningCount} data warnings`,warningCount?'pending':'success');
  }catch(error){if(!downloadsGate.isCurrent(downloadsGeneration))return;results.replaceChildren(element('div','warning-box','无法载入下载记录 · '+error));setStatus('无法载入下载记录 · '+error,'error')}
}
async function loadCatalog(){
  const catalogGeneration=catalogGate.next();
  downloadsGate.next();
  setStatus('正在载入下载账本…','pending');
  try{
    const response=await fetch('/api/catalog',{cache:'no-store'});
    if(!catalogGate.isCurrent(catalogGeneration))return;
    if(!response.ok)throw new Error(String(response.status));
    const payload=await response.json();
    if(!catalogGate.isCurrent(catalogGeneration))return;
    catalog=payload;catalogWarnings=Array.isArray(payload.data_warnings)?payload.data_warnings:[];
    const journals=Array.isArray(catalog.journals)?catalog.journals:[],params=new URLSearchParams(window.location.search),requestedJournal=params.get('journal'),selectedKey=preferredJournalKey(journals,requestedJournal);
    replaceOptions(controls.journal,journals.map(item=>option(item.key,item.name||item.key.toUpperCase())),selectedKey);
    fillYears(params.get('year')||'');fillMonths(params.get('month')||'');
    const requestedState=params.get('state')||'unresolved';if([...controls.state.options].some(item=>item.value===requestedState))controls.state.value=requestedState;
    await loadDownloads();
  }catch(error){if(!catalogGate.isCurrent(catalogGeneration))return;setStatus('无法载入期刊目录 · '+error,'error');$('downloads-results').replaceChildren(element('div','warning-box','无法载入下载账本'))}
}
controls.journal.addEventListener('change',()=>{fillYears();loadDownloads()});controls.year.addEventListener('change',()=>{fillMonths();loadDownloads()});controls.month.addEventListener('change',loadDownloads);controls.state.addEventListener('change',loadDownloads);loadCatalog();
"""


def render_page(name: PageName) -> str:
    """Render one self-contained page with server-selected active navigation."""
    if name not in _PAGES:
        raise ValueError(f"unknown page: {name}")
    nav = "".join(
        (
            f'<a href="{escape(href, quote=True)}" aria-current="page">'
            f"{escape(label)}</a>"
            if key == name
            else f'<a href="{escape(href, quote=True)}">{escape(label)}</a>'
        )
        for key, href, label in _NAVIGATION
    )
    short_title, heading = _PAGES[name]
    body = {
        "overview": _OVERVIEW_BODY,
        "papers": _PAPERS_BODY,
        "downloads": _DOWNLOADS_BODY,
    }[name]
    script = {
        "overview": _OVERVIEW_SCRIPT,
        "papers": _PAPERS_SCRIPT,
        "downloads": _DOWNLOADS_SCRIPT,
    }[name]
    return (
        "<!doctype html>\n"
        '<html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(short_title)} · Stylized Paper</title>"
        f"<style>{_CSS}</style></head><body>"
        '<a class="skip-link" href="#main-content">跳到主要内容</a>'
        '<div class="shell"><header class="masthead"><div class="brand">'
        '<div class="eyebrow">Stylized Paper / local corpus instrument</div>'
        f"<h1>{escape(heading)}</h1></div>"
        f'<nav class="site-nav" aria-label="主要导航">{nav}</nav></header>'
        f'<main id="main-content">{body}</main></div><script>{script}</script>'
        "</body></html>"
    )
