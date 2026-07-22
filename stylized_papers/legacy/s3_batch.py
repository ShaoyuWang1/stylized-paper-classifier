"""
Batch S3 (LLM) classification for all uncertain papers.

Reads existing results files (skip_s3=True), runs Claude CLI on each uncertain
paper, and updates the results in place. Resumable: tracks progress via a
checkpoint file.

Rate limit: --rate N papers per 5 hours (default 150).

Usage:
    python run_s3_batch.py                  # 150/5h, all journals
    python run_s3_batch.py --rate 200       # 200/5h
    python run_s3_batch.py --journal ms     # MS only
    python run_s3_batch.py --dry-run        # count papers, don't run
"""

import sys, json, time, argparse, subprocess, re, os, shutil
from pathlib import Path
from datetime import datetime

sys.path.insert(0, ".")
from .pdf_parser import extract_model_section, extract_conclusion

# ─── Config ──────────────────────────────────────────────────────────────────

CLAUDE_BIN = os.environ.get("STYLIZED_CLAUDE_BIN") or shutil.which("claude") or "claude"
WINDOW_HOURS = 5
CHECKPOINT = Path("status/s3_checkpoint.json")

LLM_PROMPT = """\
You are classifying academic papers as "stylized model" or not.

A STYLIZED MODEL paper:
- Intentionally simplified setup: few agents, simple type space (binary / uniform / two-point),
  linear or quadratic objective
- Standard analytical toolkit: FOC, Nash/Stackelberg equilibrium, backward induction,
  comparative statics, principal-agent with discrete types
- Mathematical contribution is the INSIGHT, not the technique itself
- Model setup fits in a few paragraphs because it is simple by design

Strong textual signals of a stylized model (in the model section or conclusion):
- "equilibrium", "Nash", "Stackelberg", "backward induction"
- binary/discrete types: "high/low", "type H/L", "two types", "good/bad"
- simple structure words: "duopoly", "principal-agent", "signaling", "screening"
- comparative statics language: "increases in … lead to", "as … increases"
- insight-driven conclusions: "we show that", "our analysis reveals", "the key insight is"

NOT stylized:
- Empirical / econometric: regression, field experiment, structural estimation, survey data
- Queueing / heavy traffic: arrival rate, service rate, diffusion approximation
- Online learning / bandits: regret bounds, exploration-exploitation
- Algorithms / combinatorics: NP-hard, approximation ratio, integer programming
- Simulation / ML: Monte Carlo, neural network, reinforcement learning
- Behavioral experiments: lab experiment, treatment/control, subjects

Paper: "{title}"

Abstract (first 400 chars):
{abstract}

Model section (first ~1200 chars):
{model_text}

Conclusion (first ~800 chars):
{conclusion_text}

Respond with JSON only:
{{"is_stylized": true | false, "confidence": 0.0-1.0, "reason": "one concise sentence"}}"""


# ─── Helpers ─────────────────────────────────────────────────────────────────

def load_checkpoint() -> set:
    if CHECKPOINT.exists():
        return set(json.loads(CHECKPOINT.read_text()))
    return set()

def save_checkpoint(done: set):
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT.write_text(json.dumps(sorted(done), ensure_ascii=False))

def classify_one(title, abstract, model_text, conclusion_text) -> dict:
    """Call Claude CLI and return parsed result or error dict."""
    prompt = LLM_PROMPT.format(
        title=title,
        abstract=(abstract or "")[:400],
        model_text=(model_text or "(not extracted)")[:1200],
        conclusion_text=(conclusion_text or "(not extracted)")[:800],
    )
    try:
        proc = subprocess.run(
            [CLAUDE_BIN, "-p", prompt],
            capture_output=True, text=True, timeout=120,
        )
        raw = proc.stdout.strip()
    except Exception as e:
        return {"ok": False, "error": f"CLI error: {e}"}

    raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        r = json.loads(raw)
        return {"ok": True, "is_stylized": r["is_stylized"],
                "confidence": r["confidence"], "reason": r["reason"]}
    except (json.JSONDecodeError, KeyError):
        return {"ok": False, "error": f"Parse error: {raw[:100]}"}


def enrich_from_pdf(entry: dict) -> tuple:
    """Extract model_text and conclusion_text from PDF if available."""
    model_text = entry.get("model_text")
    conclusion_text = entry.get("conclusion_text")
    pdf_path = entry.get("pdf_path")

    if pdf_path and Path(pdf_path).exists():
        if not model_text:
            try: model_text = extract_model_section(pdf_path)
            except Exception: pass
        if not conclusion_text:
            try: conclusion_text = extract_conclusion(pdf_path)
            except Exception: pass

    return model_text, conclusion_text


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=int, default=150,
                        help="Max papers per 5-hour window (default 150)")
    parser.add_argument("--journal", type=str, default=None,
                        help="Single journal: ms, msom, poms")
    parser.add_argument("--dry-run", action="store_true",
                        help="Count uncertain papers only")
    args = parser.parse_args()

    journals = [args.journal] if args.journal else ["ms", "msom", "poms"]
    interval = WINDOW_HOURS * 3600 / args.rate  # seconds between calls

    # Collect all (results_file, entry_index) pairs for uncertain papers
    tasks = []
    for j in journals:
        rd = Path(f"results/{j}")
        for rf in sorted(rd.glob("*.json")):
            data = json.loads(rf.read_text(encoding="utf-8"))
            if not data.get("skip_s3"):
                continue
            for idx, entry in enumerate(data["all"]):
                if entry["label"] == "uncertain":
                    tasks.append((rf, idx, entry["doi"], j.upper()))

    done = load_checkpoint()
    pending = [(rf, idx, doi, jnl) for rf, idx, doi, jnl in tasks if doi not in done]

    print(f"S3 Batch — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Total uncertain: {len(tasks)}")
    print(f"  Already done:    {len(done)}")
    print(f"  Pending:         {len(pending)}")
    print(f"  Rate limit:      {args.rate} per {WINDOW_HOURS}h ({interval:.0f}s interval)")
    print()

    if args.dry_run:
        for j in journals:
            jt = sum(1 for _, _, _, jnl in tasks if jnl == j.upper())
            jp = sum(1 for _, _, _, jnl in pending if jnl == j.upper())
            print(f"  {j.upper():5s}: {jt} total, {jp} pending")
        hrs = len(pending) * interval / 3600
        print(f"\n  Estimated time: {hrs:.1f} hours")
        return

    ok_count = fail_count = 0
    window_start = time.time()
    window_count = 0

    for i, (rf, idx, doi, jnl) in enumerate(pending):
        # Rate limiting: if we've done `rate` in this window, wait
        if window_count >= args.rate:
            elapsed_window = time.time() - window_start
            remaining = WINDOW_HOURS * 3600 - elapsed_window
            if remaining > 0:
                print(f"\n  Rate limit reached ({args.rate}/{WINDOW_HOURS}h). "
                      f"Sleeping {remaining/60:.0f} min...", flush=True)
                time.sleep(remaining)
            window_start = time.time()
            window_count = 0

        # Load results file (re-read each time for safety)
        data = json.loads(rf.read_text(encoding="utf-8"))
        entry = data["all"][idx]

        # Enrich with PDF data
        model_text, conclusion_text = enrich_from_pdf(entry)

        # Classify
        start = time.time()
        result = classify_one(entry["title"], entry["abstract"],
                              model_text, conclusion_text)
        call_time = time.time() - start

        if result["ok"]:
            label = "stylized" if result["is_stylized"] else "not_stylized"
            entry.update({
                "label": label,
                "rule": "S3_llm",
                "confidence": result["confidence"],
                "reason": result["reason"],
            })
            if conclusion_text and not entry.get("conclusion_text"):
                entry["conclusion_text"] = conclusion_text

            # Recount and save
            all_entries = data["all"]
            data["counts"]["stylized"] = sum(1 for e in all_entries if e["label"] == "stylized")
            data["counts"]["not_stylized"] = sum(1 for e in all_entries if e["label"] == "not_stylized")
            data["counts"]["uncertain"] = sum(1 for e in all_entries if e["label"] == "uncertain")
            rf.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

            tag = "YES" if result["is_stylized"] else "NO"
            print(f"[{i+1:4d}/{len(pending)}] [{jnl}] {tag:3s} ({result['confidence']:.2f}) "
                  f"{call_time:.0f}s | {entry['title'][:50]}", flush=True)
            ok_count += 1
        else:
            print(f"[{i+1:4d}/{len(pending)}] [{jnl}] ERR {call_time:.0f}s | "
                  f"{result['error'][:60]}", flush=True)
            fail_count += 1

        # Update checkpoint (only on success)
        if result["ok"]:
            done.add(doi)
            save_checkpoint(done)
        window_count += 1

        # Wait for rate limit interval (minus call time)
        wait = max(0, interval - call_time)
        if wait > 0 and i < len(pending) - 1:
            time.sleep(wait)

    # Mark processed files as no longer skip_s3
    for j in journals:
        rd = Path(f"results/{j}")
        for rf in sorted(rd.glob("*.json")):
            data = json.loads(rf.read_text(encoding="utf-8"))
            if data.get("skip_s3"):
                remaining = sum(1 for e in data["all"] if e["label"] == "uncertain")
                if remaining == 0:
                    data["skip_s3"] = False
                    rf.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                  encoding="utf-8")

    print(f"\nDone: {ok_count} classified, {fail_count} failed")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
