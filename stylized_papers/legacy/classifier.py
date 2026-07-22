"""
Cascade classifier for stylized model papers in Management Science.

Step 1 (S1): CrossRef abstract only — no PDF needed.
    S1a: abstract negative signals → NO
    S1b: abstract positive signals → YES
Step 2 (S2): PDF page 1 — department + author keywords (both on page 1).
    S2a: department is OM-related → YES
    S2b: keywords contain positive signals → YES
    S2c: keywords contain negative signals → NO
Step 3 (S3): LLM reads model section text → YES/NO
"""

import re
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Optional


# ─── Data structures ────────────────────────────────────────────────────────

class Label(str, Enum):
    YES = "stylized"
    NO  = "not_stylized"
    UNCERTAIN = "uncertain"

@dataclass
class ClassificationResult:
    label: Label
    rule: str
    confidence: float
    reason: str

@dataclass
class Paper:
    doi: str
    title: str
    abstract: str
    department: Optional[str] = None           # from PDF page 1 History line
    keywords: Optional[list] = None            # author keywords from PDF page 1
    model_section_text: Optional[str] = None   # opening text of Model section
    conclusion_text: Optional[str] = None      # opening text of Conclusion section


# ─── Rule definitions ────────────────────────────────────────────────────────

# S2a: MS editorial departments that reliably indicate stylized model papers.
# Listed both with spaces (official name) and without (as extracted from PDF text).
OM_DEPARTMENTS = [
    # Strong signal: definitely stylized
    "operations management",
    "operationsmanagement",
    "production and supply chain management",
    "productionandsupplychainmanagement",
    "revenue management and market analytics",
    "revenuemanagementandmarketanalytics",
    "management analytics",
    "managementanalytics",
    # Weaker signal: often stylized but not always → treat as UNCERTAIN boost
    # (kept separate so we can tune if needed)
    "organizations and markets",
    "organizationsandmarkets",
]

# S1b: Positive signals in abstract → YES (stylized)
# IMPORTANT: must be specific to stylized models, NOT generic theory language.
# "closed-form", "we characterize the optimal", "optimal policy" are too generic —
# they appear in queueing, stochastic DP, control theory, etc.
POSITIVE_PATTERNS = [
    # Author self-identifies
    r"\bstylized model\b",
    r"\bwe develop a (simple |tractable )?(analytical|analytic|theoretical) model\b",
    # Game theory tools — strong signal (stylized models use simple games)
    r"\bgame[- ]theoretic\b",
    r"\bnash equilibrium\b",
    r"\bstackelberg\b",
    r"\bbackward induction\b",
    r"\bprincipal[- ]agent\b",
    r"\bmoral hazard\b",
    r"\badverse selection\b",
    r"\bsignaling (game|model)\b",
    r"\bscreening model\b",
    # Simple structural setups — explicit model simplicity
    r"\bduopoly\b",
    r"\boligopoly\b",
    r"\btwo[- ]period model\b",
    r"\btwo[- ]stage model\b",
    # Supply chain / operations contracts — almost always stylized
    r"\bsupply chain contract\b",
    r"\bchannel coordination\b",
    r"\bwholesale price contract\b",
    r"\brevenue[- ]sharing contract\b",
]

# S1a: Negative signals in abstract → NO (not stylized).
# Conservative: only include patterns that are near-certain indicators of
# non-stylized work. Ambiguous words (e.g., "estimation", "Bayesian",
# "simulation results") are excluded — they can appear in stylized papers.
NEGATIVE_PATTERNS = [
    # ── Empirical / econometric ──────────────────────────────────────────────
    r"\bempirical (study|analysis|evidence|research)\b",
    r"\busing (data|panel data|survey data)\b",
    r"\bOLS\b",
    r"\bregression\b",
    r"\bfield experiment\b",
    r"\brandomized (controlled )?(trial|experiment)\b",
    r"\bidentification strateg",
    r"\binstrumental variable\b",
    r"\bdifference[- ]in[- ]difference\b",
    # Structural econometrics (theoretical model built for estimation)
    r"\bstructural estimation\b",
    r"\bstructural econometric\b",
    r"\bmaximum likelihood estimation\b",
    r"\bGMM\b",
    r"\bwe calibrate (the )?model\b",
    # Lab / behavioral experiments
    r"\blaboratory experiment\b",
    r"\blab experiment\b",
    r"\bexperiment(al)? (participants|subjects)\b",
    r"\btreatment (and|vs\.?) control\b",
    # ── Queueing / heavy traffic ─────────────────────────────────────────────
    r"\bqueueing\b",
    r"\bqueue\b",
    r"\bM/[MGD]/\b",
    r"\barrival rate\b",
    r"\bservice rate\b",
    r"\bheavy[- ]traffic\b",
    r"\bdiffusion approximation\b",
    r"\bfluid model\b",
    # ── Online learning / regret ─────────────────────────────────────────────
    r"\bcumulative regret\b",
    r"\bonline (learning|algorithm|convex optimization)\b",
    r"\bmulti[- ]?armed bandit\b",
    r"\bO\(\s*[Tt]\b",
    r"\\sqrt\{?[Tt]\}?",
    r"√[Tt]\b",
    r"\bexploration[- ]exploitation\b",
    # ── Algorithms / combinatorics ───────────────────────────────────────────
    r"\bNP[- ]hard\b",
    r"\bpolynomial[- ]time\b",
    r"\bapproximation (ratio|algorithm|guarantee)\b",
    r"\binteger (linear )?programming\b",
    r"\bLP relaxation\b",
    r"\bsemidefinite\b",
    r"\bSDP\b",
    r"\bbranch[- ]and[- ](bound|price|cut)\b",
    r"\bBenders decomposition\b",
    r"\bcolumn generation\b",
    r"\b(genetic|evolutionary) algorithm\b",
    r"\bsimulated annealing\b",
    r"\btabu search\b",
    r"\bmetaheuristic\b",
    # ── Stochastic processes (math as contribution) ──────────────────────────
    r"\bBrownian motion\b",
    r"\bmartingale\b",
    r"\bstopping time\b",
    r"\bLévy process\b",
    r"\bstochastic differential equation\b",
    # ── Robust / distributionally robust optimization ────────────────────────
    r"\brobust optimization\b",
    r"\bdistributionally robust\b",
    r"\bworst[- ]case (bound|guarantee|analysis)\b",
    r"\bambiguity set\b",
    # ── Time series / forecasting ────────────────────────────────────────────
    r"\btime series\b",
    r"\bARIMA\b",
    r"\bautoregressive\b",
    r"\bforecasting model\b",
    # ── Simulation / statistical / ML ────────────────────────────────────────
    r"\bMonte Carlo\b",
    r"\bbootstrap\b",
    r"\bmachine learning\b",
    r"\bdeep learning\b",
    r"\bneural network\b",
    r"\breinforcement learning\b",
]


# S2b: Positive keyword signals → YES
# Author keywords are deliberate; these terms reliably indicate stylized models.
KEYWORD_POSITIVE = [
    "stylized model", "analytic model", "analytical model", "theoretical model",
    "game theory", "game-theoretic", "mechanism design", "auction theory",
    "moral hazard", "adverse selection", "signaling", "screening",
    "nash equilibrium", "stackelberg", "cournot", "bertrand",
    "principal-agent", "principal agent", "contract theory",
    "duopoly", "oligopoly",
]

# S2c: Negative keyword signals → NO
# Again conservative: only unambiguous methodology terms.
KEYWORD_NEGATIVE = [
    "empirical", "empirical analysis", "empirical study",
    "field experiment", "randomized experiment", "randomized controlled trial",
    "natural experiment", "instrumental variable", "difference-in-differences",
    "structural estimation", "maximum likelihood", "gmm",
    "machine learning", "deep learning", "neural network", "reinforcement learning",
    "queueing", "multi-armed bandit", "online learning", "regret minimization",
    "np-hard", "approximation algorithm",
    "time series", "arima",
]


# ─── Step 1–3: classification cascade ────────────────────────────────────────

def classify_by_rules(paper: Paper) -> ClassificationResult:
    """
    Apply the S1→S2 cascade.
    S1 uses only abstract (CrossRef data, no PDF needed).
    S2 uses PDF page 1 data (department + keywords); only called if available.
    """
    text = (paper.abstract or "").lower()

    # ── Step 1: abstract-only (CrossRef) ────────────────────────────────────
    # S1b first: positive signals take priority. A paper with both "Nash equilibrium"
    # and "queueing" is likely a queueing game — still stylized in the broad sense.
    for pat in POSITIVE_PATTERNS:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return ClassificationResult(
                label=Label.YES,
                rule="S1_abstract_positive",
                confidence=0.85,
                reason=f"Abstract matches '{m.group()}'",
            )

    # S1a: negative signals (only reached if no positive signal matched)
    for pat in NEGATIVE_PATTERNS:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return ClassificationResult(
                label=Label.NO,
                rule="S1_abstract_negative",
                confidence=0.85,
                reason=f"Abstract matches '{m.group()}'",
            )

    # ── Step 2: PDF page 1 — department + keywords ──────────────────────────
    # S2a: department
    dept = (paper.department or "").lower()
    for kw in OM_DEPARTMENTS:
        if kw in dept:
            return ClassificationResult(
                label=Label.YES,
                rule="S2_department",
                confidence=0.90,
                reason=f"Department '{paper.department}' is OM-related",
            )

    # S2b / S2c: keywords (only if available)
    if paper.keywords:
        kws = " | ".join(paper.keywords)
        for kw in KEYWORD_POSITIVE:
            if kw in kws:
                return ClassificationResult(
                    label=Label.YES,
                    rule="S2_keywords_positive",
                    confidence=0.88,
                    reason=f"Keyword match: '{kw}'",
                )
        for kw in KEYWORD_NEGATIVE:
            if kw in kws:
                return ClassificationResult(
                    label=Label.NO,
                    rule="S2_keywords_negative",
                    confidence=0.88,
                    reason=f"Keyword match: '{kw}'",
                )

    return ClassificationResult(
        label=Label.UNCERTAIN,
        rule="uncertain",
        confidence=0.0,
        reason="No strong signal in abstract or PDF page 1",
    )


# ─── Rule 4: LLM on model section ───────────────────────────────────────────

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
- Online learning / bandits: regret bounds, exploration-exploitation, O(√T)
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


def classify_with_llm(paper: Paper) -> ClassificationResult:
    """S3: use Claude CLI (-p) to read the model section and classify.
    Falls back to title+abstract when model section is unavailable."""
    model_text = paper.model_section_text[:1200] if paper.model_section_text else (
        "(Model section not extracted from PDF.)"
    )
    conclusion_text = paper.conclusion_text[:800] if paper.conclusion_text else (
        "(Conclusion not extracted from PDF.)"
    )

    prompt = LLM_PROMPT.format(
        title=paper.title,
        abstract=(paper.abstract or "")[:400],
        model_text=model_text,
        conclusion_text=conclusion_text,
    )

    claude_bin = os.environ.get("STYLIZED_CLAUDE_BIN") or shutil.which("claude")
    if not claude_bin:
        return ClassificationResult(
            label=Label.UNCERTAIN,
            rule="S3_cli_error",
            confidence=0.0,
            reason="claude CLI not found; set STYLIZED_CLAUDE_BIN",
        )
    try:
        proc = subprocess.run(
            [claude_bin, "-p", prompt],
            capture_output=True, text=True, timeout=120,
        )
        raw = proc.stdout.strip()
    except Exception as e:
        return ClassificationResult(
            label=Label.UNCERTAIN,
            rule="S3_cli_error",
            confidence=0.0,
            reason=f"claude CLI error: {e}",
        )

    # strip markdown code fences if present
    raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        return ClassificationResult(
            label=Label.UNCERTAIN,
            rule="S3_parse_error",
            confidence=0.0,
            reason=f"Could not parse JSON: {raw[:100]}",
        )

    return ClassificationResult(
        label=Label.YES if result["is_stylized"] else Label.NO,
        rule="S3_llm",
        confidence=float(result["confidence"]),
        reason=result["reason"],
    )


# ─── Main entry point ────────────────────────────────────────────────────────

def classify(paper: Paper, use_llm: bool = False) -> ClassificationResult:
    """
    Full cascade classification for a single paper.
    If result is UNCERTAIN and use_llm=True, falls through to S3 (Claude CLI).
    """
    result = classify_by_rules(paper)
    if result.label == Label.UNCERTAIN and use_llm:
        result = classify_with_llm(paper)
    return result


# ─── Quick test ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_cases = [
        Paper(
            doi="10.1287/mnsc.2021.4150",
            title="Dynamic Pricing Under Competition",
            abstract="We develop a stylized model of dynamic pricing in a duopoly. "
                     "We characterize the Nash equilibrium pricing strategy and show "
                     "that the optimal price decreases as inventory depletes.",
            department=None,
        ),
        Paper(
            doi="10.1287/mnsc.2020.fake1",
            title="Queueing in Service Systems",
            abstract="We study a queueing model with arrival rate λ and service rate μ. "
                     "Under heavy-traffic conditions, we derive a diffusion approximation "
                     "and obtain closed-form expressions for the stationary distribution.",
            department=None,
        ),
        Paper(
            doi="10.1287/mnsc.2020.fake2",
            title="Consumer Search and Pricing",
            abstract="We analyze a model where a monopolist sets prices for consumers "
                     "with heterogeneous search costs. Using backward induction we "
                     "derive the optimal pricing rule and perform comparative statics.",
            department="Operations Management",
        ),
        Paper(
            doi="10.1287/mnsc.2020.fake3",
            title="Estimating Demand Elasticity",
            abstract="Using a panel dataset of 10,000 retail transactions, we estimate "
                     "demand elasticity via OLS regression with instrumental variables. "
                     "Our difference-in-differences specification controls for store fixed effects.",
            department=None,
        ),
        Paper(
            doi="10.1287/mnsc.2020.fake4",
            title="Online Pricing with Unknown Demand",
            abstract="We study a seller who faces T rounds of pricing decisions. "
                     "Our algorithm achieves O(√T) regret against the optimal static price. "
                     "The exploration-exploitation tradeoff is managed via UCB.",
            department=None,
        ),
    ]

    for paper in test_cases:
        result = classify(paper)
        print(f"\n[{result.label.value:14s}] ({result.rule})")
        print(f"  Title : {paper.title}")
        print(f"  Reason: {result.reason}")
