"""
LLM prompt generator that conditions on BN posterior, retrieval pro/con evidence, and a plan summary.
This module does NOT call any external LLMs. It generates a constrained prompt and a deterministic
example write-up (safe, citation-placeholdered) for demonstration and testing.
"""
from typing import Dict, Any, Tuple
from pathlib import Path


def generate_prompt(bn_top: Dict[str, Any], retrieval: Dict[str, Any], plan_summary: str = None) -> str:
    """Create a prompt string that includes BN posterior, evidence placeholders, and plan summary.
    bn_top: a dict with keys 'id','desc','posterior','signals'
    retrieval: dict with keys 'bfs' and 'astar', each containing 'pro' and 'con' paper dicts (or None)
    Returns the prompt string.
    """
    lines = []
    lines.append("You are an expert research assistant. Generate a concise, testable hypothesis write-up and reviewer questions.")
    lines.append("")
    lines.append("Context (machine-readable):")
    lines.append(f"- BN_top_id: {bn_top.get('id')}")
    lines.append(f"- BN_top_desc: {bn_top.get('desc')}")
    lines.append(f"- BN_posterior: {bn_top.get('posterior'):.3f}")
    lines.append(f"- BN_signals: {bn_top.get('signals')}")
    lines.append("")
    lines.append("Retrieved evidence (placeholders):")
    for method in ("bfs", "astar"):
        for kind in ("pro", "con"):
            p = retrieval.get(method, {}).get(kind)
            if p:
                lines.append(f"- {method.upper()} {kind.upper()}: [CITATION: {p.get('id')}] {p.get('title')} ({p.get('venue')},{p.get('year')})")
            else:
                lines.append(f"- {method.upper()} {kind.upper()}: None found in corpus")
    lines.append("")
    if plan_summary:
        lines.append("Planned actions:")
        lines.append(plan_summary)
        lines.append("")

    lines.append("Requirements for the write-up:")
    lines.append("1) A single, testable hypothesis statement. Use no unsupported claims; every factual claim must include a citation placeholder like [CITATION: <ID>] or explicitly say 'no supporting evidence in corpus'.")
    lines.append("2) 3 measurable predictions (with metrics where possible).")
    lines.append("3) A concise experimental checklist (5 items) with clear pass/fail criteria.")
    lines.append("4) 5 likely reviewer questions (threats to validity, necessary ablations, ethics/data risks).")
    lines.append("")
    lines.append("Produce the write-up as markdown with citation placeholders. Avoid speculative or unverified claims.")
    return "\n".join(lines)


def deterministic_writeup(bn_top: Dict[str, Any], retrieval: Dict[str, Any], plan_summary: str = None) -> str:
    """Return a deterministic example write-up (markdown string) that follows the prompt requirements.
    Uses citation placeholders for any factual statement drawn from retrieval.
    """
    # Pick a pro and a con if present
    pro = retrieval.get("astar", {}).get("pro") or retrieval.get("bfs", {}).get("pro")
    con = retrieval.get("astar", {}).get("con") or retrieval.get("bfs", {}).get("con")

    lines = []
    lines.append(f"# Hypothesis: {bn_top.get('desc')}")
    lines.append("")
    if pro:
        lines.append(f"Supporting evidence: [CITATION: {pro.get('id')}] {pro.get('title')} ({pro.get('venue')}, {pro.get('year')}).")
    else:
        lines.append("Supporting evidence: No direct supporting evidence found in the local corpus.")
    if con:
        lines.append(f"Contradicting evidence: [CITATION: {con.get('id')}] {con.get('title')} ({con.get('venue')}, {con.get('year')}).")
    else:
        lines.append("Contradicting evidence: No clear contradicting evidence found in the local corpus.")
    lines.append("")
    lines.append("## Measurable predictions")
    lines.append("1. On a multilingual multi-step reasoning benchmark (e.g., XWinograd), increasing attention heads from 12 to 24 will increase exact-match accuracy by >= 3 percentage points when holding training data constant. [CITATION: {}]".format(pro.get('id') if pro else "N/A"))
    lines.append("2. The variance in performance across languages will reduce by at least 10% (std dev of language scores) after the change. [CITATION: {}]".format(pro.get('id') if pro else "N/A"))
    lines.append("3. Computational cost (in FLOPs) will increase proportionally; measure wall-clock training time per epoch and ensure it remains within budget. [CITATION: N/A]")
    lines.append("")
    lines.append("## Experimental checklist")
    lines.append("- Define variables: model (mBERT/XLM-R), attention heads (12 vs 24), datasets (XWinograd, MultiNLI-mt). [CITATION: N/A]")
    lines.append("- Choose datasets and splits; ensure language-balanced evaluation. [CITATION: N/A]")
    lines.append("- Select baselines: standard 12-head multilingual model, and language-specific fine-tuning baseline. [CITATION: N/A]")
    lines.append("- Run pilot: 3 seeds, measure mean and std of accuracy; if effect size < tau (0.03), expand data or run additional seeds. [CITATION: N/A]")
    lines.append("- Risk check: check for dataset artifacts and ethical concerns (data licensing, language coverage). [CITATION: N/A]")
    lines.append("")
    lines.append("## Likely reviewer questions")
    lines.append("1. Could gains be due to increased parameter count rather than attention heads specifically? Suggest ablation: match parameter count via width/hidden size. [Ablation request]")
    lines.append("2. How sensitive are results to language family and data size per language? Provide per-language breakdowns.")
    lines.append("3. Is the pilot sufficiently powered? Report power analysis and confidence intervals.")
    lines.append("4. Any adverse effects on low-resource languages? Report fairness and per-language failure modes. [Ethics/Data risks]")
    lines.append("5. Could pretraining differences or tokenizer issues explain observed differences? Compare tokenization statistics and control for pretraining data overlap.")
    lines.append("")
    if plan_summary:
        lines.append("## Plan summary")
        lines.append(plan_summary)
    return "\n".join(lines)


if __name__ == "__main__":
    # quick smoke demo (requires bn_results.json and retrieval_results.json in src/)
    src = Path(__file__).parent.parent / "bn_results.json"
    ret = Path(__file__).parent.parent / "retrieval_results.json"
    if src.exists() and ret.exists():
        import json
        top = json.loads(src.read_text())[0]
        retrieval = json.loads(ret.read_text())
        prompt = generate_prompt(top, retrieval)
        print(prompt)
        print('\n---\nExample write-up:\n')
        print(deterministic_writeup(top, retrieval))
    else:
        print("bn_results.json or retrieval_results.json not found in src/")
