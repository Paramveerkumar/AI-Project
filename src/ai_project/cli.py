"""
Small CLI to run the BN prototype on example hypotheses.
"""
import json
from pathlib import Path
from . import bn

EX_HYPOTHESES = {
    "H1": {
        "desc": "Increasing attention heads in multilingual transformers improves multi-step reasoning",
        "signals": {
            "novelty": True,
            "evidence_support": False,
            "theory_support": True,
            "feasibility": True,
            "impact": True,
        }
    },
    "H2": {
        "desc": "Sparsifying attention (pruning heads) improves cross-lingual robustness",
        "signals": {
            "novelty": True,
            "evidence_support": False,
            "theory_support": True,
            "feasibility": True,
            "impact": False,
        }
    },
    "H3": {
        "desc": "Fine-tuning on language-specific data always outperforms multilingual fine-tuning",
        "signals": {
            "novelty": False,
            "evidence_support": False,
            "theory_support": False,
            "feasibility": True,
            "impact": True,
        }
    }
}


def run_example():
    print(bn.formatted_cpt_table())
    for hid, h in EX_HYPOTHESES.items():
        p = bn.posterior_promising(h["signals"])
        print(f"\n{hid}: {h['desc']}")
        print(f"Signals: {h['signals']}")
        print(f"Posterior P(Promising) = {p:.3f}")

if __name__ == "__main__":
    # try to read context
    ctx_file = Path(__file__).parent.parent / "example_context.json"
    if ctx_file.exists():
        ctx = json.loads(ctx_file.read_text())
        print("Loaded example context:\n", ctx["title"]) 
    run_example()
