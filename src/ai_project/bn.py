"""
Simple Bayesian scoring module (Naive-Bayes style BN) for candidate hypotheses.
Nodes:
 - Promising (root)
 - Signals: novelty, evidence_strength, theory_support, feasibility, impact

We encode CPTs as P(signal=True | Promising)
and P(signal=True | not Promising). Use Bayes rule to compute P(Promising | observed signals).
"""
from typing import Dict

# Prior probability that a random candidate hypothesis is promising
PRIOR_PROMISING = 0.2

# CPTs: P(signal=True | Promising=True) and P(signal=True | Promising=False)
CPTS = {
    "novelty": (0.75, 0.25),         # novel ideas more likely if promising
    "evidence_support": (0.65, 0.35),
    "theory_support": (0.70, 0.30),
    "feasibility": (0.85, 0.40),     # promising hypotheses are usually feasible
    "impact": (0.80, 0.20),
}

def likelihood(signals: Dict[str, bool], given_promising: bool) -> float:
    """Compute likelihood P(signals | Promising=given_promising) under conditional independence."""
    p = 1.0
    for key, val in signals.items():
        if key not in CPTS:
            continue
        p_true_given_prom, p_true_given_not = CPTS[key]
        p_true = p_true_given_prom if given_promising else p_true_given_not
        p *= p_true if val else (1 - p_true)
    return p

def posterior_promising(signals: Dict[str, bool]) -> float:
    """Compute P(Promising | signals) by Bayes rule with Naive-Bayes conditional independence."""
    p_s_given_prom = likelihood(signals, True)
    p_s_given_not = likelihood(signals, False)
    numerator = PRIOR_PROMISING * p_s_given_prom
    denominator = numerator + (1 - PRIOR_PROMISING) * p_s_given_not
    if denominator == 0:
        return 0.0
    return numerator / denominator

def formatted_cpt_table() -> str:
    lines = ["CPTs: P(signal=True | Promising=True) , P(signal=True | Promising=False)"]
    for k, v in CPTS.items():
        lines.append(f"- {k}: {v[0]:.2f} , {v[1]:.2f}")
    lines.append(f"Prior P(Promising) = {PRIOR_PROMISING:.2f}")
    return "\n".join(lines)

if __name__ == "__main__":
    # quick demo
    sample = {
        "novelty": True,
        "evidence_support": False,
        "theory_support": True,
        "feasibility": True,
        "impact": True,
    }
    print(formatted_cpt_table())
    print("Signals:", sample)
    print("Posterior P(Promising | signals) =", posterior_promising(sample))
