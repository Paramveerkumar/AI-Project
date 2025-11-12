"""
Demo script: compute BN posteriors for candidate hypotheses and write a short rationale for the top candidate.
Run with:
    python -m src.ai_project.bn_demo

Note: If Python isn't installed in your environment the command will fail; install Python and deps from requirements.txt first.
"""
import json
from pathlib import Path
from . import bn
from . import cli

OUTFILE = Path(__file__).parent.parent / "bn_results.json"


def run():
    results = []
    for hid, h in cli.EX_HYPOTHESES.items():
        p = bn.posterior_promising(h["signals"])
        results.append({
            "id": hid,
            "desc": h["desc"],
            "signals": h["signals"],
            "posterior": p,
        })
    results = sorted(results, key=lambda x: x["posterior"], reverse=True)
    OUTFILE.write_text(json.dumps(results, indent=2))
    print("Wrote BN results to", OUTFILE)
    top = results[0]
    rationale = make_rationale(top, results)
    print("\nTop hypothesis:\n")
    print(top["id"], top["desc"])
    print(f"Posterior P(Promising) = {top['posterior']:.3f}")
    print("\nRationale:\n", rationale)


def make_rationale(top, all_results):
    lines = []
    lines.append(f"Selected hypothesis {top['id']}: {top['desc']}")
    lines.append(f"Posterior probability of promising = {top['posterior']:.3f} (computed by BN with CPTs in bn_cpts.json)")
    lines.append("Key supporting signals:")
    for k, v in top['signals'].items():
        if v:
            lines.append(f"- {k}")
    # contrast with runner-up
    if len(all_results) > 1:
        runner = all_results[1]
        lines.append('')
        lines.append(f"Runner-up: {runner['id']} (posterior={runner['posterior']:.3f})")
        lines.append("Differences (signals true in top but false in runner-up):")
        diffs = [k for k in top['signals'] if top['signals'][k] and not runner['signals'].get(k, False)]
        if diffs:
            for d in diffs:
                lines.append(f"- {d}")
        else:
            lines.append("- None (top and runner-up share most positive signals)")
    return "\n".join(lines)

if __name__ == "__main__":
    run()
