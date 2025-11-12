"""
End-to-end pipeline to run BN -> Retrieval -> Planners -> LLM write-up -> RL simulation.

This script runs fast versions of heavy steps for quick feedback. It writes `pipeline_report.md`.
"""
from pathlib import Path
from . import bn_demo, retrieval_demo, planners_demo, llm_demo, rl
import json

OUT_MD = Path(__file__).resolve().parents[2] / "pipeline_report.md"


def run(fast_rl: bool = True):
    # Step 1: BN
    bn_demo.run()
    bn_file = Path(__file__).parent.parent / "bn_results.json"
    top = json.loads(bn_file.read_text())[0]

    # Step 2: Retrieval
    retrieval_demo.run()
    ret_file = Path(__file__).parent.parent / "retrieval_results.json"
    retrieval = json.loads(ret_file.read_text())

    # Step 3: Planners
    planners_demo.run()
    plans_file = Path(__file__).parent.parent / "planners_results.json"
    plans = json.loads(plans_file.read_text())

    # Step 4: LLM prompt/write-up
    llm_demo.run()
    writeup_file = Path(__file__).parent.parent / "llm_writeup.md"

    # Step 5: RL (fast or full)
    if fast_rl:
        agent, returns = rl.train_qlearner(episodes=50, max_budget=5)
        baseline_avg = rl.evaluate_policy(rl.baseline_policy, episodes=20, max_budget=5)
    else:
        agent, returns = rl.train_qlearner(episodes=300, max_budget=5)
        baseline_avg = rl.evaluate_policy(rl.baseline_policy, episodes=100, max_budget=5)

    pipeline = []
    pipeline.append(f"Top hypothesis: {top['id']} - {top['desc']} (posterior={top['posterior']:.3f})")
    pipeline.append("")
    pipeline.append("Retrieved evidence (A* pro):")
    astar_pro = retrieval.get("astar", {}).get("pro")
    pipeline.append(json.dumps(astar_pro, indent=2))
    pipeline.append("")
    pipeline.append("Base plan:")
    pipeline.append(json.dumps(plans.get("base_plan"), indent=2))
    pipeline.append("")
    pipeline.append(f"LLM write-up located at: {writeup_file}")
    pipeline.append("")
    pipeline.append(f"RL baseline avg return: {baseline_avg:.3f}")
    pipeline.append(f"RL recent avg return: {sum(returns[-10:]) / min(10, len(returns)):.3f}")

    OUT_MD.write_text("\n".join(pipeline))
    print("Wrote pipeline report to", OUT_MD)


if __name__ == "__main__":
    run(fast_rl=True)
