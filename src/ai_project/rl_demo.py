"""
Train a Q-Learning agent on the experiment MDP and compare to a fixed baseline.
Writes `rl_results.json` and `rl_rationale.md` in the repo root.
"""
import json
from pathlib import Path
from . import rl

OUT_JSON = Path(__file__).parent.parent / "rl_results.json"
OUT_RAT = Path(__file__).parent.parent / "rl_rationale.md"


def run():
    agent, returns = rl.train_qlearner(episodes=300, max_budget=5)
    avg_recent = sum(returns[-20:]) / 20 if len(returns) >= 20 else sum(returns) / len(returns)
    baseline_avg = rl.evaluate_policy(rl.baseline_policy, episodes=100, max_budget=5)
    OUT_JSON.write_text(json.dumps({"q_returns": returns, "q_avg_recent": avg_recent, "baseline_avg": baseline_avg}, indent=2))
    lines = []
    lines.append("RL Results")
    lines.append("")
    lines.append(f"Q-learner average return (recent) = {avg_recent:.3f}")
    lines.append(f"Baseline average return = {baseline_avg:.3f}")
    if avg_recent > baseline_avg:
        lines.append("")
        lines.append("Interpretation: Q-learner learned to prioritize actions that trade off information gain and cost more effectively than the naive baseline.")
    else:
        lines.append("")
        lines.append("Interpretation: Baseline performs as well or better on this toy MDP; consider richer state features or more episodes for training.")
    OUT_RAT.write_text("\n".join(lines))
    print("Wrote RL results to", OUT_JSON)
    print("Wrote RL rationale to", OUT_RAT)


if __name__ == "__main__":
    run()
