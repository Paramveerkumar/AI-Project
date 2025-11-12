"""
Run retrieval for the top BN hypothesis and save pro/con outputs for BFS and A*.

Produces:
 - retrieval_results.json
 - retrieval_rationale.md

Usage:
    python -m src.ai_project.retrieval_demo
"""
import json
from pathlib import Path
from . import bn_demo
from . import retrieval

OUT_JSON = Path(__file__).parent.parent / "retrieval_results.json"
OUT_RAT = Path(__file__).parent.parent / "retrieval_rationale.md"


def run():
    # ensure BN results exist
    bn_file = Path(__file__).parent.parent / "bn_results.json"
    if not bn_file.exists():
        print("bn_results.json not found; running BN demo to create it...")
        bn_demo.run()
    results = json.loads(bn_file.read_text())
    top = results[0]
    desc = top["desc"]
    print(f"Top BN hypothesis: {top['id']} (posterior={top['posterior']:.3f})")
    # run retrieval
    out = retrieval.retrieve_pro_con(desc, start_id="P1")
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print("Wrote retrieval results to", OUT_JSON)

    # produce a short rationale comparing BFS and A*
    lines = []
    lines.append(f"Retrieval rationale for hypothesis: {top['id']}: {desc}")
    lines.append("")
    lines.append("BFS result (pro):")
    bfs_pro = out["bfs"]["pro"]
    lines.append(json.dumps(bfs_pro, indent=2))
    lines.append("")
    lines.append("A* result (pro):")
    astar_pro = out["astar"]["pro"]
    lines.append(json.dumps(astar_pro, indent=2))
    lines.append("")
    lines.append("BFS result (con):")
    lines.append(json.dumps(out["bfs"]["con"], indent=2))
    lines.append("")
    lines.append("A* result (con):")
    lines.append(json.dumps(out["astar"]["con"], indent=2))
    lines.append("")
    # Simple comparison heuristics
    def present(p):
        return p is not None

    bfs_pro_present = present(bfs_pro)
    astar_pro_present = present(astar_pro)
    lines.append("Comparison:")
    lines.append(f"- BFS found supporting paper: {bfs_pro_present}")
    lines.append(f"- A* found supporting paper: {astar_pro_present}")
    if bfs_pro_present and astar_pro_present:
        lines.append("- Both methods found supporting evidence; prefer A* when venue quality and recency matter.")
    elif astar_pro_present:
        lines.append("- A* found supporting evidence while BFS did not; A* likely has better precision for targeted queries.")
    elif bfs_pro_present:
        lines.append("- BFS found supporting evidence but A* did not; BFS gives better coverage in citation graph exploration.")
    else:
        lines.append("- No supporting evidence found by either method in the toy corpus.")

    OUT_RAT.write_text("\n".join(lines))
    print("Wrote retrieval rationale to", OUT_RAT)


if __name__ == "__main__":
    run()
