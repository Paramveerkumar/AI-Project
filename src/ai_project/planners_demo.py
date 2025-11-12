"""
Run GraphPlan and POP planners for the top BN hypothesis and save results.
Produces `planners_results.json` and `planners_rationale.md` in the repo root.
"""
import json
from pathlib import Path
from . import bn_demo
from . import planners

OUT_JSON = Path(__file__).parent.parent / "planners_results.json"
OUT_RAT = Path(__file__).parent.parent / "planners_rationale.md"


def run():
    bn_file = Path(__file__).parent.parent / "bn_results.json"
    if not bn_file.exists():
        bn_demo.run()
    top = json.loads(bn_file.read_text())[0]
    # define actions
    A = [
        planners.Action("DefineVariables", pre=set(), add={"VariablesDefined"}),
        planners.Action("ChooseDatasets", pre={"VariablesDefined"}, add={"DatasetsChosen"}),
        planners.Action("SelectBaselines", pre={"DatasetsChosen"}, add={"BaselinesSelected"}),
        planners.Action("DesignAblations", pre={"BaselinesSelected"}, add={"AblationsDesigned"}),
        planners.Action("RunPilot", pre={"AblationsDesigned"}, add={"PilotRun"}),
        planners.Action("AnalyzeResults", pre={"PilotRun"}, add={"ResultsAnalyzed"}),
        planners.Action("RiskCheck", pre={"DatasetsChosen"}, add={"RiskChecked"}),
    ]
    init = set()
    goals = {"ResultsAnalyzed"}
    base_plan = planners.graphplan(A, init, goals)
    pop = planners.pop_planner(A)
    OUT_JSON.write_text(json.dumps({"base_plan": base_plan, "pop": pop}, indent=2))

    lines = []
    lines.append(f"Planning for hypothesis: {top['id']} - {top['desc']}")
    lines.append("")
    lines.append("Base plan (GraphPlan linearization):")
    lines.append(str(base_plan))
    lines.append("")
    lines.append("POP plan (branches):")
    lines.append(str(pop))
    lines.append("")
    lines.append("Rationale: Use POP branch 'if_small_effect' when pilot effect size < tau; this allows expanding data or running more seeds before committing to full run.")
    OUT_RAT.write_text("\n".join(lines))
    print("Wrote planners results to", OUT_JSON)
    print("Wrote planners rationale to", OUT_RAT)


if __name__ == "__main__":
    run()
