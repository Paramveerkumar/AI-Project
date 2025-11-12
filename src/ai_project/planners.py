"""
Simple planners for experiment design.

This module implements:
- A tiny STRIPS-like representation for actions with preconditions and effects.
- A simple GraphPlan-like leveled planner that expands levels until goals are reachable and
  returns a feasible linearization (not a full GraphPlan implementation, but sufficient
  for producing an ordered action sequence with mutex awareness).
- A POP-style planner that returns a base plan and conditional branches (flexible plan).

The implementation is intentionally small and deterministic to serve as a prototype.
"""

from typing import List, Dict, Set, Tuple, Optional


class Action:
    def __init__(self, name: str, pre: Set[str], add: Set[str], delete: Set[str] = None):
        self.name = name
        self.pre = set(pre)
        self.add = set(add)
        self.delete = set(delete or set())

    def __repr__(self):
        return f"Action({self.name})"


def _applicable(action: Action, facts: Set[str]) -> bool:
    return action.pre.issubset(facts)


def graphplan(actions: List[Action], init: Set[str], goals: Set[str], max_levels: int = 10) -> List[str]:
    """Construct a leveled planning graph until goals are reachable or max_levels exceeded.

    Returns a simple linearized plan (list of action names) that achieves the goals when possible.
    For this prototype we greedily select actions that add needed goals.
    """
    levels_facts = [set(init)]
    levels_actions: List[Set[Action]] = []

    for level in range(max_levels):
        available = set(a for a in actions if _applicable(a, levels_facts[-1]))
        levels_actions.append(available)
        new_facts = set(levels_facts[-1])
        for a in available:
            new_facts |= a.add
            new_facts -= a.delete
        if new_facts == levels_facts[-1]:
            # no expansion
            break
        levels_facts.append(new_facts)
        if goals.issubset(new_facts):
            break

    # If goals not satisfied, return empty plan
    if not goals.issubset(levels_facts[-1]):
        return []

    # Backward extraction (greedy): choose actions that provide goal facts
    plan: List[str] = []
    needed = set(goals)
    for lvl in range(len(levels_actions) - 1, -1, -1):
        candidates = [a for a in levels_actions[lvl] if a.add & needed]
        for a in candidates:
            plan.append(a.name)
            needed -= a.add
            needed |= a.pre
        if not needed:
            break

    return list(reversed(plan))


def pop_planner(base_actions: List[Action], condition_threshold: float = 0.03) -> Dict[str, List[str]]:
    """Produce a base linear plan and a POP-style branching plan.

    The base plan is a straightforward ordering. The branches model conditional behavior:
    - if_small_effect: ExpandData -> ReRunPilot -> AnalyzeResults
    - else_proceed: continue to FullRun
    """
    base_order = [a.name for a in base_actions]
    branches = {
        "if_small_effect": ["ExpandData", "ReRunPilot", "AnalyzeResults"],
        "else_proceed": base_order + ["FullRun"]
    }
    return {"base": base_order, "branches": branches}


if __name__ == "__main__":
    # Example usage: define simple actions and run planners
    A = [
        Action("DefineVariables", pre=set(), add={"VariablesDefined"}),
        Action("ChooseDatasets", pre={"VariablesDefined"}, add={"DatasetsChosen"}),
        Action("SelectBaselines", pre={"DatasetsChosen"}, add={"BaselinesSelected"}),
        Action("DesignAblations", pre={"BaselinesSelected"}, add={"AblationsDesigned"}),
        Action("RunPilot", pre={"AblationsDesigned"}, add={"PilotRun"}),
        Action("AnalyzeResults", pre={"PilotRun"}, add={"ResultsAnalyzed"}),
        Action("RiskCheck", pre={"DatasetsChosen"}, add={"RiskChecked"}),
    ]
    init = set()
    goals = {"ResultsAnalyzed"}
    plan = graphplan(A, init, goals)
    print("GraphPlan linearized:", plan)
    print("POP example:", pop_planner(A))
