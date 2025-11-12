from src.ai_project import planners


def test_graphplan_basic():
    A = [
        planners.Action("A", pre=set(), add={"a"}),
        planners.Action("B", pre={"a"}, add={"b"}),
        planners.Action("C", pre={"b"}, add={"c"}),
    ]
    plan = planners.graphplan(A, init=set(), goals={"c"})
    assert plan == ["A", "B", "C"]


def test_graphplan_unreachable():
    A = [planners.Action("A", pre={"x"}, add={"a"})]
    plan = planners.graphplan(A, init=set(), goals={"a"})
    assert plan == []


def test_pop_planner_branches():
    A = [planners.Action("Define", pre=set(), add={"d"})]
    pop = planners.pop_planner(A)
    assert "if_small_effect" in pop["branches"]
