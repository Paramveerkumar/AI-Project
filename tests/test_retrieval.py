from src.ai_project import retrieval


def test_load_papers():
    papers = retrieval.load_papers()
    assert isinstance(papers, dict)
    assert "P1" in papers


def test_bfs_find_p2_from_p1():
    path = retrieval.bfs_papers("P1", lambda p: p.get("id") == "P2")
    assert path and path[-1] == "P2"


def test_astar_returns_path():
    path = retrieval.astar_papers("P1", lambda p: p.get("id") == "P3", "theoretical sparsity")
    assert path and path[-1] == "P3"
