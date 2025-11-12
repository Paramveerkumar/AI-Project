import pytest
pytest.importorskip("sentence_transformers")

from src.ai_project import retrieval


def test_top_k_rank_returns_results():
    results = retrieval.top_k_rank("attention heads reasoning", k=2)
    assert isinstance(results, list)
    assert len(results) <= 2
    # results should be paper dicts if found
    if results:
        assert "id" in results[0]
