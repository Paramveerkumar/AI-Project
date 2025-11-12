import pytest
from src.ai_project import bn


def test_cpt_table_contains_keys():
    s = bn.formatted_cpt_table()
    assert "novelty" in s
    assert "Prior P(Promising)" in s


def test_posterior_monotonicity():
    # If we flip all signals to True, posterior should increase
    all_false = {k: False for k in bn.CPTS.keys()}
    all_true = {k: True for k in bn.CPTS.keys()}
    p_false = bn.posterior_promising(all_false)
    p_true = bn.posterior_promising(all_true)
    assert p_true > p_false


def test_sample_values():
    sample = {
        "novelty": True,
        "evidence_support": False,
        "theory_support": True,
        "feasibility": True,
        "impact": True,
    }
    p = bn.posterior_promising(sample)
    assert 0 <= p <= 1
    # Sanity: expect moderate-to-high posterior
    assert p > 0.2
