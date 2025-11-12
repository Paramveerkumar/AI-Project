from src.ai_project import llm_prompt
import json
from pathlib import Path


def test_prompt_contains_bn_and_citations():
    # prepare fake inputs
    bn_top = {"id": "H1", "desc": "Test hypothesis", "posterior": 0.9, "signals": {}}
    retrieval = {"bfs": {"pro": {"id": "P1", "title": "T1", "venue": "V", "year": 2023}}, "astar": {"con": {"id": "P2", "title": "T2", "venue": "V2", "year": 2022}}}
    prompt = llm_prompt.generate_prompt(bn_top, retrieval)
    assert "BN_posterior" in prompt
    assert "[CITATION: P1]" in prompt or "P1" in prompt


def test_deterministic_writeup_includes_placeholders(tmp_path):
    bn_top = {"id": "H1", "desc": "Test hypothesis", "posterior": 0.9, "signals": {}}
    retrieval = {"bfs": {"pro": None}, "astar": {"pro": {"id": "P1", "title": "T1", "venue": "V", "year": 2023}, "con": {"id": "P2", "title": "T2", "venue": "V2", "year": 2022}}}
    writeup = llm_prompt.deterministic_writeup(bn_top, retrieval)
    assert "# Hypothesis:" in writeup
    assert "[CITATION: P1]" in writeup
