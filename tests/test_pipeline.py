from src.ai_project import pipeline
from pathlib import Path


def test_pipeline_fast_run(tmp_path):
    # run a fast end-to-end pipeline (uses fast RL)
    pipeline.run(fast_rl=True)
    out = Path.cwd() / "pipeline_report.md"
    assert out.exists()
    text = out.read_text()
    assert "Top hypothesis" in text
