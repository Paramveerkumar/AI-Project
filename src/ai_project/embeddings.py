"""
Embedding adapter using sentence-transformers. Caches corpus embeddings to disk.
"""
from typing import Dict, List, Tuple
from pathlib import Path
import json
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
CACHE_FILE = Path(__file__).resolve().parents[2] / "embeddings.npz"


def _load_corpus(papers_path: Path) -> List[Dict]:
    data = json.loads(papers_path.read_text())
    return data


def compute_and_cache_embeddings(papers_path: Path):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise
    papers = _load_corpus(papers_path)
    texts = [(p["id"], p.get("title", "") + " " + p.get("abstract", "")) for p in papers]
    model = SentenceTransformer(MODEL_NAME)
    docs = [t[1] for t in texts]
    vecs = model.encode(docs, convert_to_numpy=True)
    ids = [t[0] for t in texts]
    np.savez_compressed(CACHE_FILE, ids=np.array(ids, dtype='<U10'), vecs=vecs)
    return ids, vecs


def load_embeddings(papers_path: Path) -> Tuple[List[str], np.ndarray]:
    # return (ids, vecs)
    if CACHE_FILE.exists():
        data = np.load(CACHE_FILE)
        ids = data["ids"].tolist()
        vecs = data["vecs"]
        return ids, vecs
    else:
        return compute_and_cache_embeddings(papers_path)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


if __name__ == "__main__":
    # quick test: compute embeddings for example_papers.json
    from pathlib import Path
    papers_path = Path(__file__).resolve().parents[2] / "example_papers.json"
    ids, vecs = compute_and_cache_embeddings(papers_path)
    print("Computed embeddings for", len(ids))
