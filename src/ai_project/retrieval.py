"""
Retrieval module: implements BFS over a citation graph (uninformed) and an A* style search
using a heuristic that combines embedding-similarity (placeholder), venue quality, and recency.

This is a scaffold: embedding similarity is approximated with a simple keyword overlap score.
"""
from typing import List, Dict, Callable, Tuple, Optional
import json
from pathlib import Path
import math
import numpy as np
from . import embeddings

PAPERS_PATH = Path(__file__).resolve().parents[2] / "example_papers.json"

def load_papers() -> Dict[str, Dict]:
    data = json.loads(PAPERS_PATH.read_text())
    return {p["id"]: p for p in data}

def bfs_papers(start_id: str, goal_test: Callable[[Dict], bool], max_steps=100) -> List[str]:
    from collections import deque
    papers = load_papers()
    q = deque([[start_id]])
    visited = set([start_id])
    steps = 0
    while q and steps < max_steps:
        path = q.popleft()
        node = path[-1]
        paper = papers.get(node)
        if paper is None:
            steps += 1
            continue
        if goal_test(paper):
            return path
        for nei in paper.get("citations", []):
            if nei not in visited:
                visited.add(nei)
                q.append(path + [nei])
        steps += 1
    return []

def keyword_score(text: str, query: str) -> float:
    # crude keyword overlap
    tset = set(text.lower().split())
    qset = set(query.lower().split())
    if not qset:
        return 0.0
    return len(tset & qset) / len(qset)

def _ensure_embeddings_loaded():
    PAPERS_PATH = Path(__file__).resolve().parents[2] / "example_papers.json"
    try:
        ids, vecs = embeddings.load_embeddings(PAPERS_PATH)
        return ids, vecs
    except Exception:
        return None, None


def top_k_rank(query: str, k: int = 3) -> List[Dict]:
    """Return top-k papers by embedding cosine similarity for the query. Falls back to keyword ranking if embeddings missing."""
    PAPERS_PATH = Path(__file__).resolve().parents[2] / "example_papers.json"
    papers = load_papers()
    ids, vecs = _ensure_embeddings_loaded()
    if ids is None:
        # fallback: keyword overlap on title+abstract
        scores = []
        for pid, p in papers.items():
            sc = keyword_score(p.get("title", "") + " " + p.get("abstract", ""), query)
            scores.append((sc, p))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [p for s, p in scores[:k]]
    # compute query embedding
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return []
    model = SentenceTransformer(embeddings.MODEL_NAME)
    qvec = model.encode([query], convert_to_numpy=True)[0]
    # compute cosine similarities
    sims = [embeddings.cosine_sim(qvec, v) for v in vecs]
    idxs = np.argsort(sims)[::-1][:k]
    results = []
    for i in idxs:
        pid = ids[i]
        results.append(papers.get(pid))
    return results

def heuristic(paper: Dict, query: str) -> float:
    # combine embedding-like similarity (keyword overlap), venue quality, and recency penalty
    sim = keyword_score(paper.get("abstract", "") + " " + paper.get("title", ""), query)
    PAPERS_PATH = Path(__file__).resolve().parents[2] / "example_papers.json"
    ids, vecs = _ensure_embeddings_loaded()
    sim = None
    if ids is not None:
        # compute embedding similarity between query and this paper
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(embeddings.MODEL_NAME)
            qvec = model.encode([query], convert_to_numpy=True)[0]
            # find index
            try:
                idx = list(ids).index(paper.get("id"))
                sim = embeddings.cosine_sim(qvec, vecs[idx])
            except ValueError:
                sim = keyword_score(paper.get("abstract", "") + " " + paper.get("title", ""), query)
        except Exception:
            sim = keyword_score(paper.get("abstract", "") + " " + paper.get("title", ""), query)
    else:
        sim = keyword_score(paper.get("abstract", "") + " " + paper.get("title", ""), query)
    venue = paper.get("venue_quality", 3.0)
    recency = max(0, 1 - (2025 - paper.get("year", 2025)) * 0.05)
    # We want lower heuristic for better candidates (A*). So invert similarity and venue.
    score = (1 - sim) * 0.6 + (1 - (venue / 5.0)) * 0.3 + (1 - recency) * 0.1
    return score

def astar_papers(start_id: str, goal_test: Callable[[Dict], bool], query: str) -> List[str]:
    import heapq
    papers = load_papers()
    start = papers.get(start_id)
    if start is None:
        return []
    frontier = [(heuristic(start, query), [start_id])]
    visited = set()
    while frontier:
        _, path = heapq.heappop(frontier)
        node = path[-1]
        paper = papers.get(node)
        if paper is None:
            continue
        if goal_test(paper):
            return path
        if node in visited:
            continue
        visited.add(node)
        for nei in paper.get("citations", []):
            if nei in visited:
                continue
            nei_p = papers.get(nei)
            if nei_p is None:
                continue
            new_path = path + [nei]
            cost = len(new_path) + heuristic(nei_p, query)
            heapq.heappush(frontier, (cost, new_path))
    return []

def retrieve_pro_con(hypothesis_desc: str, start_id: str = "P1") -> Dict[str, Dict]:
    """Return top supporting and contradicting papers (one each) for the hypothesis.
    This uses both BFS and A* and compares results.
    """
    papers = load_papers()
    # goal_test for supporting: contain keywords from hypothesis
    def supports(p):
        txt = (p.get("title", "") + " " + p.get("abstract", "")).lower()
        return any(w.lower() in txt for w in hypothesis_desc.split())

    bfs_path = bfs_papers(start_id, lambda p: supports(p))
    astar_path = astar_papers(start_id, lambda p: supports(p), hypothesis_desc)

    def choose_top(path):
        for pid in reversed(path):
            if pid in papers:
                return papers[pid]
        return None

    bfs_top = choose_top(bfs_path)
    astar_top = choose_top(astar_path)

    # For contradiction, pick a paper that contains 'mixed' or 'no improvement' heuristically
    def contradicts(p):
        txt = (p.get("title", "") + " " + p.get("abstract", "")).lower()
        return "mixed" in txt or "no improvement" in txt or "variance" in txt

    bfs_con = bfs_papers(start_id, lambda p: contradicts(p))
    astar_con = astar_papers(start_id, lambda p: contradicts(p), hypothesis_desc)
    bfs_con_top = choose_top(bfs_con)
    astar_con_top = choose_top(astar_con)

    return {
        "bfs": {"pro": bfs_top, "con": bfs_con_top, "path_pro": bfs_path, "path_con": bfs_con},
        "astar": {"pro": astar_top, "con": astar_con_top, "path_pro": astar_path, "path_con": astar_con},
    }

if __name__ == "__main__":
    out = retrieve_pro_con("Increasing attention heads improves reasoning")
    import pprint
    pprint.pprint(out)
