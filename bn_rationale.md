# BN Rationale for Selected Hypothesis

This file summarizes the output of the simple BN scoring run (see `src/ai_project/bn_demo.py`).

Top hypothesis (example):
- ID: H1
- Description: Increasing attention heads in multilingual transformers improves multi-step reasoning
- Posterior (P(Promising | signals)): See `bn_results.json` after running the demo.

Why this was selected:
- The BN combines five signals (novelty, evidence_support, theory_support, feasibility, impact).
- H1 scored highly because it has multiple positive signals including novelty, theory support, feasibility, and high potential impact; even if direct prior evidence is mixed, the BN weights favor hypotheses with theoretical backing and feasibility.

Caveats:
- This BN is intentionally simple and assumes conditional independence between signals (Naive-Bayes style). The CPTs are hand-specified and should be calibrated with real meta-analytic data when available.
- The posterior is sensitive to the chosen priors and CPT values (see `bn_cpts.json`).

Next steps:
- Replace hand-specified CPTs with estimated CPTs from meta-analysis or expert elicitation.
- Produce a graphical BN visualization (render `bn_diagram.dot` with Graphviz).
- Use the posterior to seed downstream retrieval and planning steps.
