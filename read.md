ai-research-assistant/
├─ README.md
├─ docs/
│  ├─ bn_design.md
│  ├─ search_design.md
│  ├─ planning_design.md
│  ├─ rl_design.md
│  ├─ prompting_guidelines.md
│  └─ contributing.md
├─ data/
│  ├─ sample_contexts/
│  ├─ corpora_index/        # prebuilt citation/semantic index
│  └─ configs/
├─ src/
│  ├─ bn/
│  │  ├─ bayes_model.py
│  │  ├─ hypotheses.py
│  │  └─ compute_posteriors.py
│  ├─ search/
│  │  ├─ graph.py
│  │  ├─ bfs.py
│  │  ├─ astar.py
│  │  └─ retrieval.py
│  ├─ planning/
│  │  ├─ graphplan.py
│  │  ├─ pop.py
│  │  └─ actions.py
│  ├─ rl/
│  │  ├─ mdp.py
│  │  ├─ q_learning.py
│  │  └─ simulate.py
│  ├─ llm/
│  │  ├─ prompt_builder.py
│  │  ├─ writeup_generator.py
│  │  └─ constraints.py
│  └─ cli.py
├─ tests/
│  ├─ test_bn.py
│  ├─ test_search.py
│  ├─ test_planning.py
│  ├─ test_rl.py
│  └─ test_llm.py
└─ examples/
   ├─ example_run.ipynb
   └─ context_multilingual_reasoning.json
