Planning for hypothesis: H1 - Increasing attention heads in multilingual transformers improves multi-step reasoning

Base plan (GraphPlan linearization):
['DefineVariables', 'ChooseDatasets', 'SelectBaselines', 'DesignAblations', 'RunPilot', 'AnalyzeResults']

POP plan (branches):
{'base': ['DefineVariables', 'ChooseDatasets', 'SelectBaselines', 'DesignAblations', 'RunPilot', 'AnalyzeResults', 'RiskCheck'], 'branches': {'if_small_effect': ['ExpandData', 'ReRunPilot', 'AnalyzeResults'], 'else_proceed': ['DefineVariables', 'ChooseDatasets', 'SelectBaselines', 'DesignAblations', 'RunPilot', 'AnalyzeResults', 'RiskCheck', 'FullRun']}}

Rationale: Use POP branch 'if_small_effect' when pilot effect size < tau; this allows expanding data or running more seeds before committing to full run.