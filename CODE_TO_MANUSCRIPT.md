# Code-to-Manuscript Map

Use this file as the repository-level map between implementation components and the manuscript. Replace the placeholders in the final column with the actual paths after the experiment scripts are added.

| Manuscript component | Required implementation or artifact | Repository path/status |
|---|---|---|
| Chief-complaint disease-system triage | Triage rules or module; unit tests | Core implementation / add exact path |
| HPO symptom extraction and normalization | HPO vocabulary, matching, LOCAL/HPO encoding | Present in core code / add exact path |
| Disease--symptom graph construction | Graph data structure and update logic | Present in core code / add exact path |
| Beta--Binomial-smoothed LR+ | Likelihood-ratio estimation and smoothing | Present in core code / add exact path |
| Bayesian candidate ranking | Candidate scoring, ranking, and tie handling | Present in core code / add exact path |
| LLM-assisted symptom matching | Prompt/template, model configuration, post-processing | Present in core code / add exact path |
| MIMIC internal evaluation | Cohort construction, preprocessing, evaluation script | Add before claiming full reproduction |
| eICU external evaluation | External cohort construction and evaluation script | Add before claiming full reproduction |
| Cosine-RAG comparator | Comparator implementation and fixed configuration | Add before claiming full reproduction |
| Benchmark cases/labels | De-identified case index or reproducible label-generation procedure | Add aggregate or synthetic release |
| Figures 1--12 | Plotting scripts and non-identifying source data | Add exact script/data paths |
| Tables and aggregate metrics | Machine-readable aggregate outputs | Add CSV/JSON files |
| Environment | Dependency lockfile and supported Python version | Add `requirements.txt` or `environment.yml` |

## Minimum mapping standard

Every reported result should be traceable through the following chain:

`manuscript figure/table -> aggregate source file -> evaluation script -> configuration -> authorized dataset`

If a result cannot be linked through this chain, label it as a pre-generated aggregate result and explain how the underlying data are restricted.
