# Online-Learning Medical Diagnostic System

A local prototype for online ingestion, quality grading, incremental statistics, and Bayesian inference over a disease–symptom knowledge graph.

Built on top of the existing THU_project_copy pipeline, reusing the CursorAI LLM client and CSV-based knowledge graph.

---

## Project Layout

```
THU_project_copy/
├── engine/
│   ├── ingestion.py          # CLI: ingest
│   ├── case_grader.py        # CLI: grade
│   ├── stats_updater.py      # CLI: update
│   ├── lr_calculator.py      # LR+ computation (also callable standalone)
│   ├── disease_retrieval.py  # Symptom→disease index
│   ├── bayesian_inference.py # CLI: infer
│   └── init_demo.py          # One-shot demo data initialiser
│
├── diseases/
│   └── <disease_name>/
│       ├── symptoms_risk.md  # YAML-like: symptom, LR+, support
│       ├── stats.json        # Per-disease symptom counts
│       └── data/
│           ├── raw/          # Original case JSON
│           ├── processed/    # JSON with extracted_symptoms
│           ├── high_quality.jsonl
│           ├── low_quality.jsonl
│           └── uncertain.jsonl
│
├── knowledge_base/
│   ├── symptom_global_stats.json
│   └── disease_case_counts.json
│
├── dataset/data/
│   ├── kg_extension/         # Local KG extension (hyperthyroidism, lung_cancer)
│   │   ├── concepts.csv
│   │   ├── semtypes.csv
│   │   └── relations.csv
│   └── new_data/
│       └── usmle_and_derm_dataset_final_clean.csv
│
├── log/
│   └── app.log
│
└── tests/
    ├── test_grader.py
    └── test_bayesian.py
```

---

## Knowledge Graph Sources

| Source | Path | Purpose |
|--------|------|---------|
| Primary KG | `/home/admin_02/dataset/data/output/final/` | 3 CSV files: concepts, semtypes, relations |
| KG extension | `dataset/data/kg_extension/` | Demo diseases: hyperthyroidism, lung_cancer |
| Case CSV | `dataset/data/new_data/usmle_and_derm_dataset_final_clean.csv` | Clinical case vignettes |

---

## From Zero to Working Inference

### Step 0 – Install dependencies

```bash
cd /home/admin_02/THU_project_copy
pip install -r requirements.txt
```

### Step 1 – Initialise demo data (run once)

```bash
python -m engine.init_demo
```

Appends hyperthyroidism + lung_cancer demo cases to the CSV, seeds stats.json
and generates initial symptoms_risk.md files.

### Step 2 – Ingest cases (creates raw + processed JSON per case)

```bash
# With LLM extraction (requires CursorAI API):
python -m engine.ingestion

# Without LLM (fast, uses only seed stats):
python -m engine.ingestion --no_llm
```

### Step 3 – Grade cases

```bash
# With LLM (uses cached symptoms where available):
python -m engine.case_grader

# Without LLM:
python -m engine.case_grader --no_llm
```

### Step 4 – Update statistics and recompute LR+

```bash
# Trigger update when ≥ 1 new high-quality case exists:
python -m engine.stats_updater --min_new_cases 1
```

### Step 5 – Run Bayesian inference

```bash
# Interactive (with LLM symptom extraction):
python -m engine.bayesian_inference --top_k 5

# Non-interactive with comma-separated symptom names (no LLM needed):
python -m engine.bayesian_inference --no_llm \
  --case "bone_pain, tiredness, weight_loss, weakness"
```

---

## Sample Inference Output

```
Enter the clinical case description
(or comma-separated symptom names when using --no_llm):
> bone_pain, tiredness, weight_loss, weakness

========================================================================
  BAYESIAN INFERENCE RESULTS
========================================================================
  Extracted symptoms : bone_pain, tiredness, weight_loss, weakness

  #   Disease                    Prior   Posterior  Matched Symptoms (LR+)
  ----------------------------------------------------------------------
  1   multiple_myeloma           0.5882   0.9741  bone_pain(7.0), weakness(2.89), tiredness(2.50), weight_loss(1.86)
  2   lung_cancer                0.2059   0.0213  weight_loss(1.67), weakness(1.56), tiredness(1.45)
  3   hyperthyroidism            0.2059   0.0046  weight_loss(1.67), weakness(1.43)
========================================================================
```

---

## CLI Reference

| Command | Description |
|---------|-------------|
| `python -m engine.ingestion [--csv_path P] [--no_llm]` | Ingest cases, extract symptoms |
| `python -m engine.case_grader [--path P] [--no_llm]` | Grade cases HIGH/LOW/UNCERTAIN |
| `python -m engine.stats_updater [--min_new_cases N]` | Incremental stats + LR update |
| `python -m engine.lr_calculator [--disease D] [--alpha A] [--beta B]` | Manual LR recompute |
| `python -m engine.bayesian_inference [--top_k N] [--case T] [--no_llm]` | Disease inference |
| `python -m engine.init_demo` | Seed demo data (run once) |

---

## Grading Rules

| Grade | Conditions |
|-------|-----------|
| **HIGH** | text ≥ 150 chars **AND** disease in KG **AND** ≥ 2 symptoms **AND** mean confidence ≥ 0.70 |
| **LOW** | text < 50 chars **OR** disease not in KG **OR** 0 symptoms extracted |
| **UNCERTAIN** | all other cases |

---

## LR+ Formula (Beta-Binomial Smoothing)

```
p1 = (disease_count + α) / (n_disease + α + β)
p0 = (non_disease_count + α) / (n_non_disease + α + β)
LR = clip(p1 / max(p0, ε), min_lr=0.05, max_lr=50.0)
```

Default: α=1.0, β=1.0, ε=0.01

---

## Running Tests

```bash
cd /home/admin_02/THU_project_copy
python -m pytest tests/ -v
```
