# Medical Diagnostic Knowledge Graph with Online Learning

A Bayesian disease-symptom knowledge graph that learns continuously from clinical case evidence. The system extracts disease-symptom relations from case vignettes using an LLM, accumulates them as statistical evidence, and computes Likelihood Ratio (LR+) edge weights that drive probabilistic differential diagnosis.

---

## How It Works

```
Clinical Cases (CSV)
        │
        ▼
┌───────────────┐
│  Loader/Grader │  LLM grades each case HIGH / UNCERTAIN / LOW
│               │  Only HIGH-quality cases enter the queue
└───────┬───────┘
        │  extraction_queue (PostgreSQL)
        ▼
┌───────────────┐
│   Pipeline    │  LLM extracts which symptoms appear in each case
│               │  Accumulates disease_count / non_disease_count per edge
│               │  Recomputes LR+ with Beta-Binomial smoothing
└───────┬───────┘
        │  edges_symptom (PostgreSQL)
        ▼
┌───────────────┐
│   Inference   │  Given observed symptoms, computes Bayesian posterior
│               │  P(disease | symptoms) for every candidate disease
└───────────────┘
```

---

## Architecture

```
engine/
├── db/
│   ├── db_config.py              # Connection pool, get_cursor() context manager
│   ├── schema.sql                # Full PostgreSQL schema
│   └── migrate_json_to_db.py     # One-time migration: relation/ JSONs → DB
│
├── loader_grader/
│   ├── loader_grader.py          # CLI entry point: load CSV, grade, queue
│   ├── llm_client_grade.py       # LLM client for HIGH/UNCERTAIN/LOW grading
│   └── evidence_sources/
│       ├── base_source.py        # Abstract evidence source interface
│       └── usmle_source.py       # USMLE CSV loader and pre-filter
│
├── pipeline/
│   ├── run_pipeline.py           # CLI entry point: extract → process → update LR+
│   ├── sync_disease_files.py     # Syncs DB state → diseases/<id>/stats.json + .md
│   ├── module1_relation_extraction/
│   │   ├── extractor.py          # Processes extraction_queue via LLM
│   │   ├── concept_matcher.py    # Fuzzy disease/symptom name → concept_id
│   │   └── llm_client.py         # Gemini client for symptom matching
│   ├── module2_evidence_processing/
│   │   └── processor.py          # Converts relations to evidence records (delta=1)
│   ├── module3_bayesian_engine/
│   │   └── updater.py            # Computes LR+ via Beta-Binomial smoothing
│   └── module4_graph_manager/
│       └── manager.py            # DB read/write for edges, evidence, history
│
├── inference/
│   ├── bayesian_inference.py     # CLI: symptom → ranked differential diagnosis
│   ├── disease_retrieval.py      # DiseaseIndex: retrieves candidate diseases
│   └── ingestion.py              # KnowledgeGraph loader, SymptomExtractor
│
└── log/
    └── app.log
```

---

## Database Schema

Six tables in PostgreSQL:

| Table | Purpose |
|---|---|
| `concepts` | Disease (ICD-10) and symptom (HPO / LOCAL) entities |
| `edges_symptom` | Disease-symptom edges with `disease_count`, `non_disease_count`, `lr_plus` |
| `disease_case_counts` | Total case count per disease (used as LR+ denominator) |
| `evidence_records` | Full provenance trail: one row per confirmed symptom occurrence |
| `update_history` | Audit log of every LR+ change |
| `extraction_queue` | Processing queue with statuses: `PENDING` → `IN_PROCESSING` → `COMPLETED` / `FAILED` / `SKIPPED` |

Concepts are identified by **stable codes**:
- Diseases → ICD-10 prefix (e.g. `C34`, `E05`, `A23`)
- Symptoms → HPO code (e.g. `HP:0002014`) or `LOCAL:<name>` when no HPO match exists

---

## LR+ Formula

Each disease-symptom edge stores a Likelihood Ratio (LR+) computed with Beta-Binomial smoothing:

```
p1  = (disease_count     + α) / (n_disease     + α + β)
p0  = (non_disease_count + α) / (n_non_disease + α + β)
LR+ = clip(p1 / max(p0, ε),  min=0.05,  max=50.0)
```

**Parameters** (defaults): `α = β = 1.0`, `ε = 0.01`

- `p1` — smoothed probability that symptom S appears **given disease D** (sensitivity)
- `p0` — smoothed probability that symptom S appears **given any other disease** (false-positive rate)
- `non_disease_count` is accumulated from cases of *other* diseases in the same batch where the same symptom was observed, giving a genuine cross-disease specificity signal

**Bayesian posterior update** at inference time:

```
prior      = disease_case_count / total_cases   (floor = 1e-4)
prior_odds = prior / (1 − prior)
post_odds  = prior_odds × ∏ LR+(symptom_i)   for each matched symptom
post_prob  = post_odds / (1 + post_odds)
```

---

## Prerequisites

- Python 3.10+
- PostgreSQL 12+ (listening on port 5433 by default)
- A Gemini API key (accessed via the OpenAI-compatible endpoint)

---

## Setup

### 1. Install dependencies

```bash
cd THU_project
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and fill in your credentials
```

Required fields:

```
DB_HOST=localhost
DB_PORT=5433
DB_NAME=dcmkg
DB_USER=postgres
DB_PASSWORD=your_password
```

The LLM API key is configured separately in `engine/pipeline/module1_relation_extraction/llm_client.py` and `engine/loader_grader/llm_client_grade.py`.

### 3. Create the database and load seed data

```bash
# Create the schema and load seed knowledge graph from relation/ JSONs
cd engine
python db/migrate_json_to_db.py
```

This reads the 12 clinical symptom JSONs in `relation/` to populate the `concepts` and `edges_symptom` tables with initial graph topology (neutral LR+ = 1.0).

---

## Usage

### Step 1 — Grade and queue cases

Reads the case CSV, grades each case with the LLM (HIGH / UNCERTAIN / LOW), and inserts qualifying cases into `extraction_queue`.

```bash
cd engine
python -m loader_grader.loader_grader
```

Only diseases that accumulate **≥ 5 HIGH-quality cases** (configurable via `--grade-threshold`) are queued for relation extraction. Previously graded cases are skipped via a local cache (`dataset/data/new_data/grade_cache.json`).

Flags:

| Flag | Default | Description |
|---|---|---|
| `--csv-path` | `dataset/data/new_data/dataset_final.csv` | Input case CSV |
| `--grade-threshold` | `5` | Min HIGH cases per disease before queuing |
| `--requeue` | off | Hard reset: drop and rebuild the entire DB from scratch |

### Step 2 — Run the learning pipeline

Processes `PENDING` cases from `extraction_queue`, extracts disease-symptom relations via LLM, and updates LR+ edge weights in PostgreSQL.

```bash
cd engine
python -m pipeline.run_pipeline
```

**Processing one batch (default 100 cases):**

```bash
python -m pipeline.run_pipeline --batch-size 100
```

**Continuous mode — keep processing until fewer than `--batch-size` cases remain:**

```bash
python -m pipeline.run_pipeline --continuous
python -m pipeline.run_pipeline --continuous --batch-size 50
```

Each batch is fully committed (LR updated, cases marked `COMPLETED`) before the next batch starts. If the process is interrupted at any point, cases left in `IN_PROCESSING` status are automatically recovered to `PENDING` on the next run.

**Reset and re-learn from scratch (keeps graph topology, clears all learned weights):**

```bash
python -m pipeline.run_pipeline --requeue --continuous
```

All flags:

| Flag | Default | Description |
|---|---|---|
| `--batch-size` | `100` | Cases processed per pipeline run |
| `--max-cases` | all | Cap on cases processed in a single run |
| `--continuous` | off | Loop until fewer than `--batch-size` PENDING remain |
| `--no-provenance` | off | Skip provenance JSON export |
| `--requeue` | off | Soft reset: clear learned weights, re-queue all cases |

### Step 3 — Run inference

Given a clinical case description (or a comma-separated symptom list), returns a ranked differential diagnosis with prior and posterior probabilities.

```bash
cd engine
python -m inference.bayesian_inference --top_k 5
```

Interactive mode (prompts for input):

```
Enter the clinical case description:
> A 55-year-old man with persistent cough, hemoptysis, and weight loss for 3 months.

========================================================================
  BAYESIAN INFERENCE RESULTS
========================================================================
  Extracted symptom IDs : HP:0012735, HP:0002105, HP:0001824

  #   Disease (ICD-10)                         Prior   Posterior  Matched Symptoms (LR+)
  ─────────────────────────────────────────────────────────────────────────────────────────
  1   lung_cancer (C34)                        0.0560    0.9312   HP:0012735(22.4), HP:0002105(18.6), HP:0001824(9.1)
  2   tuberculosis (A15)                       0.0480    0.0521   HP:0012735(4.2), HP:0001824(3.8)
  3   brucellosis (A23)                        0.4720    0.0167   HP:0001824(2.1)
========================================================================
```

Non-interactive mode:

```bash
python -m inference.bayesian_inference \
  --case "bone_pain, fatigue, back_pain, weight_loss" \
  --top_k 3
```

---

## Crash Recovery

The pipeline uses a three-status queue protocol to guarantee consistency after any interruption (exception, `Ctrl+C`, OOM, etc.):

1. Cases are marked **`IN_PROCESSING`** at the start of extraction (batch-level, single transaction)
2. Individual errors mark cases **`FAILED`** or **`SKIPPED`** immediately
3. Successfully extracted cases are marked **`COMPLETED`** only after LR+ weights are committed to the DB
4. On startup, any leftover `IN_PROCESSING` cases are reset to **`PENDING`** so they are retried on the next run

This ensures that completed batches are never lost and no case is silently dropped due to a mid-run failure.

---

## Running Tests

```bash
cd THU_project
python -m pytest tests/ -v
```

Tests cover:
- `tests/test_bayesian.py` — `compute_posterior`, `LRUpdater.compute_lr`, `DiseaseIndex` (mocked DB)
- `tests/test_grader.py` — LLM grading client and `case_grade()` (all mocked)

---

## Project Layout

```
THU_project/
├── .env                          # DB credentials (not committed — see .env.example)
├── requirements.txt
├── README.md
│
├── dataset/
│   └── data/new_data/
│       └── dataset_final.csv     # Clinical case vignettes (input to loader_grader)
│
├── relation/                     # Seed knowledge graph: 12 disease-symptom JSONs
│   ├── A00_cholera_clinical_symptoms.json
│   ├── A23_brucellosis_clinical_symptoms.json
│   └── ...
│
├── diseases/                     # Generated output (do not commit)
│   └── <ICD-10>/
│       ├── stats.json            # Per-disease symptom counts (synced from DB)
│       ├── symptoms_risk.md      # Human-readable LR+ profile
│       └── provenance.json       # Full evidence trail per symptom
│
├── engine/                       # All source code (see Architecture section)
│
└── tests/
    ├── test_bayesian.py
    └── test_grader.py
```

---

## Covered Diseases (current seed data)

| ICD-10 | Disease |
|---|---|
| A00 | Cholera |
| A01 | Typhoid fever |
| A03 | Shigellosis |
| A04 | Plague / Yersinia infections |
| A06 | Amebiasis |
| A15 | Tuberculosis |
| A21 | Tularemia |
| A22 | Anthrax |
| A23 | Brucellosis |
| C34 | Lung cancer |
| C90 | Multiple myeloma |
| E05 | Hyperthyroidism |

