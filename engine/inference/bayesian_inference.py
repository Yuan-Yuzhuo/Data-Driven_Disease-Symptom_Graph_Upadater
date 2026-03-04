"""
engine/bayesian_inference.py – Bayesian posterior disease inference.

CLI:
    python -m engine.bayesian_inference [--top_k N] [--case "text"] [--no_llm]

Pipeline
--------
1. Obtain case text (--case argument or interactive prompt).
2. Extract symptoms via SymptomExtractor (or parse comma-list with --no_llm).
3. Retrieve top-k candidate diseases using DiseaseIndex (additive LR scoring).
4. For each candidate compute posterior probability via Bayesian odds update.
5. Print a formatted result table.

Bayesian update
---------------
  prior      = disease_case_counts[d] / total_cases  (floor = PRIOR_FLOOR)
  prior_odds = prior / (1 − prior)
  post_odds  = prior_odds × ∏ LR_i   for each matched symptom
  post_prob  = post_odds / (1 + post_odds)

Both LR+ values and disease case counts are read directly from PostgreSQL,
so inference always reflects the latest state of the pipeline's online
learning without any file-sync step.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.ingestion import LOG_DIR, KnowledgeGraph, SymptomExtractor, normalize_name
from inference.disease_retrieval import DiseaseIndex
from db.db_config import get_cursor

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("bayesian_inference")

# Minimum prior probability (prevents P(D)=0 when disease has no cases yet)
PRIOR_FLOOR = 1e-4


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_disease_names() -> Dict[str, str]:
    """Load disease concept_id → display name from PostgreSQL concepts table."""
    names: Dict[str, str] = {}
    try:
        with get_cursor(commit=False) as cursor:
            cursor.execute("""
                SELECT concept_id, name
                FROM   concepts
                WHERE  type LIKE '%Disease%'
                   OR  type LIKE '%Syndrome%'
                   OR  type LIKE '%Pathologic Function%'
            """)
            for concept_id, name in cursor.fetchall():
                names[concept_id] = name
    except Exception as e:
        logger.warning("Could not load disease names from DB: %s", e)
    return names


def _load_disease_counts() -> Dict[str, int]:
    """Load disease case counts from PostgreSQL disease_case_counts table.

    Returns {disease_id: case_count}.  Falls back to an empty dict if the
    table does not yet exist or is empty (prior will use PRIOR_FLOOR).
    """
    counts: Dict[str, int] = {}
    try:
        with get_cursor(commit=False) as cursor:
            cursor.execute("""
                SELECT disease_id, case_count
                FROM   disease_case_counts
            """)
            for disease_id, count in cursor.fetchall():
                counts[disease_id] = int(count)
    except Exception as e:
        logger.warning("Could not load disease counts from DB: %s", e)
    return counts


# ── Bayesian computation ──────────────────────────────────────────────────────

def compute_posterior(
    disease_id:     str,
    matched_lr:     Dict[str, float],
    disease_counts: Dict[str, int],
) -> Tuple[float, float, float]:
    """Compute prior, prior_odds, and posterior_probability for one disease.

    Parameters
    ----------
    disease_id     : disease concept_id (ICD-10 code)
    matched_lr     : {symptom_id: lr_value} for symptoms present in the case
    disease_counts : {disease_id: case_count} loaded from PostgreSQL

    Returns
    -------
    (prior, prior_odds, posterior_probability)
    """
    total_cases = max(sum(disease_counts.values()), 1)
    raw_prior   = disease_counts.get(disease_id, 0) / total_cases
    prior       = max(PRIOR_FLOOR, min(raw_prior, 1.0 - PRIOR_FLOOR))
    prior_odds  = prior / (1.0 - prior)

    # Product of LR+ values across all matched symptoms
    lr_product = 1.0
    for lr in matched_lr.values():
        lr_product *= lr

    posterior_odds = prior_odds * lr_product
    posterior_prob = posterior_odds / (1.0 + posterior_odds)

    return prior, prior_odds, posterior_prob


# ── main inference pipeline ───────────────────────────────────────────────────

def run_inference(
    case_text: str,
    top_k:     int  = 5,
) -> Tuple[List[str], List[Dict]]:
    """Run the full inference pipeline.

    Returns
    -------
    (symptom_ids, results)  where *results* is a list of dicts sorted by
    posterior_probability (descending), each containing:
        disease, prior, prior_odds, posterior_probability, matched_symptoms
    """
    kg    = KnowledgeGraph()
    kg.load()
    index = DiseaseIndex()
    index.load()

    # ── symptom extraction ────────────────────────────────────────────────────

    extractor   = SymptomExtractor(kg)
    sym_details = extractor.extract_all(case_text)
    # Use concept_ids (HPO/LOCAL codes) as the index keys
    symptom_ids = [s["concept_id"] for s in sym_details]
    logger.info("Symptom extraction details: %s", sym_details)

    logger.info("Extracted symptom_ids: %s", symptom_ids)

    if not symptom_ids:
        logger.warning("No symptoms extracted.")
        return symptom_ids, []

    # ── candidate retrieval (additive LR scoring) ──────────────────────────────
    # Over-fetch so that after posterior ranking we still have top_k
    candidates = index.retrieve_top_k(symptom_ids, top_k=top_k * 3)

    disease_counts: Dict[str, int] = _load_disease_counts()
    disease_names:  Dict[str, str] = _load_disease_names()

    # ── Bayesian posterior for each candidate ─────────────────────────────────
    results: List[Dict] = []
    for disease_id, _, matched_lr in candidates:
        if not matched_lr:
            continue
        prior, prior_odds, posterior_prob = compute_posterior(
            disease_id, matched_lr, disease_counts
        )
        results.append({
            "disease":              disease_id,
            "disease_name":         disease_names.get(disease_id, ""),
            "prior":                round(prior,          4),
            "prior_odds":           round(prior_odds,     4),
            "posterior_probability": round(posterior_prob, 4),
            "matched_symptoms":     {
                sym: round(lr, 3) for sym, lr in matched_lr.items()
            },
        })

    results.sort(key=lambda x: -x["posterior_probability"])
    return symptom_ids, results[:top_k]


# ── display ───────────────────────────────────────────────────────────────────

def print_results(symptom_ids: List[str], results: List[Dict]) -> None:
    """Pretty-print the inference results table."""
    print("\n" + "=" * 72)
    print("  BAYESIAN INFERENCE RESULTS")
    print("=" * 72)
    print(f"  Extracted symptom IDs : {', '.join(symptom_ids) or '(none)'}")
    print()

    if not results:
        print("  No candidates found.")
        print("  Tip: run the pipeline first to populate the knowledge graph.")
        print("=" * 72)
        return

    # Header
    print(f"  {'#':<3} {'Disease (ICD-10)':<40} {'Prior':>8} {'Posterior':>10}  "
          f"Matched Symptoms (LR+)")
    print("  " + "-" * 84)

    for i, r in enumerate(results, 1):
        name     = r.get("disease_name", "")
        code     = r["disease"]
        label    = f"{name} ({code})" if name else code
        if len(label) > 40:
            label = label[:37] + "..."
        sym_str = ", ".join(
            f"{s}({lr})"
            for s, lr in sorted(r["matched_symptoms"].items(), key=lambda x: -x[1])
        )
        print(
            f"  {i:<3} {label:<40} {r['prior']:>8.4f} "
            f"{r['posterior_probability']:>10.4f}  {sym_str}"
        )

    print("=" * 86)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Bayesian disease inference from a clinical case description."
    )
    p.add_argument(
        "--top_k", type=int, default=5,
        help="Number of top diseases to return (default 5)",
    )
    p.add_argument(
        "--case", type=str, default=None,
        help="Case text.  If omitted, you will be prompted interactively.",
    )

    args = p.parse_args()

    logger.info("=" * 60)
    logger.info(
        "bayesian_inference start  top_k=%d",
        args.top_k
    )

    if args.case:
        case_text = args.case
    else:
        print("Enter the clinical case description")
        print("(or comma-separated symptom names when using --no_llm):")
        case_text = input("> ").strip()

    if not case_text:
        print("No input provided.  Exiting.")
        sys.exit(1)

    symptom_ids, results = run_inference(
        case_text, top_k=args.top_k
    )
    print_results(symptom_ids, results)


if __name__ == "__main__":
    main()
