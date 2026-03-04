import argparse
import json
import os
import sys
from collections import defaultdict
from typing import List, Dict, Optional

from tqdm import tqdm

# ── path setup ────────────────────────────────────────────────────────────────
_file_dir    = os.path.dirname(os.path.abspath(__file__))   # engine/loader_grader/
_engine_dir  = os.path.dirname(_file_dir)                   # engine/
_project_root = os.path.dirname(_engine_dir)                # THU_project_copy/
sys.path.insert(0, _engine_dir)   # makes 'loader_grader.*' and 'pipeline.*' importable

from loader_grader.evidence_sources.usmle_source import USMLESource
from loader_grader.llm_client_grade import Client as GradeClient
from pipeline.run_pipeline import hard_reset_db

USMLE_CSV = os.path.join(
    _project_root, 'dataset', 'data', 'new_data',
    'dataset_final.csv'
)
GRADE_CACHE_PATH = os.path.join(
    _project_root, 'dataset', 'data', 'new_data',
    'grade_cache.json'
)


def _load_grade_cache() -> Dict[str, str]:
    if os.path.exists(GRADE_CACHE_PATH):
        with open(GRADE_CACHE_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def _save_grade_cache(cache: Dict[str, str]) -> None:
    with open(GRADE_CACHE_PATH, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def case_grade(
    all_records: List[Dict],
    source_manager: USMLESource,
    grade_threshold: int = 5,
    use_cache: bool = True,
) -> Dict[str, int]:
    """
    Grade the case vignettes using the LLM grading client.

    Args:
        all_records:     Normalized records from USMLESource.load_and_filter().
        source_manager:  USMLESource instance used to queue qualifying records.
        grade_threshold: Min HIGH-quality cases per disease before queuing.
        use_cache:       If True, skip LLM calls for already-graded source_ids
                         and persist new results to grade_cache.json.

    Returns:
        grade_counts dict with keys HIGH / UNCERTAIN / LOW / ERROR.
    """
    grade_client = GradeClient()
    high_by_disease: Dict[str, List[Dict]] = defaultdict(list)
    grade_counts: Dict[str, int] = {'HIGH': 0, 'UNCERTAIN': 0, 'LOW': 0, 'ERROR': 0}

    grade_cache = _load_grade_cache() if use_cache else {}
    cache_hits = 0
    cache_updated = False

    for record in tqdm(all_records, desc="  Grading"):
        source_id = record['source_id']

        if use_cache and source_id in grade_cache:
            grade = grade_cache[source_id]
            cache_hits += 1
        else:
            try:
                result = grade_client.case_grading(record['source_data']['case_vignette'])
                grade  = result.get('grade', 'UNCERTAIN')
            except Exception as e:
                print(f"\n  Warning: grading failed for {source_id}: {e}")
                grade = 'ERROR'

            if use_cache:
                grade_cache[source_id] = grade
                cache_updated = True

        grade_counts[grade] = grade_counts.get(grade, 0) + 1
        if grade == 'HIGH':
            high_by_disease[record['source_data']['diagnosis']].append(record)

    if use_cache and cache_updated:
        _save_grade_cache(grade_cache)

    if use_cache and cache_hits:
        print(f"  Cache hits: {cache_hits}/{len(all_records)} skipped (already graded)")
    print(f"  Grades — HIGH: {grade_counts['HIGH']}  "
          f"UNCERTAIN: {grade_counts['UNCERTAIN']}  "
          f"LOW: {grade_counts['LOW']}  "
          f"ERROR: {grade_counts['ERROR']}")

    # Filter: only diseases with >= grade_threshold HIGH cases proceed
    qualifying: List[Dict] = []
    print(f"\n  Threshold = {grade_threshold} HIGH cases per disease:")
    for disease, recs in sorted(high_by_disease.items()):
        n = len(recs)
        if n >= grade_threshold:
            qualifying.extend(recs)
            print(f"    ✓ {disease}: {n} HIGH → queuing")
        else:
            print(f"    ✗ {disease}: {n} HIGH < {grade_threshold} → skip")

    print(f"\n  Qualifying: {len(qualifying)} cases from "
          f"{sum(1 for recs in high_by_disease.values() if len(recs) >= grade_threshold)} diseases")

    if not qualifying:
        print("\nNo disease reached the grading threshold. Pipeline complete.")
        return grade_counts

    queue_stats = source_manager.queue_records(qualifying)
    print(f"  ✓ Queued {queue_stats['queued']} new cases "
          f"({queue_stats['skipped']} already present)\n")

    return grade_counts


def requeue_from_scratch(grade_threshold: int = 5) -> None:
    """
    Full requeue: drop and rebuild the DB from JSON, then re-load and re-grade
    all vignettes from the USMLE CSV file.

      Step 1) Hard reset DB — drop, recreate, re-run JSON migration
              (rebuilds concepts, edges_symptom from JSON seed data;
               empties extraction_queue, evidence_records, update_history, etc.)
      Step 2) Create fresh USMLESource and load/filter vignettes from CSV
      Step 3) Grade each vignette with LLM; queue diseases that hit the threshold

    After this runs, call `run_pipeline.py` to extract relations and update edge weights.
    """
    print("=" * 70)
    print("LOADER_GRADER FULL REQUEUE")
    print("  Drop DB → rebuild from CSV → load vignettes → LLM grade → queue")
    print("=" * 70)

    # Step 1: Hard reset DB
    print("\nStep 1: Hard reset database (drop → recreate → migrate CSV seed)...")
    hard_reset_db()   # uses defaults: port=5433, dbname="dcmkg"; migrate_cmd auto-detected

    # Step 2: Load and filter vignettes (fresh DB, so fresh disease CIDs)
    print("\nStep 2: Loading and filtering vignettes from CSV...")
    source_manager = USMLESource(USMLE_CSV)
    all_records = source_manager.load_and_filter()
    if not all_records:
        print("No valid cases found after DB rebuild. Requeue complete.")
        return

    # Step 3: Grade and queue (full reset — ignore previous cache)
    print(f"\nStep 3: Grading {len(all_records)} vignettes "
          f"(threshold={grade_threshold} HIGH per disease)...")
    grade_counts = case_grade(all_records, source_manager, grade_threshold=grade_threshold,
                              use_cache=False)

    print("\n" + "=" * 70)
    print("Full requeue complete!")
    print(f"  Vignettes loaded : {len(all_records)}")
    if grade_counts:
        print(f"  HIGH             : {grade_counts['HIGH']}")
        print(f"  UNCERTAIN        : {grade_counts['UNCERTAIN']}")
        print(f"  LOW              : {grade_counts['LOW']}")
        print(f"  ERROR            : {grade_counts['ERROR']}")
    print("  → Now run  python -m pipeline.run_pipeline  to extract and learn.")
    print("=" * 70)


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Bayesian Knowledge Graph Update Pipeline – vignette loader/grader'
    )
    parser.add_argument(
        '--threshold',
        type=int,
        default=5,
        help='Minimum number of HIGH grade cases required per disease (default: 5)'
    )
    parser.add_argument(
        '--requeue',
        action='store_true',
        help=(
            'Full requeue: drop and rebuild the DB from CSV seed data, then '
            're-load and re-grade all vignettes from scratch. '
            'Destructive — requires psql access and permission to drop/create databases. '
            'For a lighter reset that keeps the graph but resets edge weights, '
            'use  run_pipeline.py --requeue  instead.'
        )
    )
    args = parser.parse_args()

    if args.requeue:
        requeue_from_scratch(grade_threshold=args.threshold)
        return

    source_manager = USMLESource(USMLE_CSV)
    all_records = source_manager.load_and_filter()
    if not all_records:
        print("No valid cases found. Pipeline complete.")
        return

    grade_counts = case_grade(all_records, source_manager, grade_threshold=args.threshold)
    print(f"Vignettes loaded:    {len(all_records)}")
    if grade_counts:
        print(f"  HIGH:              {grade_counts['HIGH']}  ")
        print(f"  UNCERTAIN:         {grade_counts['UNCERTAIN']}")
        print(f"  LOW:               {grade_counts['LOW']}")


if __name__ == '__main__':
    main()
