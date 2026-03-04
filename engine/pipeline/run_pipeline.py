"""
Main pipeline orchestration for Knowledge Graph Update System.

Coordinates all modules to process evidence and update the knowledge graph
using LR+ edge weights.
"""

import os
import sys
import argparse
import json
from datetime import datetime
from collections import defaultdict
from typing import List, Dict

# Add project root (parent of pipeline/) to path so 'pipeline' is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.module1_relation_extraction.llm_client import GeminiClient
from pipeline.module1_relation_extraction.concept_matcher import ConceptMatcher
from pipeline.module1_relation_extraction.extractor import RelationExtractor
from pipeline.module2_evidence_processing.processor import EvidenceProcessor
from pipeline.module3_bayesian_engine.updater import LRUpdater
from pipeline.module4_graph_manager.manager import KnowledgeGraphManager
from db.db_config import get_cursor


def _generate_matching_summary(extracted_relations: List[Dict]):
    """Generate a summary report of case matching results."""
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        log_dir = os.path.join(base_dir, 'logs', 'case_matching')

        # Check if individual case logs exist
        if not os.path.exists(log_dir):
            print(f"  No case logs found in {log_dir}")
            return

        # Read all case log files
        case_logs = []
        for fname in os.listdir(log_dir):
            if fname.endswith('.json'):
                fpath = os.path.join(log_dir, fname)
                try:
                    with open(fpath, 'r', encoding='utf-8') as fh:
                        case_logs.append(json.load(fh))
                except Exception:
                    continue

        if not case_logs:
            print(f"  No valid case logs found")
            return

        # Generate summary
        summary = {
            "timestamp": datetime.now().isoformat(),
            "total_cases": len(case_logs),
            "cases_with_matches": sum(1 for c in case_logs if c.get("matched_symptoms_count", 0) > 0),
            "total_symptoms_matched": sum(c.get("matched_symptoms_count", 0) for c in case_logs),
            "cases": []
        }

        # Per-case summary
        for case_log in sorted(case_logs, key=lambda x: x.get("case_id", "")):
            case_summary = {
                "case_id": case_log.get("case_id", "unknown"),
                "disease": case_log.get("disease_name", "unknown"),
                "symptom_candidates": case_log.get("symptom_candidates_count", 0),
                "matched_symptoms": case_log.get("matched_symptoms_count", 0),
                "symptoms": [
                    {
                        "name": s.get("symptom_name", ""),
                        "confidence": s.get("confidence", 0.0),
                        "evidence": s.get("evidence", "")[:100]
                    }
                    for s in case_log.get("matched_symptoms", [])
                ]
            }
            summary["cases"].append(case_summary)

        # Write summary to file
        summary_path = os.path.join(base_dir, 'logs', 'matching_summary.json')
        with open(summary_path, 'w', encoding='utf-8') as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)

        print(f"  ✓ Generated matching summary: {summary_path}")
        print(f"  ✓ Total cases: {summary['total_cases']}")
        print(f"  ✓ Cases with matches: {summary['cases_with_matches']}")
        print(f"  ✓ Total symptoms matched: {summary['total_symptoms_matched']}")

        # Also generate a human-readable text report
        txt_path = os.path.join(base_dir, 'logs', 'matching_summary.txt')
        with open(txt_path, 'w', encoding='utf-8') as fh:
            fh.write("=" * 80 + "\n")
            fh.write("CASE MATCHING SUMMARY REPORT\n")
            fh.write("=" * 80 + "\n\n")
            fh.write(f"Generated: {summary['timestamp']}\n")
            fh.write(f"Total cases processed: {summary['total_cases']}\n")
            fh.write(f"Cases with matches: {summary['cases_with_matches']}\n")
            fh.write(f"Total symptoms matched: {summary['total_symptoms_matched']}\n")
            fh.write("\n" + "=" * 80 + "\n\n")

            for case in summary["cases"]:
                fh.write(f"Case ID: {case['case_id']}\n")
                fh.write(f"Disease: {case['disease']}\n")
                fh.write(f"Candidate symptoms: {case['symptom_candidates']}\n")
                fh.write(f"Matched symptoms: {case['matched_symptoms']}\n")

                if case['symptoms']:
                    fh.write("\nMatched symptoms:\n")
                    for i, symptom in enumerate(case['symptoms'], 1):
                        fh.write(f"  {i}. {symptom['name']}\n")
                        fh.write(f"     Confidence: {symptom['confidence']:.2f}\n")
                        fh.write(f"     Evidence: {symptom['evidence']}\n")
                else:
                    fh.write("\nNo symptoms matched.\n")

                fh.write("\n" + "-" * 80 + "\n\n")

        print(f"  ✓ Generated text report: {txt_path}")

    except Exception as e:
        print(f"  ⚠ Failed to generate summary: {e}")
        import traceback
        traceback.print_exc()


def _recover_in_processing() -> None:
    """Reset any IN_PROCESSING queue entries to PENDING.

    Called at pipeline startup so that cases left mid-flight by a previous
    crash (or forced termination) are picked up again on the next run.
    """
    with get_cursor() as cursor:
        cursor.execute("""
            UPDATE extraction_queue
            SET status        = 'PENDING',
                error_message = NULL,
                processed_at  = NULL
            WHERE status = 'IN_PROCESSING'
        """)
        count = cursor.rowcount
    if count:
        print(f"  ⚠ Recovered {count} IN_PROCESSING case(s) → PENDING (leftover from previous run)")


def _get_pending_count() -> int:
    """Return the number of PENDING cases in the extraction queue."""
    with get_cursor(commit=False) as cursor:
        cursor.execute("SELECT COUNT(*) FROM extraction_queue WHERE status = 'PENDING'")
        return cursor.fetchone()[0]


def group_by_edge(processed_evidence: List[Dict]) -> Dict[tuple, List[Dict]]:
    """
    Group evidence records by (disease_id, symptom_id).

    Returns:
        dict mapping (disease_id, symptom_id) -> list of evidence
    """
    grouped = defaultdict(list)

    for evidence in processed_evidence:
        key = (evidence['disease_id'], evidence['symptom_id'])
        grouped[key].append(evidence)

    return grouped


def run_update_pipeline(
    batch_size: int = 100,
    max_cases: int = None,
    export_provenance: bool = True,
    force_refresh_provenance: bool = False,
    grade_threshold: int = 5,
):
    """
    Run the complete LR+ knowledge graph update pipeline.

    Args:
        source_type:              Evidence source type (default: 'USMLE')
        batch_size:               Number of cases to process per batch
        max_cases:                Maximum number of cases to process (None = all)
        export_provenance:        Whether to export disease provenance JSON files
        force_refresh_provenance: Re-export provenance for all diseases
        grade_threshold:          Min HIGH-quality cases per disease required to
                                  proceed with extraction (default: 5)
    """
    print("=" * 70)
    print("Knowledge Graph Update Pipeline (LR+ edge weights)")
    print("=" * 70)
    print(f"Batch size:      {batch_size}")
    print(f"Max cases:       {max_cases or 'all'}")
    print(f"Grade threshold: {grade_threshold} HIGH cases per disease")
    print(f"Export provenance: {export_provenance}")
    print()

    # Recover any cases left IN_PROCESSING by a previous crash / forced stop
    _recover_in_processing()

    # Initialize components
    print("Initializing components...")




    llm_client      = GeminiClient()
    concept_matcher = ConceptMatcher(llm_client=llm_client)
    extractor       = RelationExtractor(llm_client, concept_matcher)
    processor       = EvidenceProcessor()
    updater         = LRUpdater()
    graph_manager   = KnowledgeGraphManager()

    print("✓ Components initialized\n")



    # ── STEP 1: Extract relations ─────────────────────────────────────────────
    print("STEP 1: Extracting relations")
    print("-" * 70)
    extracted = extractor.process_queue(batch_size=batch_size, max_cases=max_cases)
    print()

    if not extracted:
        print("No relations extracted. Pipeline complete.")
        return

    # Generate matching summary report
    print("STEP 1.5: Generating matching summary report")
    print("-" * 70)
    _generate_matching_summary(extracted)
    print()

    # ── STEP 2: Process evidence ──────────────────────────────────────────────
    print("STEP 2: Processing evidence")
    print("-" * 70)
    processed = processor.batch_process(extracted)
    print(f"  ✓ Processed {len(processed)} evidence records\n")

    # ── STEP 3: Update graph ──────────────────────────────────────────────────
    print("STEP 3: Updating knowledge graph")
    print("-" * 70)

    # Group evidence by (disease_name, symptom_name) edge
    evidence_groups = group_by_edge(processed)
    print(f"  Updating {len(evidence_groups)} unique edges_symptom")

    # ── Compute and persist disease case counts ────────────────────────────────
    disease_new_case_ids: Dict[str, set] = defaultdict(set)
    for (disease_id, _), evidence_list in evidence_groups.items():
        for ev in evidence_list:
            if ev.get('source_id'):
                disease_new_case_ids[disease_id].add(ev['source_id'])

    n_disease_map: Dict[str, int] = {}   # disease_id → total cases after this batch
    with get_cursor() as cursor:
        for disease_id, new_ids in disease_new_case_ids.items():
            delta = len(new_ids)
            cursor.execute("""
                INSERT INTO disease_case_counts (disease_id, case_count, last_updated)
                VALUES (%s, %s, NOW())
                ON CONFLICT (disease_id) DO UPDATE
                    SET case_count   = disease_case_counts.case_count + %s,
                        last_updated = NOW()
                RETURNING case_count
            """, (disease_id, delta, delta))
            n_disease_map[disease_id] = cursor.fetchone()[0]

    # n_total = sum of all disease case counts after update
    with get_cursor(commit=False) as cursor:
        cursor.execute("SELECT COALESCE(SUM(case_count), 1) FROM disease_case_counts")
        n_total = cursor.fetchone()[0]

    # ── Per-symptom batch totals (for non_disease_count_delta) ────────────────
    # For each symptom, sum disease_count_delta across ALL diseases in this batch.
    # When symptom S appears in a case of disease X, it is non-disease evidence
    # for every other disease Y that also has an edge to S.
    symptom_batch_totals: Dict[str, int] = defaultdict(int)
    for (_, symptom_id), ev_list in evidence_groups.items():
        symptom_batch_totals[symptom_id] += sum(e['disease_count_delta'] for e in ev_list)

    # ── Per-edge update ────────────────────────────────────────────────────────
    edges_symptom_updated = 0
    total_evidence        = 0
    diseases_updated      = set()

    for (disease_id, symptom_id), evidence_list in evidence_groups.items():
        edge      = graph_manager.get_or_create_edge(disease_id, symptom_id)
        if edge is None:
            continue
        n_disease = n_disease_map.get(disease_id, 1)

        edge_id                   = edge['edge_id']
        current_disease_count     = edge['disease_count']
        current_non_disease_count = edge['non_disease_count']

        # Save evidence records
        evidence_ids = graph_manager.save_evidence_records(evidence_list)
        total_evidence += len(evidence_ids)

        # Sum count deltas from this evidence batch
        disease_count_delta = sum(e['disease_count_delta'] for e in evidence_list)

        # Occurrences of this symptom in OTHER diseases within this batch.
        # These are genuine non-disease observations for this (disease, symptom) edge.
        non_disease_count_delta = symptom_batch_totals[symptom_id] - disease_count_delta

        # Recompute LR+ and update edge
        updated_state = updater.update_edge(
            current_disease_count=current_disease_count,
            current_non_disease_count=current_non_disease_count,
            disease_count_delta=disease_count_delta,
            non_disease_count_delta=non_disease_count_delta,
            n_disease=n_disease,
            n_total=n_total,
        )
        graph_manager.update_edge(edge_id, updated_state, evidence_ids)

        edges_symptom_updated += 1
        diseases_updated.add(disease_id)

    print(f"  ✓ Updated {edges_symptom_updated} edges_symptom")
    print(f"  ✓ Added {total_evidence} evidence records")
    print(f"  ✓ Affected {len(diseases_updated)} diseases\n")

    # Mark successfully extracted cases as COMPLETED now that LR is committed.
    # (Cases were left IN_PROCESSING during extraction to guard against crashes
    #  between extraction and this point.)
    completed_queue_ids = list({r['queue_id'] for r in extracted})
    if completed_queue_ids:
        with get_cursor() as cursor:
            cursor.execute("""
                UPDATE extraction_queue
                SET status       = 'COMPLETED',
                    processed_at = NOW()
                WHERE queue_id = ANY(%s)
                  AND status   = 'IN_PROCESSING'
            """, (completed_queue_ids,))
        print(f"  ✓ Marked {len(completed_queue_ids)} cases as COMPLETED\n")

    # ── STEP 4: Sync disease file artifacts from DB ─────────────────────────
    print("STEP 4: Syncing disease file artifacts")
    print("-" * 70)
    from pipeline.sync_disease_files import sync_disease, DISEASES_DIR as _DISEASES_DIR
    for disease_id in diseases_updated:
        try:
            sync_disease(disease_id, _DISEASES_DIR)
            print(f"  ✓ {disease_id}: stats.json + symptoms_risk.md")
        except Exception as _e:
            print(f"  ⚠ {disease_id}: {_e}")
    print()

    # Step 5: Export disease provenance
    if export_provenance:
        print("STEP 6: Exporting disease provenance")
        print("-" * 70)

        if force_refresh_provenance:
            print("  Force-refreshing provenance for all diseases")
            with get_cursor(commit=False) as cursor:
                cursor.execute("""
                    SELECT concept_id FROM concepts
                    WHERE type LIKE '%Disease%'
                       OR type LIKE '%Syndrome%'
                       OR type LIKE '%Pathologic Function%'
                """)
                rows = cursor.fetchall()

            for (disease_id,) in rows:
                try:
                    output_path = graph_manager.export_disease_provenance(disease_id)
                    print(f"  ✓ Exported {disease_id} to {os.path.basename(output_path)}")
                except Exception as e:
                    print(f"  ⚠ Failed to export {disease_id}: {e}")
        else:
            for disease_id in diseases_updated:
                output_path = graph_manager.export_disease_provenance(disease_id)
                print(f"  ✓ Exported {disease_id} to {os.path.basename(output_path)}")

        print()

    # Summary
    print("=" * 70)
    print("Pipeline Complete!")
    print("=" * 70)
    print(f"Relations extracted: {len(extracted)}")
    print(f"edges_symptom updated: {edges_symptom_updated}")
    print(f"Evidence records added: {total_evidence}")
    print(f"Diseases updated: {len(diseases_updated)}")
    print("=" * 70)

import os
import sys
import subprocess

def _clean_stale_artifacts(project_root: str) -> None:
    """
    Remove file-based artifacts so they are regenerated from scratch on the
    next pipeline run (or via `python -m pipeline.sync_disease_files`).

    Files purged:
      diseases/<disease>/stats.json            – rebuilt by sync_disease_files
      diseases/<disease>/symptoms_risk.md      – rebuilt by sync_disease_files
      diseases/<disease>/.processed_case_ids.json – ledger for deleted stats_updater
      diseases/<disease>/data/*.jsonl          – written by deleted case_grader
      knowledge_base/symptom_global_stats.json – written by deleted stats_updater
      knowledge_base/disease_case_counts.json  – written by deleted stats_updater
    """
    import shutil

    removed = 0

    # ── diseases/ ─────────────────────────────────────────────────────────────
    diseases_dir = os.path.join(project_root, 'diseases')
    if os.path.isdir(diseases_dir):
        stale_names = {'stats.json', 'symptoms_risk.md', '.processed_case_ids.json'}
        for disease in os.listdir(diseases_dir):
            disease_path = os.path.join(diseases_dir, disease)
            if not os.path.isdir(disease_path):
                continue
            for fname in stale_names:
                fp = os.path.join(disease_path, fname)
                if os.path.exists(fp):
                    os.remove(fp)
                    removed += 1
            data_dir = os.path.join(disease_path, 'data')
            if os.path.isdir(data_dir):
                for fname in os.listdir(data_dir):
                    if fname.endswith('.jsonl'):
                        os.remove(os.path.join(data_dir, fname))
                        removed += 1

    # ── knowledge_base/ ───────────────────────────────────────────────────────
    kb_dir = os.path.join(project_root, 'knowledge_base')
    if os.path.isdir(kb_dir):
        for fname in ('symptom_global_stats.json', 'disease_case_counts.json'):
            fp = os.path.join(kb_dir, fname)
            if os.path.exists(fp):
                os.remove(fp)
                removed += 1

    print(f"  Removed {removed} stale artifact file(s) from diseases/ and knowledge_base/")


def soft_reset_learning_state(project_root: str) -> None:
    """
    Soft reset: clear all learned edge weights and evidence while keeping the
    graph topology (concepts, edges_symptom rows) and all queued
    cases.  After this reset the pipeline re-extracts and re-learns from the
    existing extraction_queue from scratch.

      0) Delete stale file artifacts (diseases/*.json/md, knowledge_base/*.json)
      1) Reset edges_symptom: disease_count=0, non_disease_count=0, lr_plus=1.0
      2) Truncate evidence_records
      3) Truncate update_history
      4) Truncate disease_case_counts
      5) Reset extraction_queue: all rows back to PENDING
    """
    print("\nSOFT RESET: Resetting edge weights and evidence (graph topology kept).\n")

    # 0) Clean stale file artifacts
    print("  Step 0: Cleaning stale file artifacts...")
    _clean_stale_artifacts(project_root)

    # 1-5) DB resets in one transaction
    print("  Step 1-5: Resetting DB learning state...")
    with get_cursor() as cursor:
        cursor.execute("""
            UPDATE edges_symptom
            SET disease_count     = 0,
                non_disease_count = 0,
                lr_plus           = 1.0,
                evidence_count    = 0,
                last_updated      = NOW()
        """)
        print(f"    ✓ Reset {cursor.rowcount} edge weights to neutral (lr_plus=1.0)")

        cursor.execute("TRUNCATE TABLE evidence_records")
        print("    ✓ Cleared evidence_records")

        cursor.execute("TRUNCATE TABLE update_history")
        print("    ✓ Cleared update_history")

        cursor.execute("TRUNCATE TABLE disease_case_counts")
        print("    ✓ Cleared disease_case_counts")

        cursor.execute("""
            UPDATE extraction_queue
            SET status        = 'PENDING',
                error_message = NULL,
                processed_at  = NULL
        """)
        print(f"    ✓ Reset {cursor.rowcount} extraction_queue entries to PENDING")

    print("\n  Soft reset complete.\n")


def hard_reset_db(
    port: int = 5433,
    dbname: str = "dcmkg",
    admin_db: str = "postgres",
    migrate_cmd=None,
):
    """
    Hard reset: wipe all learning state and rebuild from scratch.

      0) Delete stale file artifacts (diseases/*.json/md/jsonl, knowledge_base/*.json)
      1) Terminate all connections to dbname
      2) DROP DATABASE dbname
      3) CREATE DATABASE dbname
      4) Re-run migration script (schema + CSV seed data)

    Destructive – requires permission to terminate backends and drop/create DBs.
    """
    if migrate_cmd is None:
        migrate_cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "db", "migrate_csv_to_db.py")]

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    print(f"\nHARD RESET: DROP '{dbname}' on port {port}, clean artifacts, and rebuild.")

    def run_psql(sql: str):
        cmd = ["psql", "-p", str(port), "-d", admin_db, "-v", "ON_ERROR_STOP=1", "-c", sql]
        subprocess.run(cmd, check=True)

    try:
        # 0) Clean stale file artifacts
        print("Cleaning stale file artifacts...")
        _clean_stale_artifacts(project_root)

        # 1) Kick all sessions connected to target DB (except our own)
        print("Terminating active connections...")
        run_psql(f"""
        SELECT pg_terminate_backend(pid)
        FROM pg_stat_activity
        WHERE datname = '{dbname}'
          AND pid <> pg_backend_pid();
        """)

        # 2) Drop DB
        print("Dropping database...")
        run_psql(f"DROP DATABASE IF EXISTS {dbname};")

        # 3) Create DB
        print("Creating database...")
        run_psql(f"CREATE DATABASE {dbname};")

        # 4) Run migration (creates schema + loads CSV seed data)
        print("Migrating CSV -> Postgres...")
        subprocess.run(migrate_cmd, check=True)

        print("Hard reset complete.\n")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Hard reset failed: {e}") from e


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Bayesian Knowledge Graph Update Pipeline'
    )

    parser.add_argument(
        '--source',
        type=str,
        default='USMLE',
        choices=['USMLE'],
        help='Evidence source type (default: USMLE)'
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=100,
        help='Number of cases to process per batch (default: 100)'
    )

    parser.add_argument(
        '--max-cases',
        type=int,
        default=None,
        help='Maximum number of cases to process (default: all)'
    )

    parser.add_argument(
        '--no-provenance',
        action='store_true',
        help='Skip disease provenance export'
    )

    parser.add_argument(
        '--requeue',
        action='store_true',
        help=(
            'Soft reset: reset all edge weights to neutral (lr_plus=1.0), '
            'clear evidence/history tables, and re-queue all cases to PENDING '
            'so the pipeline re-learns from scratch without touching the graph topology. '
            'For a full DB rebuild use loader_grader --requeue instead.'
        )
    )

    parser.add_argument(
        '--continuous',
        action='store_true',
        help=(
            'Keep processing batches until fewer than --batch-size PENDING cases remain. '
            'Each batch is fully committed (LR updated + COMPLETED) before the next one starts. '
            'If the process is interrupted, already-committed batches are preserved and '
            'IN_PROCESSING cases are automatically recovered to PENDING on the next run.'
        )
    )



    args = parser.parse_args()


    # Optional: soft-reset learning state before processing
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if args.requeue:
            soft_reset_learning_state(project_root)

        pipeline_kwargs = dict(
            batch_size=args.batch_size,
            max_cases=args.max_cases,
            export_provenance=not args.no_provenance,
            force_refresh_provenance=args.requeue,
        )

        if args.continuous:
            batch_num = 0
            while True:
                pending = _get_pending_count()
                if pending < args.batch_size:
                    print(f"\nRemaining PENDING cases ({pending}) < batch_size ({args.batch_size}). Stopping.")
                    break
                batch_num += 1
                print(f"\n{'=' * 70}")
                print(f"CONTINUOUS MODE — Batch #{batch_num}  ({pending} PENDING cases remaining)")
                print(f"{'=' * 70}\n")
                run_update_pipeline(**pipeline_kwargs)
        else:
            run_update_pipeline(**pipeline_kwargs)

    except Exception as e:
        print(f"\n✗ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)



if __name__ == '__main__':
    main()
