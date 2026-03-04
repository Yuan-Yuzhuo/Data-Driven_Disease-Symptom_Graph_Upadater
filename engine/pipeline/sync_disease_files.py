"""
pipeline/sync_disease_files.py – Regenerate disease file artifacts from PostgreSQL.

Reads edge weights and case counts from the database and writes:
  diseases/<disease_id>/stats.json      – per-symptom counts
  diseases/<disease_id>/symptoms_risk.md – LR+ risk profile (human-readable)

Concepts are identified by stable codes:
  diseases  → ICD-10 code  (e.g. 'A00', 'C34', 'E05')
  symptoms  → HPO code     (e.g. 'HP:0002014')
            → LOCAL code   (e.g. 'LOCAL:rice_water_stool')

Usage
-----
  # Sync all diseases
  python -m pipeline.sync_disease_files

  # Sync one disease by ICD-10 code
  python -m pipeline.sync_disease_files --disease E05
  python -m pipeline.sync_disease_files --disease C34
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
print(f"Project root: {PROJECT_ROOT}")

sys.path.insert(0, str(PROJECT_ROOT))

from db.db_config import get_cursor

DISEASES_DIR = PROJECT_ROOT / "diseases"


# ── core sync function ────────────────────────────────────────────────────────

def sync_disease(disease_id: str, diseases_dir: Path = DISEASES_DIR) -> str:
    """
    Write stats.json and symptoms_risk.md for one disease from the DB.

    Args:
        disease_id:   ICD-10 code for the disease (e.g. "E05", "C34")
        diseases_dir: root directory for disease artefacts

    Returns:
        disease_id (unchanged, for caller convenience)
    """
    with get_cursor(commit=False) as cursor:
        # Verify the disease exists and get its display name
        cursor.execute(
            "SELECT concept_id, name FROM concepts WHERE concept_id = %s",
            (disease_id,),
        )
        row = cursor.fetchone()
        if row is None:
            raise ValueError(f"Disease not found in concepts: {disease_id!r}")
        disease_name = row[1]

        # Case count for this disease
        cursor.execute("""
            SELECT COALESCE(case_count, 0)
            FROM disease_case_counts
            WHERE disease_id = %s
        """, (disease_id,))
        row = cursor.fetchone()
        n_disease = int(row[0]) if row else 0

        # Total cases across all diseases
        cursor.execute("SELECT COALESCE(SUM(case_count), 0) FROM disease_case_counts")
        total_cases = int(cursor.fetchone()[0])

        # All symptom edges for this disease, ordered by LR+ descending
        cursor.execute("""
            SELECT e.symptom_id,
                   c.name                        AS symptom_name,
                   COALESCE(e.disease_count,     0),
                   COALESCE(e.non_disease_count, 0),
                   COALESCE(e.lr_plus, 1.0)
            FROM   edges_symptom e
            JOIN   concepts c ON c.concept_id = e.symptom_id
            WHERE  e.disease_id = %s
            ORDER  BY e.lr_plus DESC
        """, (disease_id,))
        edges = cursor.fetchall()

    disease_dir = diseases_dir / disease_id
    disease_dir.mkdir(parents=True, exist_ok=True)

    # ── stats.json ────────────────────────────────────────────────────────────
    stats: dict = {
        sym_id: {
            "symptom_name":      sym_name,
            "disease_count":     int(dc),
            "non_disease_count": int(ndc),
        }
        for sym_id, sym_name, dc, ndc, _ in edges
    }

    with open(disease_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # ── symptoms_risk.md ──────────────────────────────────────────────────────
    md_lines = [
        f"# {disease_id} ({disease_name}) – Symptom Risk Profile\n",
        f"# n_disease={n_disease}  total_cases={total_cases}\n\n",
    ]
    for sym_id, sym_name, dc, ndc, lr_plus in edges:
        md_lines.append(f"{sym_id} ({sym_name}):\n")
        md_lines.append(f"  LR+: {lr_plus:.2f}\n")
        md_lines.append(f"  support: {int(dc)}/{n_disease}\n\n")

    (disease_dir / "symptoms_risk.md").write_text("".join(md_lines), encoding="utf-8")

    return disease_id


def sync_all(diseases_dir: Path = DISEASES_DIR) -> dict:
    """
    Sync stats.json + symptoms_risk.md for every disease in the DB.

    Returns {disease_id: 'ok'|'error: ...'}.
    """
    with get_cursor(commit=False) as cursor:
        cursor.execute("""
            SELECT concept_id FROM concepts
            WHERE type LIKE '%Disease%'
               OR type LIKE '%Syndrome%'
               OR type LIKE '%Pathologic Function%'
        """)
        disease_ids = [row[0] for row in cursor.fetchall()]

    results = {}
    for disease_id in disease_ids:
        try:
            sync_disease(disease_id, diseases_dir)
            results[disease_id] = "ok"
        except Exception as e:
            results[disease_id] = f"error: {e}"

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate diseases/<id>/stats.json and symptoms_risk.md from PostgreSQL."
    )
    parser.add_argument(
        "--disease",
        type=str,
        default=None,
        help="ICD-10 disease code to sync (default: all diseases), e.g. --disease E05",
    )
    args = parser.parse_args()

    if args.disease:
        disease_id = args.disease.strip()
        sync_disease(disease_id)
        print(f"  ✓ {disease_id}: stats.json + symptoms_risk.md updated")
    else:
        results = sync_all()
        ok = sum(1 for v in results.values() if v == "ok")
        print(f"\nSynced {ok}/{len(results)} diseases:")
        for disease_id, status in sorted(results.items()):
            mark = "✓" if status == "ok" else "✗"
            print(f"  {mark} {disease_id}: {status}")


if __name__ == "__main__":
    main()
