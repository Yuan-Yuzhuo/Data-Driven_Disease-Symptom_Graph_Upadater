"""
JSON to PostgreSQL migration script for the Knowledge Graph.

Reads *_clinical_symptoms.json files from the relation/ directory.

Concepts are identified by stable codes:
  diseases  → ICD-10 prefix extracted from the filename
              e.g.  "A00_cholera_..."        → concept_id = "A00"
                    "C34_lung-cancer_..."    → concept_id = "C34"
  symptoms  → HPO code from hpo_ids[0]
              e.g.  hpo_ids=["HP:0002014"]  → concept_id = "HP:0002014"
            → LOCAL fallback when hpo_ids is empty
              e.g.  name="rice-water stool" → concept_id = "LOCAL:rice_water_stool"

The human-readable normalised name is stored in concepts.name for display
and fuzzy matching; it is NOT the primary key.
"""

import glob
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from db_config import get_cursor, execute_schema


BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # engine/
DCMKG_DIR    = os.path.dirname(BASE_DIR)                  # THU_project/
RELATION_DIR = os.path.join(DCMKG_DIR, "relation")
SCHEMA_SQL   = os.path.join(BASE_DIR, "db", "schema.sql")

DISEASE_SEMTYPE = "Disease, Syndrome or Pathologic Function"
SYMPTOM_SEMTYPE = "Sign, Symptom, or Finding"


def _norm(raw: str) -> str:
    """Normalise a name to a stable lowercase identifier."""
    return raw.strip().lower().replace("-", "_").replace(" ", "_")


def _extract_disease_id(path: str) -> str:
    """Extract ICD-10 code from filename.

    'A00_cholera_clinical_symptoms.json' → 'A00'
    'C34_lung-cancer_clinical_symptoms.json' → 'C34'
    """
    return os.path.basename(path).split("_")[0]


def _extract_symptom_id(sym: dict) -> str:
    """Return the stable concept_id for a symptom.

    Uses the first HPO code when available; falls back to LOCAL:norm_name.
    """
    hpo_ids = sym.get("hpo_ids", [])
    if hpo_ids:
        return hpo_ids[0]                          # e.g. "HP:0002014"
    return "LOCAL:" + _norm(sym.get("name", ""))   # e.g. "LOCAL:rice_water_stool"


def migrate_from_json(relation_dir: str) -> None:
    """Migrate all *_clinical_symptoms.json files into PostgreSQL."""
    paths = sorted(glob.glob(os.path.join(relation_dir, "*_clinical_symptoms.json")))
    print(f"\n1. Migrating JSON → Postgres from {relation_dir}")
    print(f"   Found {len(paths)} JSON files")

    total_diseases = 0
    total_symptoms = 0
    total_edges    = 0

    with get_cursor() as cursor:
        for path in paths:
            data = json.loads(open(path, encoding="utf-8").read())
            disease_raw  = data.get("disease_name", "")
            disease_name = _norm(disease_raw)
            if not disease_name:
                print(f"   Warning: empty disease_name in {path}, skipping")
                continue

            disease_id = _extract_disease_id(path)

            # Insert disease concept (ICD-10 code as primary key)
            cursor.execute(
                """
                INSERT INTO concepts (concept_id, name, type)
                VALUES (%s, %s, %s)
                ON CONFLICT (concept_id) DO NOTHING
                """,
                (disease_id, disease_name, DISEASE_SEMTYPE),
            )
            total_diseases += 1

            seen_symptoms: set = set()
            for sym in data.get("clinical_symptoms", []):
                sym_raw  = sym.get("name", "")
                sym_name = _norm(sym_raw)
                if not sym_name:
                    continue

                sym_id = _extract_symptom_id(sym)

                if sym_id in seen_symptoms:
                    continue
                seen_symptoms.add(sym_id)

                # Insert symptom concept (HPO or LOCAL code as primary key)
                cursor.execute(
                    """
                    INSERT INTO concepts (concept_id, name, type)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (concept_id) DO NOTHING
                    """,
                    (sym_id, sym_name, SYMPTOM_SEMTYPE),
                )
                total_symptoms += 1

                # Insert edge with neutral initial LR+
                cursor.execute(
                    """
                    INSERT INTO edges_symptom (
                        disease_id, symptom_id, relation,
                        disease_count, non_disease_count, lr_plus,
                        initial_source, last_updated
                    )
                    VALUES (%s, %s, 'have_symptom', 0, 0, 1.0, 'JSON', %s)
                    ON CONFLICT (disease_id, symptom_id) DO NOTHING
                    """,
                    (disease_id, sym_id, datetime.now()),
                )
                total_edges += 1

            print(f"   {disease_raw!r} → id={disease_id!r} name={disease_name!r} | {len(seen_symptoms)} symptoms")

    print(f"   ✓ Inserted {total_diseases} diseases, {total_symptoms} symptoms, {total_edges} edges")


def verify_migration() -> None:
    """Print a brief summary of what was loaded."""
    print("\n2. Verifying migration")

    with get_cursor(commit=False) as cursor:
        cursor.execute("SELECT COUNT(*) FROM concepts")
        print(f"   Concepts:  {cursor.fetchone()[0]:,}")

        cursor.execute("SELECT COUNT(*) FROM edges_symptom")
        print(f"   Edges:     {cursor.fetchone()[0]:,}")

        cursor.execute("SELECT AVG(lr_plus) FROM edges_symptom")
        avg_lr = cursor.fetchone()[0] or 0.0
        print(f"   Avg LR+:   {avg_lr:.3f}")

        cursor.execute(
            "SELECT COUNT(DISTINCT disease_id) FROM edges_symptom"
        )
        print(f"   Diseases:  {cursor.fetchone()[0]:,}")

        cursor.execute(
            "SELECT COUNT(DISTINCT symptom_id) FROM edges_symptom"
        )
        print(f"   Symptoms:  {cursor.fetchone()[0]:,}")

        # Show sample entries
        cursor.execute(
            """
            SELECT c.concept_id, c.name, c.type
            FROM concepts c
            ORDER BY c.concept_id
            LIMIT 10
            """
        )
        print("\n   Sample concepts:")
        for concept_id, name, ctype in cursor.fetchall():
            short_type = ctype.split(",")[0] if ctype else ""
            print(f"     {concept_id:<20}  {name:<30}  {short_type}")

    print("\n✓ Migration verification complete")


def main() -> None:
    print("=" * 60)
    print("Bayesian Knowledge Graph – JSON → Postgres Migration")
    print("=" * 60)

    if not os.path.isdir(RELATION_DIR):
        print(f"✗ relation directory not found: {RELATION_DIR}")
        sys.exit(1)

    if not os.path.exists(SCHEMA_SQL):
        print(f"✗ schema SQL not found: {SCHEMA_SQL}")
        sys.exit(1)

    print(f"\n0. Executing schema from {SCHEMA_SQL}")
    try:
        execute_schema(SCHEMA_SQL)
        print("   ✓ Schema created")
    except Exception as e:
        print(f"   ✗ Schema creation failed: {e}")
        sys.exit(1)

    try:
        migrate_from_json(RELATION_DIR)
        verify_migration()
        print("\n" + "=" * 60)
        print("✓ Migration completed successfully!")
        print("=" * 60)
    except Exception as e:
        print(f"\n✗ Migration failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
