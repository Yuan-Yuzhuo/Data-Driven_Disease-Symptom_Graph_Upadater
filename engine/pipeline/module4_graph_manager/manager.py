"""
Knowledge graph manager.

Handles all database operations for edges, evidence records, and update history.
Edge weights are stored as LR+ values (disease_count, non_disease_count, lr_plus).

Concepts are identified by stable codes:
  diseases  → ICD-10 code  (e.g. 'A00', 'C34', 'E05')
  symptoms  → HPO code     (e.g. 'HP:0002014')
            → LOCAL code   (e.g. 'LOCAL:rice_water_stool') when no HPO match exists
"""

import os
import sys
import json
from datetime import datetime
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from db.db_config import get_cursor, get_connection


class KnowledgeGraphManager:
    """
    Manages knowledge graph database operations.

    Provides atomic operations for:
    - Edge retrieval and updates (LR+ based)
    - Evidence record insertion (disease_count_delta)
    - Update history tracking
    - Disease provenance export
    """

    def __init__(self, provenance_dir: Optional[str] = None):
        if provenance_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            provenance_dir = os.path.join(base_dir, "diseases")

        self.provenance_dir = provenance_dir
        os.makedirs(self.provenance_dir, exist_ok=True)

    # ── edge operations ───────────────────────────────────────────────────────

    def get_edge(self, disease_id: str, symptom_id: str) -> Optional[Dict]:
        """Get edge by disease and symptom concept_ids.

        Returns edge dict with LR+ fields, or None if not found.
        """
        with get_cursor(commit=False) as cursor:
            cursor.execute("""
                SELECT edge_id, disease_id, symptom_id, relation,
                       disease_count, non_disease_count, lr_plus,
                       last_updated, initial_source, evidence_count
                FROM edges_symptom
                WHERE disease_id = %s AND symptom_id = %s
            """, (disease_id, symptom_id))

            row = cursor.fetchone()
            if row is None:
                return None

            return {
                "edge_id":            row[0],
                "disease_id":         row[1],
                "symptom_id":         row[2],
                "relation":           row[3],
                "disease_count":      row[4],
                "non_disease_count":  row[5],
                "lr_plus":            row[6],
                "last_updated":       row[7],
                "initial_source":     row[8],
                "evidence_count":     row[9],
            }

    def get_or_create_edge(self, disease_id: str, symptom_id: str) -> Optional[Dict]:
        """Get edge by disease and symptom concept_ids, inserting it with neutral
        initial LR+ values if missing.

        Returns None (with a warning) if either concept_id is missing from the
        concepts table, so the caller can skip this edge safely.
        """
        edge = self.get_edge(disease_id, symptom_id)
        if edge is not None:
            return edge

        # Guard: verify both concept_ids exist in concepts before inserting.
        with get_cursor(commit=False) as cursor:
            cursor.execute(
                "SELECT concept_id FROM concepts WHERE concept_id = ANY(%s)",
                ([disease_id, symptom_id],),
            )
            found = {row[0] for row in cursor.fetchall()}

        missing = [cid for cid in (disease_id, symptom_id) if cid not in found]
        if missing:
            print(
                f"  Warning: skipping edge {disease_id!r} -> {symptom_id!r}: "
                f"concept_id(s) not in concepts: {missing}"
            )
            return None

        with get_cursor() as cursor:
            cursor.execute("""
                INSERT INTO edges_symptom (
                    disease_id, symptom_id, relation,
                    disease_count, non_disease_count, lr_plus,
                    initial_source, last_updated
                )
                VALUES (%s, %s, 'have_symptom', 0, 0, 1.0, 'AUTO', NOW())
                ON CONFLICT (disease_id, symptom_id) DO NOTHING
            """, (disease_id, symptom_id))

        return self.get_edge(disease_id, symptom_id)

    def update_edge(
        self,
        edge_id:       int,
        updated_state: Dict,
        evidence_ids:  List[int],
    ) -> None:
        """Persist updated LR+ parameters to the edge and record history."""
        with get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT lr_plus FROM edges_symptom WHERE edge_id = %s",
                    (edge_id,),
                )
                old_lr_plus = cursor.fetchone()[0]

                cursor.execute("""
                    UPDATE edges_symptom
                    SET disease_count     = %s,
                        non_disease_count = %s,
                        lr_plus           = %s,
                        last_updated      = NOW(),
                        evidence_count    = evidence_count + %s
                    WHERE edge_id = %s
                """, (
                    updated_state["new_disease_count"],
                    updated_state["new_non_disease_count"],
                    updated_state["lr_plus"],
                    len(evidence_ids),
                    edge_id,
                ))

                cursor.execute("""
                    INSERT INTO update_history (
                        edge_id, old_lr_plus, new_lr_plus, evidence_ids, update_type
                    )
                    VALUES (%s, %s, %s, %s, 'LR_UPDATE')
                """, (edge_id, old_lr_plus, updated_state["lr_plus"], evidence_ids))

                conn.commit()

            except Exception as e:
                conn.rollback()
                raise e
            finally:
                cursor.close()

    # ── evidence records ──────────────────────────────────────────────────────

    def save_evidence_records(self, evidence_list: List[Dict]) -> List[int]:
        """Save evidence records to database.

        Returns list of evidence_ids for the inserted records.
        """
        evidence_ids = []

        with get_cursor() as cursor:
            for evidence in evidence_list:
                edge = self.get_edge(
                    evidence["disease_id"],
                    evidence["symptom_id"],
                )
                if edge is None:
                    raise ValueError(
                        f"Edge not found: {evidence['disease_id']!r} "
                        f"-> {evidence['symptom_id']!r}"
                    )

                cursor.execute("""
                    INSERT INTO evidence_records (
                        edge_id, source_type, source_id, source_metadata,
                        evidence_text, extraction_method,
                        disease_count_delta, evidence_date
                    )
                    VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s, %s)
                    RETURNING evidence_id
                """, (
                    edge["edge_id"],
                    evidence["source_type"],
                    evidence["source_id"],
                    json.dumps(evidence["source_metadata"]),
                    evidence["evidence_text"],
                    evidence["extraction_method"],
                    evidence["disease_count_delta"],
                    evidence["evidence_date"],
                ))

                evidence_ids.append(cursor.fetchone()[0])

        return evidence_ids

    def get_edge_evidence_trail(self, edge_id: int) -> List[Dict]:
        """Get full evidence trail for an edge."""
        with get_cursor(commit=False) as cursor:
            cursor.execute("""
                SELECT evidence_id, source_type, source_id, source_metadata,
                       evidence_text, disease_count_delta,
                       evidence_date, extracted_at
                FROM evidence_records
                WHERE edge_id = %s
                ORDER BY extracted_at
            """, (edge_id,))

            return [
                {
                    "evidence_id":         row[0],
                    "source_type":         row[1],
                    "source_id":           row[2],
                    "source_metadata":     row[3],
                    "evidence_text":       row[4],
                    "disease_count_delta": row[5],
                    "evidence_date":       row[6],
                    "extracted_at":        row[7],
                }
                for row in cursor.fetchall()
            ]

    # ── provenance export ─────────────────────────────────────────────────────

    def export_disease_provenance(self, disease_id: str) -> str:
        """Export disease provenance to a JSON file.

        Creates/updates: diseases/<disease_id>/provenance.json
        """
        with get_cursor(commit=False) as cursor:
            # Also fetch the human-readable name for the provenance file
            cursor.execute(
                "SELECT name FROM concepts WHERE concept_id = %s",
                (disease_id,),
            )
            row = cursor.fetchone()
            disease_name = row[0] if row else disease_id

            cursor.execute("""
                SELECT e.edge_id, e.symptom_id,
                       c.name AS symptom_name,
                       e.disease_count, e.non_disease_count, e.lr_plus,
                       e.evidence_count
                FROM edges_symptom e
                JOIN concepts c ON c.concept_id = e.symptom_id
                WHERE e.disease_id = %s
                ORDER BY e.lr_plus DESC
            """, (disease_id,))

            symptoms = {}
            for row in cursor.fetchall():
                (edge_id, symptom_id, symptom_name,
                 disease_count, non_disease_count, lr_plus,
                 evidence_count) = row

                evidence_trail = self.get_edge_evidence_trail(edge_id)

                formatted_trail = [
                    {
                        "source_id":           ev["source_id"],
                        "source_type":         ev["source_type"],
                        "evidence_date":       (ev["evidence_date"].isoformat()
                                                if ev["evidence_date"] else None),
                        "disease_count_delta": ev["disease_count_delta"],
                        "extracted_at":        ev["extracted_at"].isoformat(),
                    }
                    for ev in evidence_trail
                ]

                symptoms[symptom_id] = {
                    "symptom_name":      symptom_name,
                    "disease_count":     disease_count,
                    "non_disease_count": non_disease_count,
                    "lr_plus":           lr_plus,
                    "evidence_count":    evidence_count,
                    "evidence_trail":    formatted_trail,
                }

        provenance = {
            "disease_id":   disease_id,
            "disease_name": disease_name,
            "last_updated": datetime.now().isoformat(),
            "symptoms":     symptoms,
        }

        output_path = os.path.join(self.provenance_dir, f"{disease_id}/provenance.json")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(provenance, f, indent=2)

        return output_path


if __name__ == "__main__":
    manager = KnowledgeGraphManager()
    print("Testing knowledge graph manager (LR+ mode)...")

    print("\n1. Testing get_edge:")
    edge = manager.get_edge("E05", "HP:0001824")   # hyperthyroidism → weight_loss
    if edge:
        print(f"   Found edge: {edge['disease_id']} -> {edge['symptom_id']}")
        print(f"   LR+: {edge['lr_plus']:.3f}  "
              f"(disease_count={edge['disease_count']}, "
              f"non_disease_count={edge['non_disease_count']})")
    else:
        print("   Edge not found")
