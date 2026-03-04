"""
Concept matcher for disease identification.

Maps diagnosis text to disease concept_ids using fuzzy matching.
Provides symptom candidates (name + concept_id) for direct LLM matching.

Concepts are identified by stable codes:
  diseases  → ICD-10 code  (e.g. 'A00', 'C34', 'E05')
  symptoms  → HPO code     (e.g. 'HP:0002014')
            → LOCAL code   (e.g. 'LOCAL:rice_water_stool') when no HPO match exists
"""

import logging
import os
import sys
from typing import List, Dict, Optional

from rapidfuzz import fuzz, process

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from db.db_config import get_cursor
from pipeline.module1_relation_extraction.llm_client import GeminiClient

logging.basicConfig(
    filename="debug.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    encoding="utf-8",
)


class ConceptMatcher:
    """
    Fuzzy matcher for mapping diagnosis text to disease concept_ids.

    Loads all concepts and disease-symptom edges from the database.
    Primary keys are ICD-10 codes (diseases) or HPO/LOCAL codes (symptoms).
    Fuzzy matching is performed on the human-readable name column.
    """

    def __init__(self, llm_client: GeminiClient):
        # concept_id → {name, type}
        self.concepts: Dict[str, Dict] = {}
        # name → concept_id  (for reverse lookup after fuzzy match)
        self._name_to_id: Dict[str, str] = {}
        # disease_id → set(symptom_ids)
        self.disease_symptoms: Dict[str, set] = {}

        self.llm_client = llm_client

        self._load_concepts()
        self._load_disease_symptom_edges()

    def _load_concepts(self) -> None:
        """Load all concepts (diseases + symptoms) from the database."""
        print("  Loading concepts...")
        with get_cursor(commit=False) as cursor:
            cursor.execute("SELECT concept_id, name, type FROM concepts")
            for concept_id, name, ctype in cursor.fetchall():
                self.concepts[concept_id] = {"name": name, "type": ctype or ""}
                self._name_to_id[name] = concept_id
        print(f"    Loaded {len(self.concepts):,} concepts")

    def _load_disease_symptom_edges(self) -> None:
        """Load existing disease-symptom edges."""
        print("  Loading disease-symptom edges...")
        with get_cursor(commit=False) as cursor:
            cursor.execute("SELECT disease_id, symptom_id FROM edges_symptom")
            for disease_id, symptom_id in cursor.fetchall():
                self.disease_symptoms.setdefault(disease_id, set()).add(symptom_id)
        total = sum(len(v) for v in self.disease_symptoms.values())
        print(f"    Loaded {total:,} disease-symptom edges")

    def get_disease_symptom_candidates(self, disease_id: str) -> List[Dict]:
        """Return symptom candidates for a disease as a list of {name, concept_id} dicts.

        Args:
            disease_id: disease concept_id, e.g. "E05" for hyperthyroidism

        Returns:
            [{"name": "weight_loss", "concept_id": "HP:0001824"}, ...]
        """
        if disease_id not in self.disease_symptoms:
            return []

        return [
            {
                "name":       self.concepts[sym_id]["name"],
                "concept_id": sym_id,
            }
            for sym_id in self.disease_symptoms[disease_id]
            if sym_id in self.concepts
        ]

    def match_disease(
        self,
        diagnosis_text: str,
        threshold: float = 0.8,
        top_k: int = 3,
    ) -> List[Dict]:
        """Fuzzy-match a diagnosis string to known disease names.

        Matching is done on the human-readable name column; the result
        includes the stable concept_id (ICD-10 code).

        Args:
            diagnosis_text: raw diagnosis string from a case vignette
            threshold:      minimum fuzzy-match confidence (0–1)
            top_k:          maximum results to return

        Returns:
            [{"concept_id": "E05", "name": "hyperthyroidism",
              "type": "...", "confidence": 0.95}, ...]
        """
        diagnosis_lower = diagnosis_text.lower().strip()

        # Collect (name, concept_id) pairs for disease concepts only
        disease_entries: List[tuple] = [
            (info["name"], concept_id)
            for concept_id, info in self.concepts.items()
            if (
                "Disease"            in info["type"]
                or "Syndrome"        in info["type"]
                or "Pathologic Function" in info["type"]
            )
        ]

        if not disease_entries:
            return []

        disease_names = [e[0] for e in disease_entries]

        matches = process.extract(
            diagnosis_lower,
            disease_names,
            scorer=fuzz.ratio,
            limit=top_k * 3,
        )

        results = []
        seen: set = set()

        for matched_name, score, _ in matches:
            confidence = score / 100.0
            if confidence < threshold:
                continue
            concept_id = self._name_to_id.get(matched_name)
            if concept_id is None or concept_id in seen:
                continue
            seen.add(concept_id)
            results.append({
                "concept_id": concept_id,
                "name":       matched_name,
                "type":       self.concepts[concept_id]["type"],
                "confidence": confidence,
            })
            if len(results) >= top_k:
                break

        return results


if __name__ == "__main__":
    print("Testing concept matcher...")
    print("For comprehensive testing, please use: python test_direct_matching.py")
