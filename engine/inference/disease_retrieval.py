"""
engine/disease_retrieval.py – symptom-based disease candidate retrieval.

Builds an in-memory index:  symptom_id → {disease_id: LR+}
from the PostgreSQL edges_symptom table.

Concepts are identified by stable codes:
  diseases  → ICD-10 code  (e.g. 'A00', 'C34', 'E05')
  symptoms  → HPO code     (e.g. 'HP:0002014')
            → LOCAL code   (e.g. 'LOCAL:rice_water_stool')
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.ingestion import LOG_DIR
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
logger = logging.getLogger("disease_retrieval")


class DiseaseIndex:
    """In-memory index for fast symptom → disease retrieval.

    Populated lazily from the PostgreSQL ``edges_symptom`` table.
    Both keys are concept_ids stored in the DB.

    Structure
    ---------
    _sym_to_diseases : symptom_id → {disease_id: LR+}
    _disease_lr      : disease_id → {symptom_id: LR+}
    """

    def __init__(self) -> None:
        self._sym_to_diseases: Dict[str, Dict[str, float]] = {}
        self._disease_lr:      Dict[str, Dict[str, float]] = {}
        self._loaded:          bool = False

    # ── public API ─────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load all edge LR+ values from PostgreSQL (idempotent)."""
        if self._loaded:
            return

        with get_cursor(commit=False) as cursor:
            cursor.execute("""
                SELECT disease_id, symptom_id, lr_plus
                FROM   edges_symptom
                WHERE  lr_plus IS NOT NULL
            """)
            rows = cursor.fetchall()

        for disease_id, symptom_id, lr_plus in rows:
            lr = float(lr_plus)
            self._disease_lr.setdefault(disease_id, {})[symptom_id] = lr
            self._sym_to_diseases.setdefault(symptom_id, {})[disease_id] = lr

        self._loaded = True
        logger.info(
            "DiseaseIndex loaded from DB: %d diseases, %d unique symptom keys",
            len(self._disease_lr), len(self._sym_to_diseases),
        )

    def retrieve_top_k(
        self,
        symptom_ids: List[str],
        top_k:       int = 5,
    ) -> List[Tuple[str, float, Dict[str, float]]]:
        """Score diseases by summing LR+ for each input symptom_id.

        Parameters
        ----------
        symptom_ids : list of concept_ids (HPO codes or LOCAL codes)
        top_k       : maximum number of results

        Returns
        -------
        Sorted list of ``(disease_id, total_score, {symptom_id: lr})``
        tuples, highest score first.
        """
        self.load()

        scores:  Dict[str, float]            = {}
        matched: Dict[str, Dict[str, float]] = {}

        for sym_id in symptom_ids:
            if sym_id not in self._sym_to_diseases:
                continue
            for disease_id, lr in self._sym_to_diseases[sym_id].items():
                scores[disease_id] = scores.get(disease_id, 0.0) + lr
                matched.setdefault(disease_id, {})[sym_id] = lr

        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        return [
            (disease_id, score, matched.get(disease_id, {}))
            for disease_id, score in ranked
        ]

    def get_lr(self, disease_id: str, symptom_id: str) -> float:
        """Look up the stored LR+ for a single disease–symptom pair."""
        self.load()
        return self._disease_lr.get(disease_id, {}).get(symptom_id, 0.0)

    def list_diseases(self) -> List[str]:
        """Return all indexed disease_ids (ICD-10 codes)."""
        self.load()
        return list(self._disease_lr.keys())
