"""
engine/ingestion.py – inference-time utilities for the diagnostic engine.

Loads the disease-symptom knowledge graph from JSON files in the relation/
directory.

Concepts are identified by stable codes:
  diseases  → ICD-10 prefix from filename  (e.g. 'A00', 'C34', 'E05')
  symptoms  → HPO code from hpo_ids[0]    (e.g. 'HP:0002014')
            → LOCAL fallback               (e.g. 'LOCAL:rice_water_stool')

Both concept_id and human-readable name are available on each entry.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

# ── fixed paths ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
LOG_DIR      = PROJECT_ROOT / "log"

# KG JSON source – go one level up from engine/ to THU_project/relation/
RELATION_DIR = PROJECT_ROOT.parent / "relation"

from pipeline.module1_relation_extraction.llm_client import GeminiClient

# ── logging setup ──────────────────────────────────────────────────────────────
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("ingestion")


# ── helper utilities ───────────────────────────────────────────────────────────

def normalize_name(raw: str) -> str:
    """Normalise a disease/symptom name to a stable lowercase identifier.

    Examples:
        'Multiple Myeloma' → 'multiple_myeloma'
        'bone-pain'        → 'bone_pain'
        'Weight loss'      → 'weight_loss'
    """
    return raw.strip().lower().replace("-", "_").replace(" ", "_")


def _extract_disease_id(path: Path) -> str:
    """Extract ICD-10 code from a relation filename.

    'A00_cholera_clinical_symptoms.json' → 'A00'
    """
    return path.name.split("_")[0]


def _extract_symptom_id(sym: dict) -> str:
    """Return the stable concept_id for a symptom dict.

    Uses the first HPO code when available; falls back to LOCAL:norm_name.
    """
    hpo_ids = sym.get("hpo_ids", [])
    if hpo_ids:
        return hpo_ids[0]                                   # e.g. "HP:0002014"
    return "LOCAL:" + normalize_name(sym.get("name", ""))   # e.g. "LOCAL:rice_water_stool"


# ── knowledge graph ────────────────────────────────────────────────────────────

class KnowledgeGraph:
    """Loads the disease-symptom knowledge graph from JSON files.

    Reads all ``*_clinical_symptoms.json`` files in the relation directory.
    Diseases are keyed by ICD-10 code; symptoms by HPO/LOCAL code.
    Each entry carries both concept_id and human-readable name.
    """

    def __init__(self, relation_dir: Path = RELATION_DIR) -> None:
        self.relation_dir = relation_dir

        # disease_id → {concept_id, name, symptoms: [{concept_id, name}]}
        self._diseases: Dict[str, Dict] = {}
        # symptom_id → {concept_id, name}
        self._symptoms: Dict[str, Dict] = {}
        self._loaded: bool = False

    # ── public API ─────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load JSON data (idempotent – only runs once)."""
        if self._loaded:
            return
        self._load_json_dir(self.relation_dir)
        self._loaded = True
        logger.info(
            "KG loaded: %d diseases, %d symptoms, %d edges",
            len(self._diseases),
            len(self._symptoms),
            sum(len(d["symptoms"]) for d in self._diseases.values()),
        )

    def get_disease_symptoms(self, disease_id: str) -> List[Dict]:
        """Return [{concept_id, name}] for a given disease_id."""
        self.load()
        return self._diseases.get(disease_id, {}).get("symptoms", [])

    def get_all_symptoms(self) -> List[Dict]:
        """Return all unique symptoms across all diseases."""
        self.load()
        return list(self._symptoms.values())

    def is_known_disease(self, disease_id: str) -> bool:
        self.load()
        return disease_id in self._diseases

    def list_diseases(self) -> List[str]:
        """Return all disease concept_ids (ICD-10 codes)."""
        self.load()
        return list(self._diseases.keys())

    # ── private ────────────────────────────────────────────────────────────────

    def _load_json_dir(self, d: Path) -> None:
        for path in sorted(d.glob("*_clinical_symptoms.json")):
            self._load_json_file(path)

    def _load_json_file(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        disease_raw  = data.get("disease_name", "")
        disease_norm = normalize_name(disease_raw)
        if not disease_norm:
            logger.warning("Empty disease_name in %s, skipping", path.name)
            return

        disease_id = _extract_disease_id(path)

        if disease_id not in self._diseases:
            self._diseases[disease_id] = {
                "concept_id": disease_id,
                "name":       disease_norm,
                "symptoms":   [],
            }

        existing_ids = {s["concept_id"] for s in self._diseases[disease_id]["symptoms"]}

        for sym in data.get("clinical_symptoms", []):
            sym_norm = normalize_name(sym.get("name", ""))
            if not sym_norm:
                continue
            sym_id = _extract_symptom_id(sym)
            if sym_id in existing_ids:
                continue

            sym_entry = {"concept_id": sym_id, "name": sym_norm}
            self._symptoms[sym_id] = sym_entry
            self._diseases[disease_id]["symptoms"].append(sym_entry)
            existing_ids.add(sym_id)


# ── symptom extractor ─────────────────────────────────────────────────────────

class SymptomExtractor:
    """Task-specific symptom extractor wrapping GeminiClient."""

    def __init__(self, kg: KnowledgeGraph) -> None:
        self.kg = kg
        kg.load()
        self._llm: Optional[GeminiClient] = None

    def _llm_client(self) -> GeminiClient:
        if self._llm is None:
            self._llm = GeminiClient()
        return self._llm

    def extract_for_disease(self, text: str, disease_id: str) -> List[Dict]:
        """Extract symptoms present in *text* that are known for *disease_id*.

        Returns [{concept_id, name, confidence, evidence}].
        """
        candidates = self.kg.get_disease_symptoms(disease_id)
        if not candidates:
            logger.warning("No KG candidates for disease_id '%s'.", disease_id)
            return []
        return self._call_llm(text, disease_id, candidates)

    def extract_all(self, text: str) -> List[Dict]:
        """Extract symptoms against ALL known symptoms."""
        candidates = self.kg.get_all_symptoms()
        if not candidates:
            return []
        return self._call_llm(text, "unknown", candidates)

    def _call_llm(self, text: str, disease_id: str, candidates: List[Dict]) -> List[Dict]:
        # Build name→concept_id map for reverse lookup after LLM returns names
        name_to_id = {c["name"]: c["concept_id"] for c in candidates}
        try:
            matches = self._llm_client().match_symptoms_direct(
                case_vignette=text,
                disease_name=disease_id,
                symptom_candidates=candidates,
            )
            results = []
            for m in matches:
                sym_name = m["name"]
                sym_id   = name_to_id.get(sym_name, "LOCAL:" + normalize_name(sym_name))
                results.append({
                    "concept_id": sym_id,
                    "name":       sym_name,
                    "confidence": m["confidence"],
                    "evidence":   m.get("evidence", ""),
                })
            return results
        except Exception as e:
            logger.error("LLM extraction failed: %s", e)
            return []
