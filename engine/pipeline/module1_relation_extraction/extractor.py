"""
Relation extraction engine.

Extracts disease-symptom relations from clinical cases using LLM direct matching.
"""

import logging
import os
import sys
import json
import re
import signal
import datetime
from typing import List, Dict, Optional
from tqdm import tqdm


logging.basicConfig(
    filename="debug.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    encoding="utf-8"
)


# Add project root to path so 'pipeline' is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pipeline.module1_relation_extraction.llm_client import GeminiClient
from pipeline.module1_relation_extraction.concept_matcher import ConceptMatcher
from db.db_config import get_cursor

_CASE_TIMEOUT_SECS = 60


class _CaseTimeout(BaseException):
    """Raised by SIGALRM when a single case exceeds _CASE_TIMEOUT_SECS."""


def _alarm_handler(signum, frame):
    raise _CaseTimeout()


class RelationExtractor:
    """
    Extracts disease-symptom relations from queued clinical cases.

    Process:
    1. Poll extraction_queue for PENDING cases
    2. Extract symptoms using LLM
    3. Match diagnosis to disease CID
    4. Match symptoms to symptom CIDs (using disease context)
    5. Create disease-symptom pairs
    6. Update queue status
    """

    def __init__(self, llm_client: GeminiClient, concept_matcher: ConceptMatcher):
        self.llm_client = llm_client
        self.concept_matcher = concept_matcher

    def process_queue(
        self,
        batch_size: int = 100,
        max_cases: Optional[int] = None
    ) -> List[Dict]:
        """
        Process pending cases from extraction queue.

        Args:
            batch_size: Number of cases to process in one batch
            max_cases: Maximum number of cases to process (None = all)

        Returns:
            List of extracted relations with metadata
        """
        print("\nProcessing extraction queue")

        pending_cases = self._get_pending_cases(batch_size, max_cases)
        print(f"  Found {len(pending_cases)} pending cases")

        if not pending_cases:
            return []

        extracted_relations: List[Dict] = []

        for case in tqdm(pending_cases, desc="  Extracting relations"):
            extracted_symptoms = None  # for debug logging in exception
            try:
                signal.signal(signal.SIGALRM, _alarm_handler)
                signal.alarm(_CASE_TIMEOUT_SECS)
                try:
                    relations = self._process_case(case)
                except _CaseTimeout:
                    print(f"\n  Timeout ({_CASE_TIMEOUT_SECS}s): skipping case {case['source_id']}")
                    self._update_queue_status(
                        case['queue_id'],
                        'SKIPPED',
                        error_message=f'Timeout: exceeded {_CASE_TIMEOUT_SECS}s'
                    )
                    continue
                finally:
                    signal.alarm(0)

                if not relations:
                    print(f"  Skipping case {case['source_id']} (no matched relations)")
                    self._update_queue_status(
                        case['queue_id'],
                        'SKIPPED',
                        error_message='No symptom matches'
                    )
                    continue

                extracted_relations.extend(relations)
                # Leave status as IN_PROCESSING; run_pipeline will mark
                # COMPLETED in bulk after LR weights are committed.


            except Exception as e:
                error_msg = str(e)
                print(f"\n  Error processing case {case['source_id']}: {repr(error_msg)}")

                self._update_queue_status(
                    case['queue_id'],
                    'FAILED',
                    error_message=error_msg
                )

                # Debug dump (best effort)
                try:
                    import traceback, datetime
                    debug_path = os.path.join(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'tmp_debug_llm.txt'
                    )
                    with open(debug_path, 'a') as fh:
                        fh.write(
                            '\n==== ERROR CASE: '
                            + str(case.get('source_id'))
                            + ' @ '
                            + datetime.datetime.utcnow().isoformat()
                            + '\n'
                        )
                        fh.write('Error: ' + repr(error_msg) + '\n')
                        fh.write('Traceback:\n')
                        fh.write(traceback.format_exc())
                        fh.write('\nExtracted symptoms repr:\n')
                        try:
                            fh.write(repr(extracted_symptoms)[:2000] + '\n')
                        except Exception:
                            fh.write('<failed to repr extracted_symptoms>\n')
                except Exception:
                    pass
                
        with get_cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*) 
                FROM extraction_queue
                WHERE status = 'PENDING'
            """)

            count = cursor.fetchone()[0]
            print(f"Left pending count: {count}")

        print(f"\n  ✓ Extracted {len(extracted_relations)} disease-symptom relations")
        return extracted_relations

    def _get_pending_cases(
        self,
        batch_size: int,
        max_cases: Optional[int]
    ) -> List[Dict]:
        """Fetch pending cases and immediately mark them IN_PROCESSING (same transaction)."""
        limit = min(batch_size, max_cases) if max_cases else batch_size

        with get_cursor() as cursor:
            cursor.execute("""
                SELECT queue_id, source_type, source_id, source_data
                FROM extraction_queue
                WHERE status = 'PENDING'
                ORDER BY created_at
                LIMIT %s
                FOR UPDATE SKIP LOCKED
            """, (limit,))

            rows = cursor.fetchall()
            if not rows:
                return []

            queue_ids = [r[0] for r in rows]
            cursor.execute("""
                UPDATE extraction_queue
                SET status = 'IN_PROCESSING'
                WHERE queue_id = ANY(%s)
            """, (queue_ids,))

            return [
                {
                    'queue_id':    queue_id,
                    'source_type': source_type,
                    'source_id':   source_id,
                    'source_data': source_data,
                }
                for queue_id, source_type, source_id, source_data in rows
            ]

    def _process_case(self, case: Dict) -> List[Dict]:
        """
        Process a single case to extract disease-symptom relations using direct matching.
        """
        source_data = case['source_data']
        case_vignette = source_data['case_vignette']
        diagnosis = source_data['diagnosis']
        case_id = case['source_id']

        # Create detailed log entry
        log_entry = {
            "case_id": case_id,
            "diagnosis": diagnosis,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        logging.info("=" * 80)
        logging.info("Processing case_id=%s", case_id)
        logging.info("Diagnosis=%s", diagnosis)
        logging.info("Case_vignette=%s", case_vignette[:200] + ("..." if len(case_vignette) > 200 else ""))

        # Step 1: Match diagnosis to disease concept_id (ICD-10 code)
        disease_matches = self.concept_matcher.match_disease(diagnosis, threshold=0.8, top_k=1)
        if not disease_matches:
            logging.error("No disease match found for: %s", diagnosis)
            raise ValueError(f"No disease match found for: {diagnosis}")

        disease_match = disease_matches[0]
        disease_id   = disease_match['concept_id']
        disease_name = disease_match['name']

        log_entry["disease_id"]   = disease_id
        log_entry["disease_name"] = disease_name
        log_entry["disease_match_confidence"] = disease_match.get('confidence', 0.0)

        logging.info("Matched disease: id=%s name=%s with confidence %.2f",
                     disease_id, disease_name, disease_match.get('confidence', 0.0))

        # Step 2: Get symptom candidates from knowledge graph
        symptom_candidates = self.concept_matcher.get_disease_symptom_candidates(disease_id)

        if not symptom_candidates:
            logging.warning("No symptom candidates found for disease %s", disease_name)
            log_entry["symptom_candidates_count"] = 0
            log_entry["matched_symptoms"] = []
            self._write_case_log(log_entry)
            return []

        log_entry["symptom_candidates_count"] = len(symptom_candidates)
        logging.info("Found %d symptom candidates for disease %s", len(symptom_candidates), disease_name)

        # Step 3: Direct LLM matching - one step!
        matched_symptoms = self.llm_client.match_symptoms_direct(
            case_vignette=case_vignette,
            disease_name=disease_name,
            symptom_candidates=symptom_candidates
        )

        log_entry["matched_symptoms_count"] = len(matched_symptoms)
        log_entry["matched_symptoms"] = []

        logging.info("LLM matched %d symptoms:", len(matched_symptoms))

        # Validate: reject any name the LLM invented that is not in the candidate list.
        valid_candidate_names = {c['name'] for c in symptom_candidates}
        # Map name → concept_id for the candidates we passed to the LLM
        name_to_sym_id = {c['name']: c['concept_id'] for c in symptom_candidates}

        # Step 4: Build relations
        relations: List[Dict] = []

        for match in matched_symptoms:
            symptom_name = match['name']
            if symptom_name not in valid_candidate_names:
                logging.warning(
                    "  ✗ Skipping invalid symptom name %s (not in candidate list)",
                    symptom_name,
                )
                continue
            symptom_id = name_to_sym_id[symptom_name]
            confidence = match['confidence']
            evidence = match.get('evidence', '')

            logging.info("  ✓ %s (id=%s) - confidence: %.2f - evidence: %s",
                        symptom_name, symptom_id, confidence, evidence[:100])

            log_entry["matched_symptoms"].append({
                "symptom_id":   symptom_id,
                "symptom_name": symptom_name,
                "confidence":   confidence,
                "evidence":     evidence,
            })

            relations.append({
                'queue_id':    case['queue_id'],
                'source_type': case['source_type'],
                'source_id':   case['source_id'],
                'disease_id':   disease_id,
                'disease_name': disease_name,
                'symptom_id':   symptom_id,
                'symptom_name': symptom_name,
                'symptom_text': evidence,
                'extraction_confidence': confidence,
                'case_vignette': case_vignette,
                'diagnosis':    diagnosis,
            })

        if not relations:
            logging.warning("No symptom matches found for case %s", case_id)

        # Write detailed log
        self._write_case_log(log_entry)
        logging.info("=" * 80 + "\n")

        return relations

    def _write_case_log(self, log_entry: Dict):
        """Write detailed case processing log to JSON file."""
        try:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            log_dir = os.path.join(base_dir, 'logs', 'case_matching')
            os.makedirs(log_dir, exist_ok=True)

            case_id = log_entry.get('case_id', 'unknown')
            fname = os.path.join(log_dir, f"{case_id}.json")

            with open(fname, 'w', encoding='utf-8') as fh:
                json.dump(log_entry, fh, ensure_ascii=False, indent=2)

        except Exception as e:
            logging.error("Failed to write case log: %s", e)

    def _update_queue_status(
        self,
        queue_id: int,
        status: str,
        error_message: Optional[str] = None
    ):
        """Update extraction queue status."""
        with get_cursor() as cursor:
            cursor.execute("""
                UPDATE extraction_queue
                SET status = %s,
                    error_message = %s,
                    processed_at = NOW()
                WHERE queue_id = %s
            """, (status, error_message, queue_id))


if __name__ == '__main__':
    print("Initializing relation extractor...")

    llm_client = GeminiClient()
    concept_matcher = ConceptMatcher(llm_client=llm_client)
    extractor = RelationExtractor(llm_client, concept_matcher)

    relations = extractor.process_queue(batch_size=10, max_cases=10)

    print(f"\nExtracted {len(relations)} relations:")
    for r in relations[:5]:
        print(f"  {r['disease_name']} -> {r['symptom_name']}")
        try:
            conf_val = float(r.get('extraction_confidence', 0.0))
            print(f"    (confidence: {conf_val:.2f})")
        except Exception:
            print(f"    (confidence: {r.get('extraction_confidence')})")
