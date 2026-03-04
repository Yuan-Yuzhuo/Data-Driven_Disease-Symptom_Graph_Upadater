"""
USMLE evidence source loader.

Loads USMLE clinical cases and queues them for relation extraction.
Pre-filters cases by checking if diagnosis exists in knowledge graph.
"""

import os
import sys
import json
import pandas as pd
from typing import Dict, List
from tqdm import tqdm

# Add parent directory to path
# Add project root to path so 'pipeline' is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from loader_grader.evidence_sources.base_source import BaseEvidenceSource
from db.db_config import get_cursor


class USMLESource(BaseEvidenceSource):
    """
    USMLE clinical case evidence source.

    Input: CSV file with columns: case_id, case_vignette, answer, category
    Output: Filtered cases queued for extraction (only diseases in graph)
    """

    def __init__(self, csv_path: str):
        super().__init__(source_type='USMLE')
        self.csv_path = csv_path
        self.disease_names = self._load_disease_names()

    def _load_disease_names(self) -> set:
        """Load all disease names from database for pre-filtering."""
        disease_names = set()

        with get_cursor(commit=False) as cursor:
            cursor.execute("""
                SELECT DISTINCT name
                FROM concepts
                WHERE type LIKE '%Disease%'
                   OR type LIKE '%Syndrome%'
                   OR type LIKE '%Pathologic Function%'
            """)
            for row in cursor.fetchall():
                disease_names.add(row[0])

        print(f"   Loaded {len(disease_names)} disease names for filtering")
        return disease_names

    def load_data(self) -> List[Dict]:
        """Load USMLE cases from CSV."""
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"USMLE CSV not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path, encoding="utf-8")
        print(f"   Loaded {len(df)} USMLE cases from {self.csv_path}")

        # Convert to list of dicts
        records = df.to_dict('records')
        return records

    def validate_record(self, record: Dict) -> bool:
        """
        Validate USMLE case record.

        Required fields: case_vignette, answer, case_id
        """
        # Allow missing case_id in source CSV; we'll generate an ID if absent
        required_fields = ['case_vignette', 'answer']

        for field in required_fields:
            if field not in record or pd.isna(record[field]) or str(record[field]).strip() == '':
                return False

        return True

    def _check_disease_in_graph(self, diagnosis: str) -> bool:
        """Check if diagnosis exists in knowledge graph using fuzzy name match."""
        diagnosis_norm = diagnosis.lower().strip().replace("-", "_").replace(" ", "_")
        # Exact normalised-name match against concepts
        with get_cursor(commit=False) as cursor:
            cursor.execute("""
                SELECT name FROM concepts
                WHERE name = %s
                  AND (type LIKE '%%Disease%%'
                       OR type LIKE '%%Syndrome%%'
                       OR type LIKE '%%Pathologic Function%%')
                LIMIT 1
            """, (diagnosis_norm,))
            if cursor.fetchone():
                return True

        # Fall back to case-insensitive original-text match
        with get_cursor(commit=False) as cursor:
            cursor.execute("""
                SELECT name FROM concepts
                WHERE LOWER(name) = %s
                  AND (type LIKE '%%Disease%%'
                       OR type LIKE '%%Syndrome%%'
                       OR type LIKE '%%Pathologic Function%%')
                LIMIT 1
            """, (diagnosis.lower().strip(),))
            return cursor.fetchone() is not None

    def normalize_record(self, record: Dict) -> Dict:
        """
        Normalize USMLE case to standard format.

        Output format:
        {
            'source_type': 'USMLE',
            'source_id': case_id,
            'source_data': {
                'case_vignette': str,
                'diagnosis': str,
                'category': str
            }
        }
        """
        # Prefer explicit case_id from CSV; fall back to generated id if present
        case_id = None
        if 'case_id' in record and not pd.isna(record.get('case_id')) and str(record.get('case_id')).strip() != '':
            case_id = str(record.get('case_id'))
        elif '_generated_case_id' in record:
            case_id = str(record.get('_generated_case_id'))

        return {
            'source_type': self.source_type,
            'source_id': case_id,
            'source_data': {
                'case_vignette': str(record['case_vignette']),
                'diagnosis': str(record['answer']),
                'category': str(record.get('category', 'unknown'))
            }
        }

    def load_and_filter(self) -> List[Dict]:
        """
        Load, validate, and filter USMLE cases by disease presence in graph.

        Returns normalized records ready for grading or direct queuing,
        WITHOUT inserting anything into the database.

        Each returned record has the shape:
            {'source_type': str, 'source_id': str, 'source_data': {...}}
        """
        print(f"\n  Source: {self.csv_path}")
        records = self.load_data()
        total = len(records)
        n_valid = n_graph = 0
        normalized_records: List[Dict] = []

        for idx, record in enumerate(tqdm(records, desc="  Loading & filtering")):
            if not self.validate_record(record):
                continue
            n_valid += 1

            if not self._check_disease_in_graph(record['answer']):
                continue
            n_graph += 1

            if 'case_id' not in record or pd.isna(record.get('case_id')) or str(record.get('case_id')).strip() == '':
                record['_generated_case_id'] = f"USMLE_{idx + 1}"

            normalized_records.append(self.normalize_record(record))

        print(f"  Valid: {n_valid}/{total}  |  Disease in graph: {n_graph}/{n_valid}")
        return normalized_records

    def queue_records(self, records: List[Dict]) -> Dict:
        """
        Insert pre-selected normalized records into extraction_queue.

        Args:
            records: Normalized record dicts (output of load_and_filter(),
                     already graded / filtered externally).

        Returns:
            {'queued': int, 'skipped': int}
        """
        stats = {'queued': 0, 'skipped': 0}

        with get_cursor() as cursor:
            for normalized in tqdm(records, desc="  Queuing"):
                try:
                    cursor.execute("""
                        INSERT INTO extraction_queue (
                            source_type, source_id, source_data, status
                        )
                        VALUES (%s, %s, %s::jsonb, 'PENDING')
                        ON CONFLICT (source_type, source_id) DO NOTHING
                    """, (
                        normalized['source_type'],
                        normalized['source_id'],
                        json.dumps(normalized['source_data'])
                    ))

                    if cursor.rowcount > 0:
                        stats['queued'] += 1
                    else:
                        stats['skipped'] += 1

                except Exception as e:
                    print(f"\n  Warning: Failed to queue {normalized['source_id']}: {e}")
                    stats['skipped'] += 1

        return stats



