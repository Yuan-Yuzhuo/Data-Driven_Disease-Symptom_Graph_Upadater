"""
Evidence processing module.

Converts assessed evidence into LR+ count contributions.

Each confirmed symptom occurrence in a disease case contributes
disease_count_delta = 1 to the (disease, symptom) edge.
The LR+ is recomputed by LRUpdater once all count deltas are accumulated.
"""

from typing import Dict, List


class EvidenceProcessor:
    """
    Processes assessed evidence into LR+ count update parameters.

    Each evidence record represents one confirmed presence of a symptom in a
    disease case.  The contribution is a simple integer delta:
        disease_count_delta = 1   (the symptom appeared in this disease case)

    LR+ is NOT computed here — it is recomputed by LRUpdater after the edge
    counts are updated, using the disease-level case totals supplied by the
    caller.
    """

    def batch_process(self, assessed_relations: List[Dict]) -> List[Dict]:
        """
        Process a batch of assessed relations.

        Args:
            assessed_relations: List of confirmed disease-symptom relations.

        Returns:
            List of evidence records ready for database insertion.
        """
        return [self.process_single(r) for r in assessed_relations]

    def process_single(self, relation: Dict) -> Dict:
        """
        Process a single relation into an evidence record.

        Each confirmed occurrence increments disease_count by 1 for the
        (disease_name, symptom_name) edge.

        Args:
            relation: Dict with at minimum:
                disease_name, symptom_name, source_type, source_id,
                and optional case_vignette, diagnosis, symptom_text.

        Returns:
            Evidence record dict ready for database insertion.
        """
        return {
            # Edge identification (stable codes)
            'disease_id': relation['disease_id'],
            'symptom_id': relation['symptom_id'],

            # Source information
            'source_type': relation['source_type'],
            'source_id':   relation['source_id'],
            'source_metadata': {
                'case_vignette': relation.get('case_vignette', ''),
                'diagnosis':     relation.get('diagnosis', ''),
                'symptom_text':  relation.get('symptom_text', ''),
                'disease_id':    relation.get('disease_id', ''),
                'disease_name':  relation.get('disease_name', ''),
                'symptom_id':    relation.get('symptom_id', ''),
                'symptom_name':  relation.get('symptom_name', ''),
            },
            'evidence_text':     relation.get('symptom_text', ''),
            'extraction_method': 'LLM',

            # LR+ count contribution: each confirmed presence = +1 to disease_count
            'disease_count_delta': 1,

            # Metadata
            'evidence_date': None,  # USMLE cases don't have specific dates
        }


if __name__ == '__main__':
    processor = EvidenceProcessor()

    test_relation = {
        'source_type':   'USMLE',
        'source_id':     'case_123',
        'disease_id':    'C90',
        'disease_name':  'multiple_myeloma',
        'symptom_id':    'HP:0001824',
        'symptom_name':  'weight_loss',
        'symptom_text':  'patient lost 10 kg in 3 months',
        'case_vignette': 'A 60-year-old man presents with...',
        'diagnosis':     'multiple_myeloma',
    }

    evidence = processor.process_single(test_relation)
    print("Evidence Processing (LR+ mode):")
    print(f"  disease_count_delta: {evidence['disease_count_delta']}"
          "  ← +1 confirmed symptom occurrence")
    print("\nLR+ is recomputed by LRUpdater after accumulating edge counts.")
