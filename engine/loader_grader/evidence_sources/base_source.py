"""
Base class for evidence sources.
"""

from abc import ABC, abstractmethod
from typing import Dict, List
import sys
import os

# Add parent directory to path
# Add project root to path so 'pipeline' is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class BaseEvidenceSource(ABC):
    """
    Abstract base class for evidence sources.

    Each evidence source must implement:
    - load_data(): Load raw data from source
    - validate_record(): Validate a single record
    - normalize_record(): Convert to standard format
    - queue_for_extraction(): Add validated records to extraction queue
    """

    def __init__(self, source_type: str):
        self.source_type = source_type

    @abstractmethod
    def load_data(self) -> List[Dict]:
        """Load raw data from source."""
        pass

    @abstractmethod
    def validate_record(self, record: Dict) -> bool:
        """Validate a single record."""
        pass

    @abstractmethod
    def normalize_record(self, record: Dict) -> Dict:
        """
        Normalize record to standard format:
        {
            'source_type': str,
            'source_id': str,
            'source_data': dict
        }
        """
        pass
