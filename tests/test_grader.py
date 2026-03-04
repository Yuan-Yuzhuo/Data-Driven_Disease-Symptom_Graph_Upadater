"""
tests/test_grader.py – unit tests for LLM-based case grading (loader_grader).

The old rule-based engine.case_grader has been replaced by the LLM grading
in engine/loader_grader/llm_client_grade.py and engine/loader_grader/loader_grader.py.

Run with:
    cd /home/admin_02/THU_project_copy
    python -m pytest tests/test_grader.py -v
"""

import sys
from pathlib import Path
from typing import Dict, List
from unittest.mock import MagicMock, patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Add engine/ to path so loader_grader.* is importable (mirrors loader_grader.py)
_engine_dir = str(PROJECT_ROOT / "engine")
if _engine_dir not in sys.path:
    sys.path.insert(0, _engine_dir)


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_record(vignette: str, diagnosis: str, case_id: str = "USMLE_1") -> Dict:
    return {
        "source_type": "USMLE",
        "source_id": case_id,
        "source_data": {
            "case_vignette": vignette,
            "diagnosis": diagnosis,
            "category": "test",
        },
    }


def _records(n: int, diagnosis: str = "test_disease") -> List[Dict]:
    return [_make_record(f"Patient vignette {i}", diagnosis, f"USMLE_{i}") for i in range(n)]


def _mock_source_manager(queued: int = 0, skipped: int = 0):
    """Return a mock USMLESource with queue_records pre-configured."""
    sm = MagicMock()
    sm.queue_records.return_value = {"queued": queued, "skipped": skipped}
    return sm


# ── llm_client_grade.Client ────────────────────────────────────────────────────

class TestLLMClientGradeResponse:
    """Tests that Client.case_grading() returns the expected schema."""

    def _make_client(self, grade: str) -> "loader_grader.llm_client_grade.Client":
        from loader_grader.llm_client_grade import Client
        client = Client.__new__(Client)

        mock_resp = MagicMock()
        mock_resp.choices[0].message.content = (
            f'{{"count": 4, "terms": [], "specific": [], "moderate": [], '
            f'"generic": [], "flags": {{"contradiction": false, '
            f'"implausible_values": false}}, "grade": "{grade}", "why": []}}'
        )
        mock_openai = MagicMock()
        mock_openai.chat.completions.create.return_value = mock_resp
        client.client = mock_openai
        client.model_name = "test-model"
        client.last_request_time = 0
        client.min_request_interval = 0
        return client

    def test_returns_dict_with_grade_high(self):
        from loader_grader.llm_client_grade import Client
        client = self._make_client("HIGH")
        result = client.case_grading("A patient presents with chest pain and fever.")
        assert isinstance(result, dict)
        assert result.get("grade") == "HIGH"

    @pytest.mark.parametrize("grade", ["HIGH", "UNCERTAIN", "LOW"])
    def test_all_grade_values(self, grade):
        client = self._make_client(grade)
        result = client.case_grading("test vignette")
        assert result["grade"] == grade


# ── case_grade function ───────────────────────────────────────────────────────

class TestCaseGrade:
    """Tests for case_grade() in loader_grader.py."""

    def test_returns_grade_counts_dict(self):
        from loader_grader.loader_grader import case_grade

        records = _records(3, "diabetes_mellitus")
        sm = _mock_source_manager(queued=3)

        mock_client = MagicMock()
        mock_client.case_grading.return_value = {"grade": "HIGH"}

        with patch("loader_grader.loader_grader.GradeClient", return_value=mock_client):
            counts = case_grade(records, sm, grade_threshold=2)

        assert isinstance(counts, dict)
        assert set(counts.keys()) >= {"HIGH", "UNCERTAIN", "LOW", "ERROR"}

    def test_high_count_matches_llm_response(self):
        from loader_grader.loader_grader import case_grade

        records = _records(4, "hypertension")
        sm = _mock_source_manager(queued=4)

        mock_client = MagicMock()
        mock_client.case_grading.return_value = {"grade": "HIGH"}

        with patch("loader_grader.loader_grader.GradeClient", return_value=mock_client):
            counts = case_grade(records, sm, grade_threshold=2)

        assert counts["HIGH"] == 4

    def test_below_threshold_skips_queuing(self):
        """When no disease has enough HIGH cases, queue_records is not called."""
        from loader_grader.loader_grader import case_grade

        records = _records(1, "rare_disease")  # only 1 HIGH but threshold=5
        sm = _mock_source_manager()

        mock_client = MagicMock()
        mock_client.case_grading.return_value = {"grade": "HIGH"}

        with patch("loader_grader.loader_grader.GradeClient", return_value=mock_client):
            counts = case_grade(records, sm, grade_threshold=5)

        sm.queue_records.assert_not_called()

    def test_error_handling_increments_error_count(self):
        from loader_grader.loader_grader import case_grade

        records = _records(2, "some_disease")
        sm = _mock_source_manager()

        mock_client = MagicMock()
        mock_client.case_grading.side_effect = RuntimeError("LLM failed")

        with patch("loader_grader.loader_grader.GradeClient", return_value=mock_client):
            counts = case_grade(records, sm, grade_threshold=1)

        assert counts["ERROR"] == 2

    def test_uncertain_grade_not_queued(self):
        from loader_grader.loader_grader import case_grade

        records = _records(3, "some_disease")
        sm = _mock_source_manager()

        mock_client = MagicMock()
        mock_client.case_grading.return_value = {"grade": "UNCERTAIN"}

        with patch("loader_grader.loader_grader.GradeClient", return_value=mock_client):
            counts = case_grade(records, sm, grade_threshold=1)

        assert counts["UNCERTAIN"] == 3
        sm.queue_records.assert_not_called()
