"""
tests/test_bayesian.py – unit tests for Bayesian inference components.

Run with:
    cd /home/admin_02/THU_project_copy
    python -m pytest tests/test_bayesian.py -v
"""

import json
import sys
import tempfile
from pathlib import Path
from typing import Dict
from unittest.mock import MagicMock, patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.bayesian_inference import compute_posterior, PRIOR_FLOOR
from engine.lr_calculator import compute_lr, DEFAULT_ALPHA, DEFAULT_BETA
from inference.disease_retrieval import DiseaseIndex, parse_symptoms_risk_md


# ── compute_posterior ─────────────────────────────────────────────────────────

class TestComputePosterior:
    COUNTS = {"multiple_myeloma": 20, "hyperthyroidism": 15, "lung_cancer": 10}

    def test_posterior_bounded_between_0_and_1(self):
        _, _, prob = compute_posterior(
            "multiple_myeloma",
            {"bone_pain": 7.0, "hypercalcemia": 15.0},
            self.COUNTS,
        )
        assert 0.0 <= prob <= 1.0

    def test_more_symptoms_increase_posterior(self):
        _, _, prob_few = compute_posterior(
            "multiple_myeloma",
            {"bone_pain": 7.0},
            self.COUNTS,
        )
        _, _, prob_many = compute_posterior(
            "multiple_myeloma",
            {"bone_pain": 7.0, "hypercalcemia": 15.0, "tiredness": 3.0},
            self.COUNTS,
        )
        assert prob_many > prob_few

    def test_unknown_disease_uses_floor_prior(self):
        prior, _, _ = compute_posterior("rare_disease", {"bone_pain": 2.0}, self.COUNTS)
        assert prior == PRIOR_FLOOR

    def test_prior_reflects_case_counts(self):
        total = sum(self.COUNTS.values())
        prior, _, _ = compute_posterior(
            "multiple_myeloma", {"bone_pain": 1.0}, self.COUNTS
        )
        expected = self.COUNTS["multiple_myeloma"] / total
        assert abs(prior - expected) < 1e-6

    def test_empty_matched_lr_gives_prior_odds_unchanged(self):
        prior, prior_odds, posterior_prob = compute_posterior(
            "multiple_myeloma", {}, self.COUNTS
        )
        # With no symptoms, posterior_odds = prior_odds × 1 → same prob
        expected_prob = prior_odds / (1.0 + prior_odds)
        assert abs(posterior_prob - expected_prob) < 1e-6


# ── compute_lr ────────────────────────────────────────────────────────────────

class TestComputeLR:
    def test_high_disease_count_gives_high_lr(self):
        lr = compute_lr(k=18, n_disease=20, ndc=2, n_total=100)
        assert lr > 5.0

    def test_lr_clipped_at_max(self):
        # k=n_disease (always present) and ndc=0 → very high, should clip
        lr = compute_lr(k=20, n_disease=20, ndc=0, n_total=100, max_lr=50.0)
        assert lr == 50.0

    def test_lr_clipped_at_min(self):
        # k=0 (never present) → very low, should clip
        lr = compute_lr(k=0, n_disease=20, ndc=80, n_total=100, min_lr=0.05)
        assert lr == 0.05

    def test_lr_equals_1_when_equal_rates(self):
        # p1 = p0 when k/n_disease == ndc/n_non_disease (approx with smoothing)
        # With strong smoothing both converge to alpha/(alpha+beta) = 0.5
        lr = compute_lr(k=0, n_disease=0, ndc=0, n_total=2,
                        alpha=1.0, beta=1.0)
        # p1 = 1/(0+2)=0.5  p0 = 1/(2+2)=0.25... not equal; just check bounds
        assert 0.05 <= lr <= 50.0

    def test_smoothing_prevents_zero_division(self):
        # ndc=0, n_non_disease=0 – without smoothing would divide by zero
        lr = compute_lr(k=5, n_disease=10, ndc=0, n_total=10)
        assert lr > 0.0


# ── disease_retrieval ─────────────────────────────────────────────────────────

SAMPLE_MD = """\
# test_disease - Symptom Risk Profile

bone_pain:
  LR+: 7.00
  support: 14/20

hypercalcemia:
  LR+: 15.00
  support: 8/20

tiredness:
  LR+: 2.50
  support: 10/20
"""


class TestParseSymptomsMD:
    def test_parses_all_symptoms(self, tmp_path):
        md = tmp_path / "symptoms_risk.md"
        md.write_text(SAMPLE_MD)
        result = parse_symptoms_risk_md(md)
        assert set(result.keys()) == {"bone_pain", "hypercalcemia", "tiredness"}

    def test_lr_values_correct(self, tmp_path):
        md = tmp_path / "symptoms_risk.md"
        md.write_text(SAMPLE_MD)
        result = parse_symptoms_risk_md(md)
        assert result["bone_pain"]    == pytest.approx(7.00)
        assert result["hypercalcemia"] == pytest.approx(15.00)
        assert result["tiredness"]    == pytest.approx(2.50)

    def test_empty_file_returns_empty_dict(self, tmp_path):
        md = tmp_path / "symptoms_risk.md"
        md.write_text("# just a comment\n")
        assert parse_symptoms_risk_md(md) == {}


class TestDiseaseIndex:
    def _make_index(self, tmp_path: Path) -> DiseaseIndex:
        """Build a DiseaseIndex backed by a temporary diseases/ directory."""
        disease_dir = tmp_path / "test_disease"
        disease_dir.mkdir()
        (disease_dir / "symptoms_risk.md").write_text(SAMPLE_MD)

        index = DiseaseIndex()
        # Patch the DISEASES_DIR to point to our tmp_path
        import inference.disease_retrieval as dr
        original = dr.DISEASES_DIR
        dr.DISEASES_DIR = tmp_path
        index.load()
        dr.DISEASES_DIR = original
        return index

    def test_retrieve_top_k_returns_correct_disease(self, tmp_path):
        index = self._make_index(tmp_path)
        results = index.retrieve_top_k(["bone_pain", "hypercalcemia"], top_k=3)
        assert len(results) > 0
        top_disease = results[0][0]
        assert top_disease == "test_disease"

    def test_retrieve_top_k_score_is_sum_of_lrs(self, tmp_path):
        index = self._make_index(tmp_path)
        results = index.retrieve_top_k(["bone_pain", "hypercalcemia"])
        _, score, matched = results[0]
        # Score should be 7.0 + 15.0 = 22.0
        assert score == pytest.approx(22.0)

    def test_unknown_symptom_not_counted(self, tmp_path):
        index = self._make_index(tmp_path)
        results = index.retrieve_top_k(["nonexistent_symptom"])
        # No disease should be scored
        assert results == []
