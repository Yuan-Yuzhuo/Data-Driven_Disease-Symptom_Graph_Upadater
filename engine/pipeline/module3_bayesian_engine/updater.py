"""
LR+ edge weight updater for the knowledge graph.

Replaces the former BayesianUpdater (Beta distribution + time decay + mean
reversion) with the Beta-Binomial smoothed Likelihood Ratio (LR+) approach,
consistent with engine/lr_calculator.py.

Formula
-------
    p1  = (disease_count     + alpha) / (n_disease     + alpha + beta)
    p0  = (non_disease_count + alpha) / (n_non_disease + alpha + beta)
    LR+ = clip(p1 / max(p0, epsilon), min_lr, max_lr)

No time decay or mean reversion — LR+ is recomputed from scratch after
each batch of new evidence using the accumulated per-edge counts.
"""

from typing import Dict

# ── default hyper-parameters (mirror engine/lr_calculator.py) ─────────────────
DEFAULT_ALPHA   = 1.0   # Beta-Binomial prior α (smoothing numerator)
DEFAULT_BETA    = 1.0   # Beta-Binomial prior β (smoothing denominator)
DEFAULT_EPSILON = 0.01  # floor for p0 to prevent division by zero
DEFAULT_MIN_LR  = 0.05  # clip lower bound
DEFAULT_MAX_LR  = 50.0  # clip upper bound


class LRUpdater:
    """
    LR+ updater for knowledge graph disease-symptom edges.

    Mirrors engine/lr_calculator.compute_lr() and replaces the former
    BayesianUpdater which used alpha/beta/importance_score + time decay.

    Each edge stores:
        disease_count     – cases of this disease where the symptom appears
        non_disease_count – cases NOT of this disease where the symptom appears
        lr_plus           – current LR+ value (recomputed after each update)

    n_disease and n_total (needed for the formula) are passed in at update
    time and come from the disease-level case count store (analogous to
    knowledge_base/disease_case_counts.json in the engine pipeline).
    """

    def __init__(
        self,
        alpha:   float = DEFAULT_ALPHA,
        beta:    float = DEFAULT_BETA,
        epsilon: float = DEFAULT_EPSILON,
        min_lr:  float = DEFAULT_MIN_LR,
        max_lr:  float = DEFAULT_MAX_LR,
    ):
        self.alpha   = alpha
        self.beta    = beta
        self.epsilon = epsilon
        self.min_lr  = min_lr
        self.max_lr  = max_lr

    def compute_lr(
        self,
        disease_count:     int,
        non_disease_count: int,
        n_disease:         int,
        n_total:           int,
    ) -> float:
        """
        Compute LR+ with Beta-Binomial smoothing and clipping.

        Parameters
        ----------
        disease_count     : k   – edge-level count of disease cases with symptom
        non_disease_count : ndc – edge-level count of non-disease cases with symptom
        n_disease         : total case count for this disease
        n_total           : total case count across all diseases
        """
        n_disease     = max(1, n_disease)
        n_non_disease = max(1, n_total - n_disease)

        p1 = (disease_count     + self.alpha) / (n_disease     + self.alpha + self.beta)
        p0 = (non_disease_count + self.alpha) / (n_non_disease + self.alpha + self.beta)

        lr = p1 / max(p0, self.epsilon)
        return float(max(self.min_lr, min(self.max_lr, lr)))

    def update_edge(
        self,
        current_disease_count:     int,
        current_non_disease_count: int,
        disease_count_delta:       int,
        non_disease_count_delta:   int,
        n_disease:                 int,
        n_total:                   int,
    ) -> Dict:
        """
        Increment edge counts and recompute LR+.

        Parameters
        ----------
        current_disease_count     : existing disease_count stored on the edge
        current_non_disease_count : existing non_disease_count stored on the edge
        disease_count_delta       : new confirmed occurrences in disease cases
        non_disease_count_delta   : new confirmed occurrences in non-disease cases
        n_disease                 : total disease cases after this update
        n_total                   : total cases across all diseases after this update

        Returns
        -------
        {
            'new_disease_count':     int,
            'new_non_disease_count': int,
            'lr_plus':               float,
        }
        """
        new_disease_count     = current_disease_count     + disease_count_delta
        new_non_disease_count = current_non_disease_count + non_disease_count_delta

        lr_plus = self.compute_lr(
            new_disease_count, new_non_disease_count, n_disease, n_total
        )

        return {
            'new_disease_count':     new_disease_count,
            'new_non_disease_count': new_non_disease_count,
            'lr_plus':               lr_plus,
        }


if __name__ == '__main__':
    updater = LRUpdater()

    print("=" * 60)
    print("LR+ UPDATER TEST")
    print("=" * 60)

    print("\n1. After 7 disease cases (symptom present), 12 total disease cases, 49 total:")
    result = updater.update_edge(
        current_disease_count=0, current_non_disease_count=0,
        disease_count_delta=7,   non_disease_count_delta=0,
        n_disease=12, n_total=49,
    )
    print(f"   disease_count={result['new_disease_count']}, "
          f"non_disease_count={result['new_non_disease_count']}, "
          f"lr_plus={result['lr_plus']:.2f}")

    print("\n2. compute_lr cross-check (chest_pain for lung_cancer):")
    lr = updater.compute_lr(disease_count=7, non_disease_count=0,
                            n_disease=12, n_total=49)
    print(f"   compute_lr(k=7, ndc=0, n_disease=12, n_total=49) = {lr:.2f}")
    print(f"   Expected: ~22.3  (matches symptoms_risk.md)")

    print("\n3. High-evidence edge (cough, lung_cancer):")
    lr2 = updater.compute_lr(disease_count=11, non_disease_count=0,
                             n_disease=12, n_total=49)
    print(f"   compute_lr(k=11, ndc=0, n_disease=12, n_total=49) = {lr2:.2f}")
    print(f"   Expected: ~33.4  (matches symptoms_risk.md)")
