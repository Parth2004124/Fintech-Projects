import numpy as np
import pytest
from scipy.stats import ks_2samp

from creditrisk import metrics


@pytest.fixture
def scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 3000)
    p = 1 / (1 + np.exp(-(rng.normal(size=3000) + 1.2 * y - 0.6)))
    return y, p


def test_ks_matches_scipy_two_sample_statistic(scores):
    y, p = scores
    assert metrics.ks(y, p) == pytest.approx(ks_2samp(p[y == 1], p[y == 0]).statistic, abs=1e-12)


def test_gini_is_two_auc_minus_one(scores):
    y, p = scores
    assert metrics.gini(y, p) == pytest.approx(2 * metrics.auc(y, p) - 1)


def test_perfect_and_random_ranking():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert metrics.ks(y, p) == 1.0
    assert metrics.auc(y, p) == 1.0
    assert metrics.ks(y, np.full(6, 0.5)) == 0.0


def test_psi_is_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(2)
    a = rng.normal(size=5000)
    assert metrics.psi(a, a) == pytest.approx(0.0, abs=1e-9)
    assert metrics.psi(a, a + 1.0) > 0.25


def test_calibration_slope_near_one_for_true_probabilities():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.6, 20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    slope, intercept = metrics.calibration_slope_intercept(y, p)
    assert slope == pytest.approx(1.0, abs=0.08)
    assert intercept == pytest.approx(0.0, abs=0.08)


def test_bootstrap_interval_contains_point_estimate(scores):
    y, p = scores
    lo, hi = metrics.bootstrap_ci(y, p, metrics.auc, n_boot=300)
    assert lo < metrics.auc(y, p) < hi
