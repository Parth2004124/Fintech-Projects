"""Discrimination, calibration and stability measures used in credit scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from ._compat import logistic


def auc(y, p) -> float:
    return float(roc_auc_score(y, p))


def gini(y, p) -> float:
    """Accuracy ratio / Gini coefficient: 2 * AUC - 1."""
    return 2.0 * auc(y, p) - 1.0


def ks(y, p) -> float:
    """Kolmogorov-Smirnov statistic: the largest gap between the cumulative
    distributions of predicted risk for bads and for goods."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    thresholds = np.unique(p)
    bads = np.sort(p[y == 1])
    goods = np.sort(p[y == 0])
    cdf_bad = np.searchsorted(bads, thresholds, side="right") / len(bads)
    cdf_good = np.searchsorted(goods, thresholds, side="right") / len(goods)
    return float(np.max(np.abs(cdf_good - cdf_bad)))


def ks_curve(y, p) -> pd.DataFrame:
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    thresholds = np.unique(p)
    bads = np.sort(p[y == 1])
    goods = np.sort(p[y == 0])
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "cdf_bad": np.searchsorted(bads, thresholds, side="right") / len(bads),
            "cdf_good": np.searchsorted(goods, thresholds, side="right") / len(goods),
        }
    )


def brier(y, p) -> float:
    return float(brier_score_loss(y, p))


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """Fit logit(P(bad)) = a + b * logit(p). A well-calibrated model has b near 1
    and a near 0; b below 1 means predictions are too extreme."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    lr = logistic(1e6, max_iter=1000).fit(z, np.asarray(y))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Predicted versus observed bad rate by quantile band of predicted risk."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p, dtype=float)})
    frame["band"] = pd.qcut(frame["p"].rank(method="first"), n_bins, labels=False)
    out = frame.groupby("band").agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    return out.reset_index()


def psi(expected, actual, n_bins: int = 10) -> float:
    """Population stability index of ``actual`` against ``expected``, with bands
    set by the deciles of ``expected``. Common reading: below 0.1 stable,
    0.1 to 0.25 worth watching, above 0.25 a material shift."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    cuts = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)[1:-1]))
    e = np.bincount(np.searchsorted(cuts, expected, side="right"), minlength=len(cuts) + 1) / len(expected)
    a = np.bincount(np.searchsorted(cuts, actual, side="right"), minlength=len(cuts) + 1) / len(actual)
    e = np.clip(e, 1e-6, None)
    a = np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def bootstrap_ci(y, p, metric, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval for ``metric(y, p)``, resampling rows."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    stats = []
    n = len(y)
    while len(stats) < n_boot:
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        stats.append(metric(y[idx], p[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap_diff(y, p1, p2, metric, n_boot: int = 2000, seed: int = 0) -> dict:
    """Bootstrap the difference metric(p1) - metric(p2) on the same resampled rows."""
    y = np.asarray(y)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    rng = np.random.default_rng(seed)
    diffs = []
    n = len(y)
    while len(diffs) < n_boot:
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(metric(y[idx], p1[idx]) - metric(y[idx], p2[idx]))
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {
        "difference": float(metric(y, p1) - metric(y, p2)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "share_of_resamples_above_zero": float((diffs > 0).mean()),
    }


def summary(y, p) -> dict:
    slope, intercept = calibration_slope_intercept(y, p)
    return {
        "auc": auc(y, p),
        "gini": gini(y, p),
        "ks": ks(y, p),
        "brier": brier(y, p),
        "mean_predicted_bad_rate": float(np.mean(p)),
        "observed_bad_rate": float(np.mean(y)),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
    }
