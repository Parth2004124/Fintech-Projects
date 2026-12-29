import numpy as np
import pandas as pd
import pytest

from creditrisk.woe import WoEBinner


def _toy(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, n)
    p = 1 / (1 + np.exp(-(x - 50) / 10))  # risk rises with x
    y = (rng.uniform(size=n) < p).astype(int)
    cat = rng.choice(list("ABCDE"), n, p=[0.4, 0.3, 0.2, 0.08, 0.02])
    y = np.where((cat == "A") & (rng.uniform(size=n) < 0.3), 0, y)
    return pd.DataFrame({"x": x, "cat": cat}), y


def test_numeric_bad_rate_is_monotonic_and_woe_falls_as_risk_rises():
    X, y = _toy()
    b = WoEBinner(numeric=["x"]).fit(X, y).bins_["x"]
    rates = b.table["bad_rate"].to_numpy()
    assert b.n_bins >= 3
    assert np.all(np.diff(rates) >= 0)
    assert np.all(np.diff(b.woe) <= 0)  # WoE = ln(good/bad) falls as bad rate rises


def test_every_bin_meets_the_minimum_share():
    X, y = _toy()
    binner = WoEBinner(numeric=["x"], min_share=0.05).fit(X, y)
    for fb in binner.bins_.values():
        assert fb.table["share"].min() >= 0.05 - 1e-9


def test_small_category_is_merged_and_unseen_category_is_neutral():
    X, y = _toy()
    fb = WoEBinner().fit(X[["cat"]], y).bins_["cat"]
    assert not any(grp == ["E"] for grp in fb.groups)  # E holds about 2% of rows
    out = fb.transform(pd.Series(["Z", "A"]))
    assert out[0] == 0.0
    assert out[1] != 0.0


def test_iv_is_non_negative_and_finite_with_pure_bins():
    X = pd.DataFrame({"x": np.r_[np.zeros(100), np.ones(100)]})
    y = np.r_[np.zeros(100), np.ones(100)].astype(int)  # perfectly separated
    fb = WoEBinner(numeric=["x"]).fit(X, y).bins_["x"]
    assert np.isfinite(fb.woe).all()
    assert fb.iv > 0


def test_iv_near_zero_for_noise():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"x": rng.normal(size=5000)})
    y = rng.integers(0, 2, 5000)
    assert WoEBinner(numeric=["x"]).fit(X, y).bins_["x"].iv < 0.02


def test_missing_numeric_values_are_rejected():
    X = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0]})
    with pytest.raises(ValueError):
        WoEBinner(numeric=["x"]).fit(X, np.array([0, 1, 0, 1]))
