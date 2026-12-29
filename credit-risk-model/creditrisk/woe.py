"""Weight-of-evidence (WoE) binning and information value (IV).

Convention used throughout: WoE = ln(share of goods in the bin / share of bads
in the bin). A positive WoE means the bin is safer than average. A small
additive smoothing term keeps WoE finite when a bin has no goods or no bads.

Numeric features start from quantile bins. Bins that hold too few rows are
merged into the neighbour with the closest bad rate, and adjacent bins are
then merged until the bad rate moves in one direction only, so the
scorecard's points for that feature are monotonic and explainable.

Categorical features start with one bin per category, ordered by bad rate,
and small categories are merged into the neighbour with the closest bad rate.
A category not seen in training gets WoE 0, the neutral value.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SMOOTHING = 0.5


def _woe_iv(goods: np.ndarray, bads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    goods = np.asarray(goods, dtype=float)
    bads = np.asarray(bads, dtype=float)
    k = len(goods)
    dist_good = (goods + SMOOTHING) / (goods.sum() + SMOOTHING * k)
    dist_bad = (bads + SMOOTHING) / (bads.sum() + SMOOTHING * k)
    woe = np.log(dist_good / dist_bad)
    iv = (dist_good - dist_bad) * woe
    return woe, iv


@dataclass
class FeatureBins:
    name: str
    kind: str  # "numeric" or "categorical"
    cuts: list[float] = field(default_factory=list)  # numeric: interior cut points
    groups: list[list[str]] = field(default_factory=list)  # categorical: categories per bin
    woe: np.ndarray = field(default_factory=lambda: np.zeros(0))
    table: pd.DataFrame | None = None

    @property
    def iv(self) -> float:
        return float(self.table["iv"].sum()) if self.table is not None else 0.0

    @property
    def n_bins(self) -> int:
        return len(self.woe)

    def bin_index(self, values: pd.Series) -> np.ndarray:
        """Bin number for each value; -1 for a category unseen in training."""
        if self.kind == "numeric":
            x = pd.to_numeric(values).to_numpy(dtype=float)
            if np.isnan(x).any():
                raise ValueError(f"{self.name}: missing values are not supported.")
            return np.searchsorted(np.asarray(self.cuts, dtype=float), x, side="right")
        lookup = {cat: i for i, grp in enumerate(self.groups) for cat in grp}
        return np.array([lookup.get(v, -1) for v in values.astype(str)], dtype=int)

    def transform(self, values: pd.Series) -> np.ndarray:
        idx = self.bin_index(values)
        out = np.zeros(len(idx), dtype=float)
        seen = idx >= 0
        out[seen] = self.woe[idx[seen]]
        return out

    def labels(self) -> list[str]:
        if self.kind == "numeric":
            edges = [-np.inf, *self.cuts, np.inf]
            return [f"[{_fmt(lo)}, {_fmt(hi)})" for lo, hi in zip(edges[:-1], edges[1:])]
        return [" | ".join(grp) for grp in self.groups]


def _fmt(v: float) -> str:
    if np.isinf(v):
        return "-inf" if v < 0 else "inf"
    return f"{v:g}"


def _counts(idx: np.ndarray, y: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    bads = np.bincount(idx, weights=y, minlength=k)
    totals = np.bincount(idx, minlength=k).astype(float)
    return totals - bads, bads


def _merge_small(totals: np.ndarray, bad_rate: np.ndarray, min_count: float) -> int | None:
    """Index i such that bins i and i+1 should merge because one of them is small."""
    small = np.where(totals < min_count)[0]
    if len(small) == 0 or len(totals) == 1:
        return None
    i = int(small[np.argmin(totals[small])])
    if i == 0:
        return 0
    if i == len(totals) - 1:
        return i - 1
    left = abs(bad_rate[i] - bad_rate[i - 1])
    right = abs(bad_rate[i] - bad_rate[i + 1])
    return i - 1 if left <= right else i


def _fit_numeric(name: str, x: np.ndarray, y: np.ndarray, max_bins: int, min_share: float) -> FeatureBins:
    if np.isnan(x).any():
        raise ValueError(f"{name}: missing values are not supported.")
    qs = np.quantile(x, np.linspace(0, 1, max_bins + 1)[1:-1])
    cuts = sorted(set(float(q) for q in qs if q > x.min()))
    min_count = min_share * len(x)

    def stats(cuts):
        idx = np.searchsorted(np.asarray(cuts), x, side="right")
        goods, bads = _counts(idx, y, len(cuts) + 1)
        totals = goods + bads
        rate = np.divide(bads, totals, out=np.zeros_like(bads), where=totals > 0)
        return goods, bads, totals, rate

    # 1. merge bins that are too small (cut i sits between bin i and bin i+1)
    while cuts:
        _, _, totals, rate = stats(cuts)
        i = _merge_small(totals, rate, min_count)
        if i is None:
            break
        del cuts[i]

    # 2. merge until the bad rate is monotonic in the direction of the overall trend
    direction = np.sign(np.corrcoef(pd.Series(x).rank(), y)[0, 1]) or 1.0
    while cuts:
        _, _, totals, rate = stats(cuts)
        steps = np.diff(rate) * direction
        bad_steps = np.where(steps < 0)[0]
        if len(bad_steps) == 0:
            break
        i = int(bad_steps[np.argmin(np.abs(steps[bad_steps]))])
        del cuts[i]

    goods, bads, totals, _ = stats(cuts)
    return _finish(FeatureBins(name, "numeric", cuts=cuts), goods, bads)


def _fit_categorical(name: str, x: pd.Series, y: np.ndarray, min_share: float) -> FeatureBins:
    frame = pd.DataFrame({"x": x.astype(str).to_numpy(), "y": y})
    agg = frame.groupby("x")["y"].agg(["sum", "count"])
    agg = agg.assign(rate=agg["sum"] / agg["count"]).sort_values(["rate", "count"], kind="stable")
    groups = [[c] for c in agg.index]
    bads = agg["sum"].to_numpy(dtype=float, copy=True)
    totals = agg["count"].to_numpy(dtype=float, copy=True)
    min_count = min_share * len(x)
    while len(groups) > 1:
        rate = bads / totals
        i = _merge_small(totals, rate, min_count)
        if i is None:
            break
        groups[i] = groups[i] + groups[i + 1]
        del groups[i + 1]
        bads[i] += bads[i + 1]
        totals[i] += totals[i + 1]
        bads = np.delete(bads, i + 1)
        totals = np.delete(totals, i + 1)
    return _finish(FeatureBins(name, "categorical", groups=groups), totals - bads, bads)


def _finish(fb: FeatureBins, goods: np.ndarray, bads: np.ndarray) -> FeatureBins:
    woe, iv = _woe_iv(goods, bads)
    totals = goods + bads
    fb.woe = woe
    fb.table = pd.DataFrame(
        {
            "feature": fb.name,
            "bin": fb.labels(),
            "count": totals.astype(int),
            "share": totals / totals.sum(),
            "bads": bads.astype(int),
            "bad_rate": np.divide(bads, totals, out=np.zeros_like(bads), where=totals > 0),
            "woe": woe,
            "iv": iv,
        }
    )
    return fb


class WoEBinner:
    """Fit WoE bins on training data and turn features into WoE values."""

    def __init__(self, numeric: tuple[str, ...] | list[str] = (), max_bins: int = 10, min_share: float = 0.05):
        self.numeric = set(numeric)
        self.max_bins = max_bins
        self.min_share = min_share
        self.bins_: dict[str, FeatureBins] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "WoEBinner":
        y = np.asarray(y, dtype=float)
        if not set(np.unique(y)) <= {0.0, 1.0}:
            raise ValueError("y must be 0/1.")
        self.bins_ = {}
        for col in X.columns:
            if col in self.numeric:
                self.bins_[col] = _fit_numeric(col, X[col].to_numpy(dtype=float), y, self.max_bins, self.min_share)
            else:
                self.bins_[col] = _fit_categorical(col, X[col], y, self.min_share)
        return self

    def transform(self, X: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        features = features or list(self.bins_)
        return pd.DataFrame({f: self.bins_[f].transform(X[f]) for f in features}, index=X.index)

    def iv_summary(self) -> pd.DataFrame:
        rows = [{"feature": f, "iv": b.iv, "bins": b.n_bins} for f, b in self.bins_.items()]
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

    def bin_table(self) -> pd.DataFrame:
        return pd.concat([b.table for b in self.bins_.values()], ignore_index=True)
