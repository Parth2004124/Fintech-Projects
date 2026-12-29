"""A logistic-regression scorecard on weight-of-evidence features.

Steps inside ``fit``:

1. Fit WoE bins on the training rows only.
2. Keep features whose information value is at least ``iv_min``.
3. Walk the kept features from highest IV down and drop any whose WoE column
   correlates above ``max_corr`` with a feature already kept.
4. Fit an L2-regularised logistic regression of bad (1) on the WoE columns.
5. With WoE defined as ln(good share / bad share), every coefficient should be
   negative. A positive coefficient means the feature's effect has flipped
   because of overlap with other features; such a feature is dropped and the
   model refitted, so each feature's points move in the direction its bins do.

Points use the usual "points to double the odds" scaling:
score = offset + factor * ln(odds of good), factor = PDO / ln 2,
offset = base_score - factor * ln(base_odds).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from ._compat import logistic
from .woe import WoEBinner


class WoEScorecard(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        numeric=(),
        iv_min: float = 0.02,
        max_corr: float = 0.7,
        C: float = 1.0,
        max_bins: int = 10,
        min_share: float = 0.05,
        base_score: float = 600.0,
        base_odds: float = 50.0,
        pdo: float = 20.0,
    ):
        self.numeric = numeric
        self.iv_min = iv_min
        self.max_corr = max_corr
        self.C = C
        self.max_bins = max_bins
        self.min_share = min_share
        self.base_score = base_score
        self.base_odds = base_odds
        self.pdo = pdo

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        self.binner_ = WoEBinner(self.numeric, self.max_bins, self.min_share).fit(X, y)
        iv = self.binner_.iv_summary()
        candidates = iv.loc[iv["iv"] >= self.iv_min, "feature"].tolist()
        W = self.binner_.transform(X, candidates)

        kept: list[str] = []
        self.dropped_ = {}
        for f in candidates:
            if W[f].std() == 0:
                self.dropped_[f] = "single bin"
                continue
            clash = [k for k in kept if abs(np.corrcoef(W[f], W[k])[0, 1]) > self.max_corr]
            if clash:
                self.dropped_[f] = f"WoE correlation above {self.max_corr} with {clash[0]}"
            else:
                kept.append(f)
        for f in iv.loc[iv["iv"] < self.iv_min, "feature"]:
            self.dropped_[f] = f"IV below {self.iv_min}"

        while True:
            model = logistic(self.C, max_iter=2000).fit(W[kept], y)
            coefs = model.coef_[0]
            if not (coefs > 0).any() or len(kept) == 1:
                break
            worst = kept[int(np.argmax(coefs))]
            self.dropped_[worst] = "coefficient sign flipped when combined with other features"
            kept.remove(worst)

        self.features_ = kept
        self.model_ = model
        return self

    # ------------------------------------------------------------- predict
    def _woe(self, X):
        return self.binner_.transform(X, self.features_)

    def decision_function(self, X) -> np.ndarray:
        """Log-odds of bad."""
        return self.model_.decision_function(self._woe(X))

    def predict_proba(self, X) -> np.ndarray:
        return self.model_.predict_proba(self._woe(X))

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    # -------------------------------------------------------------- points
    @property
    def factor(self) -> float:
        return self.pdo / np.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * np.log(self.base_odds)

    def credit_score(self, X, rounded: bool = False) -> np.ndarray:
        """Credit score: higher is safer. ``rounded=True`` adds up the whole-number
        points from ``points_table``, as a printed scorecard would."""
        if rounded:
            table = self.points_table()
            total = np.zeros(len(X))
            for f in self.features_:
                pts = table.loc[table["feature"] == f, "points"].to_numpy()
                idx = self.binner_.bins_[f].bin_index(X[f])
                neutral = (self.offset - self.factor * self.model_.intercept_[0]) / len(self.features_)
                total += np.where(idx >= 0, pts[np.clip(idx, 0, None)], round(neutral))
            return total
        return self.offset - self.factor * self.decision_function(X)

    def points_table(self) -> pd.DataFrame:
        n = len(self.features_)
        b0 = self.model_.intercept_[0]
        rows = []
        for f, b in zip(self.features_, self.model_.coef_[0]):
            bins = self.binner_.bins_[f]
            for label, woe, (_, r) in zip(bins.labels(), bins.woe, bins.table.iterrows()):
                raw = -self.factor * b * woe + (self.offset - self.factor * b0) / n
                rows.append(
                    {
                        "feature": f,
                        "bin": label,
                        "count_in_training": int(r["count"]),
                        "bad_rate_in_training": float(r["bad_rate"]),
                        "woe": float(woe),
                        "coefficient": float(b),
                        "points_unrounded": float(raw),
                        "points": int(round(raw)),
                    }
                )
        return pd.DataFrame(rows)
