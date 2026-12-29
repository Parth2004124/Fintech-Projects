"""Gradient-boosted trees as a challenger to the scorecard."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

PARAM_GRID = {
    "model__learning_rate": [0.03, 0.1],
    "model__max_depth": [2, 3],
    "model__max_iter": [100, 300],
}


def make_gbm(numeric: list[str], categorical: list[str], seed: int = 0) -> Pipeline:
    """Categoricals are ordinal-encoded and then handled natively by the trees
    (``categorical_features``), so no one-hot expansion is needed."""
    encode = ColumnTransformer(
        [
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical),
            ("num", "passthrough", numeric),
        ]
    )
    n_cat = len(categorical)
    is_cat = [True] * n_cat + [False] * len(numeric)
    model = HistGradientBoostingClassifier(
        categorical_features=is_cat,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    return Pipeline([("encode", encode), ("model", model)])
