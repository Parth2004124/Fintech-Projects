"""Small compatibility shim across scikit-learn versions."""

from __future__ import annotations

import inspect

from sklearn.linear_model import LogisticRegression

_HAS_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters


def logistic(C: float, **kwargs) -> LogisticRegression:
    """L2 logistic regression with inverse regularisation strength ``C``.
    scikit-learn 1.10 renamed the setting to ``alpha = 1 / C``."""
    if _HAS_ALPHA:
        return LogisticRegression(alpha=1.0 / C, **kwargs)
    return LogisticRegression(C=C, **kwargs)
