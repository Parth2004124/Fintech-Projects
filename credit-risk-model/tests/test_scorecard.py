import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from creditrisk.data import EXCLUDED, NUMERIC, load_german
from creditrisk.scorecard import WoEScorecard


@pytest.fixture(scope="module")
def fitted():
    X, y = load_german()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    sc = WoEScorecard(numeric=tuple(c for c in X.columns if c in NUMERIC)).fit(X_tr, y_tr)
    return sc, X_te, y_te


def test_data_loads_with_expected_shape_and_bad_rate():
    X, y = load_german()
    assert X.shape == (1000, 18)
    assert y.mean() == pytest.approx(0.30)
    assert not set(EXCLUDED) & set(X.columns)


def test_all_coefficients_are_negative(fitted):
    sc, _, _ = fitted
    assert (sc.model_.coef_[0] < 0).all()


def test_score_is_a_monotonic_function_of_pd(fitted):
    sc, X_te, _ = fitted
    pd_bad = sc.predict_proba(X_te)[:, 1]
    score = sc.credit_score(X_te)
    order = np.argsort(pd_bad)
    assert np.all(np.diff(score[order]) <= 1e-9)


def test_scaling_matches_base_odds_and_pdo(fitted):
    sc, X_te, _ = fitted
    score = sc.credit_score(X_te)
    log_odds_good = -sc.decision_function(X_te)
    # 600 points at 50:1 good:bad odds, +20 points each time the odds double
    expected = 600 + 20 / np.log(2) * (log_odds_good - np.log(50))
    assert np.allclose(score, expected)


def test_points_table_adds_up_to_the_score(fitted):
    sc, X_te, _ = fitted
    table = sc.points_table()
    raw_total = np.zeros(len(X_te))
    for f in sc.features_:
        pts = table.loc[table["feature"] == f, "points_unrounded"].to_numpy()
        raw_total += pts[sc.binner_.bins_[f].bin_index(X_te[f])]
    assert np.allclose(raw_total, sc.credit_score(X_te))
    rounded = sc.credit_score(X_te, rounded=True)
    assert np.max(np.abs(rounded - raw_total)) <= 0.5 * len(sc.features_)


def test_model_beats_chance_on_held_out_rows(fitted):
    from creditrisk.metrics import auc

    sc, X_te, y_te = fitted
    assert auc(y_te, sc.predict_proba(X_te)[:, 1]) > 0.7
