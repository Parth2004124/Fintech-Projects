"""End-to-end run: split, tune, fit, evaluate, choose a cut-off, write reports.

Run with ``python -m creditrisk`` from the repository root.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)

from . import metrics, plots
from .data import DATA_SHA256, EXCLUDED, NUMERIC, load_german
from .gbm import PARAM_GRID, make_gbm
from .scorecard import WoEScorecard

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
TEST_SIZE = 0.30
# UCI's documented cost matrix for this dataset: classing a bad customer as good
# costs 5, classing a good customer as bad costs 1.
COST_APPROVE_BAD = 5.0
COST_REJECT_GOOD = 1.0
SCORECARD_GRID = {"C": [0.01, 0.1, 1.0, 10.0], "iv_min": [0.02, 0.05]}


def cost_curve(y, p, thresholds=None) -> pd.DataFrame:
    """Expected cost per applicant when rejecting everyone with PD >= threshold."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    thresholds = np.round(np.arange(0.02, 0.99, 0.01), 2) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        approve = p < t
        approved_bad = np.sum(approve & (y == 1))
        rejected_good = np.sum(~approve & (y == 0))
        rows.append(
            {
                "threshold": float(t),
                "approval_rate": float(approve.mean()),
                "bad_rate_among_approved": float(y[approve].mean()) if approve.any() else float("nan"),
                "share_of_bads_rejected": float(np.mean(~approve[y == 1])),
                "cost_per_applicant": float((COST_APPROVE_BAD * approved_bad + COST_REJECT_GOOD * rejected_good) / len(y)),
            }
        )
    return pd.DataFrame(rows)


def run(out_dir: Path = ROOT / "reports", n_boot: int = 2000, repeats: int = 3, quick: bool = False) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_german()
    numeric = [c for c in X.columns if c in NUMERIC]
    categorical = [c for c in X.columns if c not in NUMERIC]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # ---- scorecard: tune C and the IV cut-off by 5-fold CV AUC on training rows
    sc_grid = {"C": [0.1, 1.0], "iv_min": [0.02]} if quick else SCORECARD_GRID
    sc_search = GridSearchCV(WoEScorecard(numeric=tuple(numeric)), sc_grid, scoring="roc_auc", cv=cv)
    sc_search.fit(X_tr, y_tr)
    sc = sc_search.best_estimator_

    # ---- challenger: gradient-boosted trees
    gb_grid = {k: v[:1] for k, v in PARAM_GRID.items()} if quick else PARAM_GRID
    gb_search = GridSearchCV(make_gbm(numeric, categorical, SEED), gb_grid, scoring="roc_auc", cv=cv)
    gb_search.fit(X_tr, y_tr)
    gb = gb_search.best_estimator_

    p_sc = sc.predict_proba(X_te)[:, 1]
    p_gb = gb.predict_proba(X_te)[:, 1]

    def report(p):
        s = metrics.summary(y_te, p)
        s["auc_95ci"] = metrics.bootstrap_ci(y_te, p, metrics.auc, n_boot=n_boot, seed=1)
        s["ks_95ci"] = metrics.bootstrap_ci(y_te, p, metrics.ks, n_boot=n_boot, seed=2)
        return s

    test = {"scorecard": report(p_sc), "gradient_boosting": report(p_gb)}
    auc_diff = metrics.paired_bootstrap_diff(y_te, p_gb, p_sc, metrics.auc, n_boot=n_boot, seed=3)

    # ---- repeated CV on all 1,000 rows, with tuning inside each fold (nested),
    # so the comparison does not lean on one lucky split
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=1 if quick else repeats, random_state=SEED)
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    nested = {
        "scorecard": cross_val_score(
            GridSearchCV(WoEScorecard(numeric=tuple(numeric)), sc_grid, scoring="roc_auc", cv=inner),
            X, y, scoring="roc_auc", cv=outer,
        ),
        "gradient_boosting": cross_val_score(
            GridSearchCV(make_gbm(numeric, categorical, SEED), gb_grid, scoring="roc_auc", cv=inner),
            X, y, scoring="roc_auc", cv=outer,
        ),
    }
    nested_summary = {
        k: {"mean_auc": float(v.mean()), "sd_auc": float(v.std(ddof=1)), "folds": len(v),
            "min_auc": float(v.min()), "max_auc": float(v.max())}
        for k, v in nested.items()
    }
    paired = nested["gradient_boosting"] - nested["scorecard"]
    nested_summary["gbm_minus_scorecard"] = {
        "mean": float(paired.mean()),
        "folds_where_gbm_higher": int((paired > 0).sum()),
        "folds": len(paired),
    }

    # ---- cut-off: chosen on out-of-fold training predictions, then applied to test
    oof = cross_val_predict(sc, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    curve = cost_curve(y_tr, oof)
    chosen = float(curve.loc[curve["cost_per_applicant"].idxmin(), "threshold"])
    test_at_cut = cost_curve(y_te, p_sc, thresholds=[chosen]).iloc[0].to_dict()
    bayes = COST_REJECT_GOOD / (COST_REJECT_GOOD + COST_APPROVE_BAD)
    test_at_bayes = cost_curve(y_te, p_sc, thresholds=[round(bayes, 4)]).iloc[0].to_dict()
    approve_all_cost = COST_APPROVE_BAD * float(np.mean(y_te))

    # ---- stability of the score between training and test rows
    score_tr = sc.credit_score(X_tr)
    score_te = sc.credit_score(X_te)
    stability = {"psi_score_train_vs_test": metrics.psi(score_tr, score_te)}

    # ---- tables
    sc.binner_.iv_summary().to_csv(out_dir / "iv_summary.csv", index=False)
    sc.binner_.bin_table().to_csv(out_dir / "woe_bins.csv", index=False)
    points = sc.points_table()
    points.to_csv(out_dir / "scorecard_points.csv", index=False)
    cal = metrics.calibration_table(y_te, p_sc, 5)
    cal.to_csv(out_dir / "calibration_scorecard_test.csv", index=False)
    curve.to_csv(out_dir / "cutoff_curve_train_oof.csv", index=False)

    # ---- charts
    preds = {"WoE scorecard": p_sc, "Gradient boosting": p_gb}
    plots.roc(y_te, preds, fig_dir / "roc.png")
    plots.ks_chart(y_te, p_sc, fig_dir / "ks_scorecard.png", "WoE scorecard")
    plots.calibration(y_te, preds, fig_dir / "calibration.png")
    plots.score_distribution(y_te, score_te, fig_dir / "score_distribution.png")
    plots.iv_bar(sc.binner_.iv_summary(), sc.features_, fig_dir / "information_value.png", sc.iv_min)
    plots.cutoff_cost(curve, chosen, fig_dir / "cutoff_cost.png", COST_APPROVE_BAD, COST_REJECT_GOOD)

    results = {
        "dataset": {
            "name": "UCI Statlog (German Credit Data)",
            "rows": int(len(X)),
            "bad_rate": float(y.mean()),
            "sha256": DATA_SHA256,
            "excluded_columns": list(EXCLUDED),
        },
        "split": {"train": int(len(X_tr)), "test": int(len(X_te)), "stratified": True, "seed": SEED},
        "scorecard": {
            "best_params": sc_search.best_params_,
            "cv_auc_train": float(sc_search.best_score_),
            "features": sc.features_,
            "dropped": sc.dropped_,
            "coefficients": dict(zip(sc.features_, map(float, sc.model_.coef_[0]))),
            "intercept": float(sc.model_.intercept_[0]),
            "scaling": {"base_score": sc.base_score, "base_odds_good_to_bad": sc.base_odds, "pdo": sc.pdo},
            "score_range_test": [float(score_te.min()), float(score_te.max())],
        },
        "gradient_boosting": {
            "best_params": {k.replace("model__", ""): v for k, v in gb_search.best_params_.items()},
            "cv_auc_train": float(gb_search.best_score_),
        },
        "test": test,
        "test_auc_difference_gbm_minus_scorecard": auc_diff,
        "nested_repeated_cv_all_rows": nested_summary,
        "cutoff": {
            "costs": {"approve_bad": COST_APPROVE_BAD, "reject_good": COST_REJECT_GOOD},
            "chosen_threshold_from_train_oof": chosen,
            "test_at_chosen_threshold": test_at_cut,
            "bayes_threshold_if_calibrated": bayes,
            "test_at_bayes_threshold": test_at_bayes,
            "test_cost_if_everyone_approved": approve_all_cost,
        },
        "stability": stability,
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=float))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate the credit risk models.")
    parser.add_argument("--out", default=str(ROOT / "reports"), help="output folder (default: reports/)")
    parser.add_argument("--quick", action="store_true", help="small grids and one CV repeat, for a smoke test")
    args = parser.parse_args(argv)
    res = run(Path(args.out), n_boot=200 if args.quick else 2000, quick=args.quick)
    t = res["test"]
    print(f"Hold-out test set ({res['split']['test']} loans):")
    for name in ("scorecard", "gradient_boosting"):
        m = t[name]
        print(f"  {name:18s} AUC {m['auc']:.3f} (95% CI {m['auc_95ci'][0]:.3f}-{m['auc_95ci'][1]:.3f})"
              f"  Gini {m['gini']:.3f}  KS {m['ks']:.3f}  Brier {m['brier']:.3f}")
    print(f"Reports written to {args.out} in {res['runtime_seconds']} s")


if __name__ == "__main__":
    main()
