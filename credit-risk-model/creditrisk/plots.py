"""Charts saved as PNG files. Static images, light background, two series at most."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from . import metrics  # noqa: E402

BLUE = "#257de0"  # scorecard / bads
ORANGE = "#f47230"  # gradient boosting / goods
INK = "#191919"
INK_2 = "#666666"
GRID = "#e5e5e5"
SOURCE = "Data: UCI Statlog (German Credit), CC BY 4.0. Hold-out test set, n = {n}."


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _save(fig, path: Path, note: str):
    fig.text(0.01, 0.01, note, fontsize=7.5, color=INK_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def roc(y, preds: dict[str, np.ndarray], path: Path):
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for (name, p), colour in zip(preds.items(), [BLUE, ORANGE]):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=colour, linewidth=2, label=f"{name} (AUC {metrics.auc(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1, linestyle="--", label="No skill")
    ax.set_xlabel("False positive rate (goods flagged as risky)")
    ax.set_ylabel("True positive rate (bads caught)")
    ax.set_title("ROC curve on the hold-out set", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    _style(ax)
    _save(fig, path, SOURCE.format(n=len(y)))


def ks_chart(y, p, path: Path, name: str):
    curve = metrics.ks_curve(y, p)
    gap = (curve["cdf_good"] - curve["cdf_bad"]).abs()
    i = int(gap.idxmax())
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.step(curve["threshold"], curve["cdf_bad"], where="post", color=BLUE, linewidth=2, label="Bad loans")
    ax.step(curve["threshold"], curve["cdf_good"], where="post", color=ORANGE, linewidth=2, label="Good loans")
    t = curve.loc[i, "threshold"]
    ax.vlines(t, curve.loc[i, "cdf_bad"], curve.loc[i, "cdf_good"], color=INK, linewidth=1.2)
    ax.text(
        t + 0.015,
        curve.loc[i, "cdf_bad"] / 2,
        f"KS = {gap.max():.3f}\nlargest gap, at PD {t:.2f}",
        fontsize=9,
        color=INK,
        ha="left",
        va="center",
    )
    ax.set_xlabel("Predicted probability of default")
    ax.set_ylabel("Cumulative share of loans")
    ax.set_title(f"KS: separation of goods and bads ({name})", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    _style(ax)
    _save(fig, path, SOURCE.format(n=len(y)))


def calibration(y, preds: dict[str, np.ndarray], path: Path, n_bins: int = 5):
    fig, ax = plt.subplots(figsize=(5.6, 5))
    hi = 0
    for (name, p), colour in zip(preds.items(), [BLUE, ORANGE]):
        t = metrics.calibration_table(y, p, n_bins)
        hi = max(hi, t["predicted"].max(), t["observed"].max())
        ax.plot(t["predicted"], t["observed"], color=colour, linewidth=2, marker="o", markersize=7, label=name)
    lim = min(1.0, hi * 1.1)
    ax.plot([0, lim], [0, lim], color=INK_2, linewidth=1, linestyle="--", label="Perfect calibration")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Mean predicted default rate in band")
    ax.set_ylabel("Observed default rate in band")
    ax.set_title(f"Calibration by {n_bins} risk bands (~{len(y) // n_bins} loans each)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style(ax)
    _save(fig, path, SOURCE.format(n=len(y)) + " Small bands: read the trend.")


def score_distribution(y, score, path: Path):
    y = np.asarray(y)
    bins = np.linspace(np.floor(score.min() / 10) * 10, np.ceil(score.max() / 10) * 10, 20)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.hist(score[y == 0], bins=bins, histtype="step", color=ORANGE, linewidth=2, label="Good loans")
    ax.hist(score[y == 1], bins=bins, histtype="step", color=BLUE, linewidth=2, label="Bad loans")
    ax.set_xlabel("Scorecard points (higher = safer)")
    ax.set_ylabel("Number of loans")
    ax.set_title("Score distribution by outcome", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5)
    _style(ax)
    _save(fig, path, SOURCE.format(n=len(y)))


def iv_bar(iv: pd.DataFrame, selected: list[str], path: Path, iv_min: float):
    iv = iv.sort_values("iv")
    short = {
        "installment_rate_in_percentage_of_disposable_income": "installment rate (% of income)",
        "number_of_people_being_liable_to_provide_maintenance_for": "number of dependants",
        "number_of_existing_credits_at_this_bank": "existing credits at this bank",
        "status_of_existing_checking_account": "checking account status",
    }
    names = [short.get(f, f.replace("_", " ")) for f in iv["feature"]]
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    colours = [BLUE if f in selected else "#b8b8b8" for f in iv["feature"]]
    ax.barh(names, iv["iv"], color=colours, height=0.65)
    ax.axvline(iv_min, color=INK_2, linewidth=1, linestyle="--")
    ax.text(iv_min + 0.008, 0, f"IV cut-off {iv_min}", fontsize=8, color=INK_2, va="center")
    ax.set_xlabel("Information value (training set)")
    fig.suptitle("Information value by feature (blue = kept in the scorecard)", x=0.01, ha="left", fontsize=11, color=INK)
    ax.tick_params(axis="y", labelsize=8.5)
    _style(ax)
    ax.grid(False, axis="y")
    _save(fig, path, "Data: UCI Statlog (German Credit), CC BY 4.0. Training set, n = 700.")


def cutoff_cost(curve: pd.DataFrame, chosen: float, path: Path, cost_fn: float, cost_fp: float):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(curve["threshold"], curve["cost_per_applicant"], color=BLUE, linewidth=2)
    ax.axvline(chosen, color=INK, linewidth=1)
    ax.annotate(f"chosen cut-off PD {chosen:.2f}", (chosen, curve["cost_per_applicant"].max()), xytext=(6, -4),
                textcoords="offset points", fontsize=9, color=INK, va="top")
    ax.set_xlabel("Reject when predicted PD is at or above")
    ax.set_ylabel("Expected cost per applicant")
    ax.set_title(f"Cut-off choice: approving a bad costs {cost_fn:g}, rejecting a good costs {cost_fp:g}",
                 loc="left", fontsize=10)
    _style(ax)
    _save(fig, path, "Out-of-fold predictions on the training set (n = 700), so the test set is not used to pick the cut-off.")
