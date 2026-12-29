import json

from creditrisk.pipeline import cost_curve, run


def test_cost_curve_extremes():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    c = cost_curve(y, p, thresholds=[0.0, 0.5, 1.01]).set_index("threshold")
    assert c.loc[0.0, "approval_rate"] == 0.0  # reject all: 2 goods x 1 / 4
    assert c.loc[0.0, "cost_per_applicant"] == 0.5
    assert c.loc[0.5, "cost_per_applicant"] == 0.0
    assert c.loc[1.01, "cost_per_applicant"] == 2.5  # approve all: 2 bads x 5 / 4


def test_quick_run_writes_reports(tmp_path):
    res = run(tmp_path, n_boot=50, quick=True)
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["split"]["test"] == 300
    assert 0.5 < res["test"]["scorecard"]["auc"] <= 1.0
    for name in ["roc", "ks_scorecard", "calibration", "score_distribution", "information_value", "cutoff_cost"]:
        assert (tmp_path / "figures" / f"{name}.png").stat().st_size > 5000
    assert (tmp_path / "scorecard_points.csv").exists()
