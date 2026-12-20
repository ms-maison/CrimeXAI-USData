from __future__ import annotations

from crime_xai.reports import model_report
from tests.conftest import REPO_ROOT

RUNS = [REPO_ROOT / "experiments" / "kaggle" / r for r in ("e1_v2", "e2_ebm", "e2_nam")]


def test_later_runs_replace_results_with_the_same_exp_id(tmp_path):
    results = model_report.load_results(RUNS)
    assert {"e1_xgb_weighted_tuned", "e2_ebm", "e2_nam_mlp", "e2_na2m"} <= set(results)
    assert results["e2_ebm"]["run"].endswith("e2_ebm")
    assert model_report.latest(RUNS, "results/e2_bootstrap.csv").parent.parent.name == "e2_nam"


def test_report_has_every_section_and_its_figures(tmp_path):
    path = model_report.build_report(RUNS, REPO_ROOT / "experiments/kaggle/e1_ablation", tmp_path)
    text = path.read_text()
    for heading in ("## 1.", "## 2. So với P1", "## 3. Ablation", "## 4."):
        assert heading in text
    assert "| NAM-MLP | 0,733" in text
    assert (tmp_path / "figures" / "e2_roc_auc_diff.png").stat().st_size > 0
    assert (tmp_path / "figures" / "e2_shapes.png").stat().st_size > 0
    # No stray pipes inside a table cell.
    header = next(line for line in text.splitlines() if line.startswith("| Hạng"))
    assert header.count("|") == 6
