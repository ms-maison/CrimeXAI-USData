from __future__ import annotations

import json

import matplotlib
import pandas as pd
import pytest

from tests.test_e1_baseline import HAVE_XGB
from tests.test_e1_bootstrap import train_toy

pytestmark = pytest.mark.skipif(not HAVE_XGB, reason="xgboost cannot be loaded")


def test_xai_writes_importance_shap_and_figures(tmp_path, rng):
    from crime_xai.experiments.e1_xai import run

    matplotlib.use("Agg")
    cfg, panel, run_dir = train_toy(tmp_path, rng)
    cfg["xai"].update(permutation_repeats=2, top_k=2, figure_rows=100, dependence_top=2)
    out = tmp_path / "out"
    [path] = run(cfg, panel, [run_dir / "ckpt" / "e1_xgb_weighted.ubj"], out, "cpu")

    record = json.loads(path.read_text())
    assert record["model"]["exp_id"] == "e1_xgb_weighted"
    assert len(record["agreement"]) == 3
    table = pd.read_csv(out / "results" / "e1_xai_e1_xgb_weighted.csv", index_col=0)
    assert set(table.index) == {"risk", "count"}
    assert table["rank_mean_abs_shap"].min() == 1
    shap = pd.read_parquet(out / "shap" / "e1_xgb_weighted.parquet")
    assert len(shap) == 400
    assert list(shap.columns) == ["cell_id", "week", "risk", "count", "bias"]
    for kind in ("importance", "shap", "dependence"):
        assert (out / "figures" / f"e1_xai_e1_xgb_weighted_{kind}.png").stat().st_size > 0
