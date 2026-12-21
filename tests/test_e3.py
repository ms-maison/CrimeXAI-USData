from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from tests.test_e1_baseline import needs_xgb, toy_panel

pytest.importorskip("torch")
pytest.importorskip("shap")
pytest.importorskip("lime")

from crime_xai.experiments import e1_baseline, e2_nam, e3_xai
from tests.conftest import REPO_ROOT


def load(name: str) -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / name).read_text())


@pytest.fixture
def trained(tmp_path, rng):
    """A toy panel with an XGBoost (E1) and a 2-member NAM-MLP (E2) trained on it."""
    panel = toy_panel(rng)
    panel["other"] = rng.normal(size=len(panel)).astype(np.float32)
    path = tmp_path / "panel.parquet"
    panel.to_parquet(path)
    run = tmp_path / "run"
    e1 = load("e1.yaml")
    e1["xgboost"]["num_boost_round"] = 20
    e1_baseline.run(e1, path, run, "cpu", ["xgb_weighted"])
    e2 = load("e2.yaml")
    e2["nam"]["members"] = 2
    e2["nam"]["train"].update(max_epochs=2, patience=1)
    e2["nam"]["models"]["nam_mlp"].update(batch_size=256, hidden=[8])
    e2["nam"]["shapes"]["centre_rows"] = 200
    e2_nam.run(e2, path, run, "cpu", ["nam_mlp"])
    return path, run


@pytest.fixture
def cfg():
    c = load("e3.yaml")
    c["instances"]["per_stratum"] = 6
    c["background_rows"] = 10
    c["kernel_shap"]["nsamples"] = 50
    c["lime"].update(train_rows=200, num_samples=100)
    c["removal"].update(per_stratum=3, background_rows=4)
    c["stability"].update(per_stratum=2, lime_seeds=2, kernel_shap_seeds=2, xgb_seeds=2)
    c["effects"].update(features=2, rows=300, bins=4)
    return c


@needs_xgb
def test_e3_writes_every_table(tmp_path, trained, cfg):
    panel, run = trained
    out = tmp_path / "e3"
    path = e3_xai.run(
        cfg, panel, run / "ckpt" / "e1_xgb_weighted.ubj", run / "ckpt" / "e2_nam_mlp", out, "cpu"
    )
    record = json.loads(path.read_text())
    assert record["models"]["nam"]["exp_id"] == "e2_nam_mlp"
    assert record["nam_members"] == 2
    assert len(record["xgb_seed_roc_auc"]) == 2
    res = out / "results"

    gt = pd.read_csv(res / "e3_ground_truth.csv")
    assert set(gt["method"]) == {"kernel_shap", "lime_quartile", "lime_continuous"}
    assert set(gt["stratum"]) <= {"TP", "FP", "FN", "TN", "all"}
    assert "all" in set(gt["stratum"])

    local = pd.read_parquet(out / "attributions" / "e3_local.parquet")
    assert set(local["model"] + ":" + local["method"]) == {
        "xgb:tree_shap",
        "xgb:kernel_shap",
        "xgb:lime_quartile",
        "xgb:lime_continuous",
        "nam:exact",
        "nam:kernel_shap",
        "nam:lime_quartile",
        "nam:lime_continuous",
    }
    # The NAM ensemble is additive: KernelSHAP on it matches the exact attribution closely
    # even with few samples, as there are only three features.
    nam_rows = local[local["model"] == "nam"].set_index(["method", "row"])[
        ["risk", "count", "other"]
    ]
    np.testing.assert_allclose(
        nam_rows.loc["kernel_shap"].to_numpy(), nam_rows.loc["exact"].to_numpy(), atol=1e-4
    )

    removal = pd.read_csv(res / "e3_removal.csv")
    assert {"random", "exact", "tree_shap"} <= set(removal["method"])
    table = pd.read_csv(res / "e3_global_importance.csv", index_col=0)
    assert set(table.index) == {"risk", "count", "other"}
    assert {"xgb:gain", "xgb:tree_shap", "nam:exact"} <= set(table.columns)
    assert (
        len(pd.read_csv(res / "e3_global_agreement.csv"))
        == len(table.columns) * (len(table.columns) - 1) // 2
    )
    stab = pd.read_csv(res / "e3_stability_local.csv")
    assert {"exact, members", "tree_shap, training seeds", "lime_quartile seeds"} <= set(
        stab["source"]
    )
    weekly = pd.read_csv(res / "e3_stability_weekly.csv")
    assert set(weekly["model"]) == {"xgb", "nam"}
    assert weekly["week"].nunique() == 10
    eff = pd.read_csv(res / "e3_effects.csv")
    nam_ale = eff[(eff["a"] == "nam:ale") & (eff["b"] == "nam:shape")]
    assert len(nam_ale) == 2
    # ALE of an additive model is its shape function.
    assert (nam_ale["rmse"] < 1e-4).all()
