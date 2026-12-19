from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from tests.test_e1_baseline import HAVE_XGB, toy_panel

pytestmark = pytest.mark.skipif(not HAVE_XGB, reason="xgboost cannot be loaded")


def train_toy(tmp_path: Path, rng) -> tuple[dict, Path, Path]:
    """Config, panel and run directory of a small E1 baseline run on a toy panel."""
    from crime_xai.experiments.e1_baseline import run

    panel = tmp_path / "panel_dwelling.parquet"
    toy_panel(rng).to_parquet(panel)
    cfg = yaml.safe_load(Path("configs/e1.yaml").read_text())
    cfg["xgboost"]["num_boost_round"] = 30
    cfg["bootstrap"]["n_boot"] = 30
    run(cfg, panel, tmp_path / "run", "cpu", ["logistic", "xgb_weighted"])
    return cfg, panel, tmp_path / "run"


def test_bootstrap_compares_saved_predictions(tmp_path, rng):
    from crime_xai.experiments.e1_bootstrap import run

    cfg, panel, run_dir = train_toy(tmp_path, rng)
    preds = [run_dir / "predictions" / f"{m}.parquet" for m in ("e1_logistic", "e1_xgb_weighted")]
    path = run(cfg, panel, preds, "e1_logistic", tmp_path / "out")

    table = pd.read_csv(path.with_suffix(".csv"))
    assert set(table["scope"]) == {"test", "test_city_share>=0.5"}
    assert set(table["model"]) == {"e1_logistic", "e1_xgb_weighted"}
    saved = json.loads((run_dir / "results" / "e1_xgb_weighted.json").read_text())
    point = table.set_index(["scope", "model", "metric"])["estimate"]
    assert point[("test", "e1_xgb_weighted", "pr_auc")] == pytest.approx(
        saved["metrics"]["test"]["pr_auc"], rel=1e-5
    )
    record = json.loads(path.read_text())
    assert [m["exp_id"] for m in record["models"]] == ["e1_logistic", "e1_xgb_weighted"]


def test_bootstrap_refuses_predictions_from_another_panel(tmp_path, rng):
    from crime_xai.experiments.e1_bootstrap import run

    cfg, _, run_dir = train_toy(tmp_path, rng)
    other = tmp_path / "other" / "panel_dwelling.parquet"
    other.parent.mkdir()
    toy_panel(rng).to_parquet(other)
    with pytest.raises(ValueError, match="trained on panel"):
        run(cfg, other, [run_dir / "predictions" / "e1_logistic.parquet"], "e1_logistic", tmp_path)
