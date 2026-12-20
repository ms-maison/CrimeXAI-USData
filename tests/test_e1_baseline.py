from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from crime_xai.models.data import feature_columns, load_splits
from crime_xai.models.logistic import fit_logistic, skewed_columns

try:
    import xgboost  # noqa: F401
except Exception:  # the library itself fails to load without OpenMP
    HAVE_XGB = False
else:
    HAVE_XGB = True
needs_xgb = pytest.mark.skipif(not HAVE_XGB, reason="xgboost cannot be loaded")


def toy_panel(rng, n_cells=40, weeks=(("train", 30), ("val", 10), ("test", 10))) -> pd.DataFrame:
    parts, week = [], 0
    for split, n_weeks in weeks:
        for _ in range(n_weeks):
            risk = rng.normal(size=n_cells)
            p = 1 / (1 + np.exp(-(risk * 2 - 3)))
            events = rng.binomial(2, p)
            parts.append(
                pd.DataFrame(
                    {
                        "cell_id": np.arange(n_cells, dtype=np.int32),
                        "week": week,
                        "week_start": pd.Timestamp("2015-01-05") + pd.Timedelta(weeks=week),
                        "split": split,
                        "n_events": events,
                        "y": (events > 0).astype(np.int8),
                        "city_share": np.where(np.arange(n_cells) < 4, 0.3, 1.0),
                        "risk": risk.astype(np.float32),
                        "count": rng.poisson(0.2, n_cells).astype(np.float32) ** 3,
                    }
                )
            )
            week += 1
    return pd.concat(parts, ignore_index=True)


def test_feature_columns_leave_out_ids_and_target(rng):
    assert feature_columns(toy_panel(rng)) == ["risk", "count"]


def test_load_splits_keeps_rows_per_split(tmp_path, rng):
    panel = toy_panel(rng)
    panel.to_parquet(tmp_path / "panel.parquet")
    splits = load_splits(tmp_path / "panel.parquet")
    assert {k: len(v.y) for k, v in splits.items()} == {"train": 1200, "val": 400, "test": 400}
    inside = splits["test"].subset(splits["test"].city_share >= 0.5)
    assert len(inside.y) == 360
    assert list(inside.x.columns) == ["risk", "count"]


def test_logistic_logs_only_skewed_non_negative_columns(rng):
    panel = toy_panel(rng)
    x = panel[["risk", "count"]]
    assert skewed_columns(x, threshold=2.0) == ["count"]
    model = fit_logistic(x, panel["y"].to_numpy(), c=1.0, max_iter=500, log_skew=2.0, seed=0)
    assert model.predict_proba(x)[:, 1].shape == (len(x),)


@needs_xgb
def test_undersample_keeps_every_positive_and_the_ratio():
    from crime_xai.models.xgb import undersample

    y = np.array([0] * 90 + [1] * 10)
    rows = undersample(y, negatives_per_positive=2.0, seed=0)
    assert (y[rows] == 1).sum() == 10
    assert (y[rows] == 0).sum() == 20
    assert np.all(np.diff(rows) > 0)


@needs_xgb
def test_platt_is_monotone_in_the_margin():
    from crime_xai.models.calibration import Platt

    rng = np.random.default_rng(0)
    margin = rng.normal(size=500)
    y = (rng.random(500) < 1 / (1 + np.exp(-margin))).astype(int)
    prob = Platt().fit(margin, y).predict(np.sort(margin))
    assert np.all(np.diff(prob) >= 0)


@needs_xgb
def test_run_writes_results_and_predictions(tmp_path, rng):
    from crime_xai.experiments.e1_baseline import MODELS, run

    toy_panel(rng).to_parquet(tmp_path / "panel_dwelling.parquet")
    cfg = yaml.safe_load(Path("configs/e1.yaml").read_text())
    cfg["xgboost"]["num_boost_round"] = 20
    cfg["xgboost"]["early_stopping_rounds"] = 5

    paths = run(cfg, tmp_path / "panel_dwelling.parquet", tmp_path / "out", "cpu", list(MODELS))

    assert [p.name for p in paths] == [f"e1_{m}.json" for m in MODELS]
    result = json.loads(paths[1].read_text())
    assert set(result["metrics"]) == {"val", "test", "test_city_share>=0.5"}
    assert 0 < result["metrics"]["test"]["roc_auc_weekly"] <= 1
    assert result["n_train_rows"] < 1200
    preds = pd.read_parquet(tmp_path / "out" / "predictions" / "e1_logistic.parquet")
    assert len(preds) == 800
