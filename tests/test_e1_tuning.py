from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from tests.test_e1_baseline import HAVE_XGB, toy_panel

pytestmark = pytest.mark.skipif(not HAVE_XGB, reason="xgboost cannot be loaded")


def small_config() -> dict:
    cfg = yaml.safe_load(Path("configs/e1.yaml").read_text())
    cfg["tuning"].update(
        n_trials=2,
        num_boost_round=20,
        early_stopping_rounds=5,
        startup_trials=1,
        warmup_rounds=0,
        report_every=5,
    )
    return cfg


def test_suggest_gives_ints_only_for_plain_integer_bounds():
    import optuna

    from crime_xai.experiments.e1_tuning import suggest

    space = {
        "max_depth": {"low": 3, "high": 10},
        "min_child_weight": {"low": 1, "high": 500, "log": True},
        "gamma": {"low": 0.0, "high": 10.0},
    }
    trial = optuna.create_study().ask()
    out = suggest(trial, space)
    assert isinstance(out["max_depth"], int)
    assert isinstance(out["min_child_weight"], float)
    assert 0.0 <= out["gamma"] <= 10.0


def test_tuning_resumes_the_study_and_writes_tuned_results(tmp_path, rng):
    from crime_xai.experiments.e1_tuning import run

    panel = tmp_path / "panel_dwelling.parquet"
    toy_panel(rng).to_parquet(panel)
    cfg = small_config()

    run(cfg, panel, tmp_path / "first", "cpu", ["undersample"])
    cfg["tuning"]["n_trials"] = 3
    paths = run(
        cfg,
        panel,
        tmp_path / "second",
        "cpu",
        ["undersample"],
        resume_from=tmp_path / "first" / "tuning" / "e1_tuning.db",
    )

    trials = pd.read_csv(tmp_path / "second" / "results" / "e1_tuning_undersample.csv")
    assert len(trials) == 3
    assert [p.name for p in paths] == ["e1_xgb_undersample_tuned.json"]
    assert (tmp_path / "second" / "ckpt" / "e1_xgb_undersample_tuned.ubj").exists()
