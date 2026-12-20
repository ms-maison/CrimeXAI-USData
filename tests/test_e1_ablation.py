from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from tests.test_e1_baseline import HAVE_XGB, toy_panel

needs_xgb = pytest.mark.skipif(not HAVE_XGB, reason="xgboost cannot be loaded")


def test_assign_groups_places_every_feature_once():
    from crime_xai.experiments.e1_ablation import assign_groups

    groups = assign_groups(
        ["lag_1w", "ring1_1w", "dist_bar", "cnt_bar", "temp_c"],
        {"history": ["lag_*", "ring*"], "bars": ["*_bar"], "weather": ["temp_c"]},
    )
    assert groups == {
        "history": ["lag_1w", "ring1_1w"],
        "bars": ["dist_bar", "cnt_bar"],
        "weather": ["temp_c"],
    }


@pytest.mark.parametrize(
    ("patterns", "message"),
    [
        ({"a": ["lag_*"]}, "without a group: \\['temp_c'\\]"),
        ({"a": ["lag_*", "temp_c"], "b": ["temp_*"]}, "in several groups: \\['temp_c'\\]"),
    ],
)
def test_assign_groups_rejects_gaps_and_overlaps(patterns, message):
    from crime_xai.experiments.e1_ablation import assign_groups

    with pytest.raises(ValueError, match=message):
        assign_groups(["lag_1w", "temp_c"], patterns)


def test_variants_leave_out_each_group():
    from crime_xai.experiments.e1_ablation import variants

    out = variants(["a1", "a2", "b1"], {"a": ["a1", "a2"], "b": ["b1"]}, history_group="a")
    assert out == {
        "full": ["a1", "a2", "b1"],
        "full_hist_mean": ["a1", "a2", "b1", "hist_mean"],
        "no_a": ["b1"],
        "no_b": ["a1", "a2"],
        "only_a": ["a1", "a2"],
        "only_a_hist_mean": ["a1", "a2", "hist_mean"],
    }


@needs_xgb
def test_ablation_fits_every_variant_with_the_tuned_parameters(tmp_path, rng):
    from crime_xai.experiments.e1_ablation import run
    from crime_xai.experiments.e1_baseline import dataset_info

    panel_df = toy_panel(rng)
    panel_df["lag_52w"] = rng.poisson(1.0, len(panel_df)).astype("float32")
    panel = tmp_path / "panel_dwelling.parquet"
    panel_df.to_parquet(panel)
    cfg = yaml.safe_load(Path("configs/e1.yaml").read_text())
    cfg["tuning"].update(num_boost_round=20, early_stopping_rounds=5)
    cfg["ablation"]["groups"] = {"history": ["lag_*"], "rest": ["risk", "count"]}
    cfg["ablation"]["history_group"] = "history"

    tuned = tmp_path / "tuning" / "results" / "e1_xgb_weighted_tuned.json"
    tuned.parent.mkdir(parents=True)
    tuned.write_text(
        json.dumps(
            {
                "dataset": dataset_info(panel),
                "code_commit": "abc1234",
                "device": "cpu",
                "tuning": {"best_params": {"max_depth": 2, "learning_rate": 0.3}},
            }
        )
    )
    path = run(cfg, panel, tuned, tmp_path / "out", "cpu")

    table = pd.read_csv(path, index_col=0)
    assert list(table.index) == [
        "full",
        "full_hist_mean",
        "no_history",
        "no_rest",
        "only_history",
        "only_history_hist_mean",
    ]
    assert table.loc["full_hist_mean", "n_features"] == 4
    record = json.loads((tmp_path / "out" / "results" / "e1_ablation_no_rest.json").read_text())
    assert record["features"] == ["lag_52w"]
    assert record["params"]["max_depth"] == 2
    assert record["tuned_from"]["code_commit"] == "abc1234"
