from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from tests.test_e1_baseline import needs_xgb, toy_panel

torch = pytest.importorskip("torch")
pytest.importorskip("interpret")

from crime_xai.experiments import e2_ebm, e2_nam  # noqa: E402
from tests.conftest import REPO_ROOT  # noqa: E402


@pytest.fixture
def cfg():
    c = yaml.safe_load((REPO_ROOT / "configs" / "e2.yaml").read_text())
    c["ebm"]["params"].update(interactions=2, outer_bags=2, max_rounds=300, n_jobs=1)
    c["nam"]["members"] = 2
    c["nam"]["train"].update(max_epochs=2, patience=1)
    for m in c["nam"]["models"].values():
        m["batch_size"] = 256
    c["nam"]["models"]["nam_exu"]["hidden"] = [32]
    c["nam"]["models"]["na2m"]["n_pairs"] = 1
    c["nam"]["shapes"].update(points=20, pair_points=5, centre_rows=500)
    return c


@pytest.fixture
def panel_path(tmp_path, rng):
    panel = toy_panel(rng)
    panel["other"] = rng.normal(size=len(panel)).astype(np.float32)
    path = tmp_path / "panel.parquet"
    panel.to_parquet(path)
    return path


@needs_xgb
def test_ebm_then_nam_and_na2m_write_results(tmp_path, panel_path, cfg):
    out = tmp_path / "out"
    e2_ebm.run(cfg, panel_path, out)
    ebm = json.loads((out / "results" / "e2_ebm.json").read_text())
    assert ebm["model"] == "ebm"
    assert len(ebm["pairs"]) == 2
    assert set(ebm["metrics"]) == {"val", "test", "test_city_share>=0.5"}
    assert pd.read_parquet(out / "shapes" / "e2_ebm.parquet")["term"].nunique() == 3

    paths = e2_nam.run(cfg, panel_path, out, "cpu", list(e2_nam.MODELS), pairs_run=out)
    assert [p.stem for p in paths] == ["e2_nam_exu", "e2_nam_mlp", "e2_na2m"]
    na2m = json.loads(paths[2].read_text())
    assert na2m["pairs"] == ebm["pairs"][:1]
    assert len(na2m["members"]) == 2
    assert 0 <= na2m["metrics"]["test"]["roc_auc_weekly"] <= 1
    imp = pd.read_csv(out / "results" / "e2_na2m_importance.csv")
    assert len(imp) == 4
    assert imp["term"].str.contains(" & ").sum() == 1
    mains = pd.read_parquet(out / "shapes" / "e2_na2m.parquet")
    assert set(mains["term"]) == {"risk", "count", "other"}
    # Centred on the train mean, the risk shape is not flat and rises with risk.
    risk = mains[(mains["term"] == "risk") & (mains["member"] == 0)]
    assert risk["value"].iloc[-1] > risk["value"].iloc[0]
    pair = pd.read_parquet(out / "shapes" / "e2_na2m_pairs.parquet")
    assert len(pair) == 2 * 5 * 5
    pred = pd.read_parquet(out / "predictions" / "e2_nam_mlp.parquet")
    assert pred["prob"].between(0, 1).all()


@needs_xgb
def test_nam_reloads_members_instead_of_training_again(tmp_path, panel_path, cfg, monkeypatch):
    out = tmp_path / "out"
    first = e2_nam.run(cfg, panel_path, out, "cpu", ["nam_mlp"])[0]

    def boom(*args, **kwargs):
        raise AssertionError("trained again")

    monkeypatch.setattr(e2_nam.nam, "fit_member", boom)
    second = e2_nam.run(cfg, panel_path, out, "cpu", ["nam_mlp"])[0]
    a, b = json.loads(first.read_text()), json.loads(second.read_text())
    assert a["metrics"]["test"] == b["metrics"]["test"]


@needs_xgb
def test_na2m_refuses_an_ebm_from_another_panel(tmp_path, panel_path, cfg):
    out = tmp_path / "out"
    e2_ebm.run(cfg, panel_path, out)
    record = json.loads((out / "results" / "e2_ebm.json").read_text())
    record["dataset"]["sha256"] = "0" * 64
    (out / "results" / "e2_ebm.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="trained on panel"):
        e2_nam.run(cfg, panel_path, out, "cpu", ["na2m"], pairs_run=out)
