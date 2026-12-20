from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from tests.test_e1_baseline import needs_xgb, toy_panel

torch = pytest.importorskip("torch")
pytest.importorskip("interpret")

from crime_xai.experiments import e2_ebm, e2_nam, e2_tuning  # noqa: E402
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
    assert na2m["purified"]
    assert not json.loads(paths[1].read_text())["purified"]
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


@needs_xgb
def test_purified_terms_keep_each_row_sum(tmp_path, panel_path, cfg):
    from crime_xai.models import nam
    from crime_xai.models.data import load_splits

    splits = load_splits(panel_path)
    x = splits["train"].x
    scaler = nam.InputScaler.fit(x, 2.0, 0.01)
    torch.manual_seed(0)
    mcfg = {
        "kind": "mlp",
        "hidden": [8],
        "dropout": 0.0,
        "feature_dropout": 0.0,
        "pair_hidden": [8],
    }
    members = [nam.build(3, mcfg, [(0, 2)]).eval() for _ in range(2)]
    purifier = e2_nam.Purifier(members, scaler, x, x.iloc[:500], [(0, 2)], n_points=6)
    z = torch.as_tensor(scaler.transform(x))
    raw = nam.predict_terms(members[1], z, 256)
    pure = purifier.apply(1, raw, x)
    const = purifier.parts[0][1][3]
    np.testing.assert_allclose(pure.sum(1) + const, raw.sum(1), rtol=1e-5, atol=1e-5)
    assert not np.allclose(pure[:, 0], raw[:, 0])
    np.testing.assert_array_equal(pure[:, 1], raw[:, 1])


@needs_xgb
def test_tuning_writes_trials_and_a_tuned_ensemble(tmp_path, panel_path, cfg):
    cfg["nam"]["tuning"].update(n_trials=2, max_epochs=1, startup_trials=1, warmup_epochs=0)
    cfg["nam"]["members"] = 1
    out = tmp_path / "out"
    paths = e2_tuning.run(cfg, panel_path, out, "cpu", ["nam_mlp"])
    record = json.loads(paths[0].read_text())
    assert record["exp_id"] == "e2_nam_mlp_tuned"
    assert set(record["tuning"]["best_params"]) == {
        "lr",
        "weight_decay",
        "output_penalty",
        "pos_weight_power",
        "dropout",
        "feature_dropout",
    }
    assert record["config"]["model"]["train"]["lr"] == record["tuning"]["best_params"]["lr"]
    assert len(pd.read_csv(out / "results" / "e2_tuning_nam_mlp.csv")) == 2
    assert (out / "tuning" / "e2_tuning.db").exists()
