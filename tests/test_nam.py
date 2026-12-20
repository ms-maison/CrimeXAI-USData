from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from crime_xai.models import nam  # noqa: E402


def toy(rng, n=4000):
    x = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "count": rng.poisson(0.3, n).astype(float) ** 3,
            "flat": np.ones(n),
        }
    ).astype(np.float32)
    logit = 2.5 * np.tanh(x["a"]) + 0.2 * x["b"] - 3
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8)
    return x, y.to_numpy()


def test_scaler_logs_skewed_columns_and_maps_to_unit_range(rng):
    x, _ = toy(rng)
    s = nam.InputScaler.fit(x, log_skew=2.0, clip_quantile=0.01)
    assert s.logged.tolist() == [False, False, True, False]
    z = s.transform(x)
    assert z.dtype == np.float32
    assert z.min() >= -1
    assert z.max() <= 1
    assert np.all(np.diff(z[np.argsort(x["a"].to_numpy()), 0]) >= 0)
    assert np.isfinite(z[:, 3]).all()
    again = nam.InputScaler.from_dict(s.to_dict()).transform(x)
    np.testing.assert_array_equal(again, z)


@pytest.mark.parametrize(("kind", "hidden"), [("exu", [16]), ("mlp", [8, 4])])
def test_batched_nets_match_one_net_per_feature(kind, hidden):
    torch.manual_seed(0)
    nets = nam.FeatureNets(3, 1, kind, hidden, dropout=0.0).eval()
    x = torch.randn(5, 3, 1)
    out = nets(x)
    for i in range(3):
        alone = torch.zeros(5, 3, 1)
        alone[:, i] = x[:, i]
        torch.testing.assert_close(nets(alone)[:, i], out[:, i])


def test_logit_is_bias_plus_terms_and_feature_dropout_only_in_training():
    torch.manual_seed(0)
    model = nam.NAM(
        3, "mlp", [8], dropout=0.0, feature_dropout=0.5, pairs=[(0, 2)], pair_hidden=[8]
    )
    x = torch.randn(6, 3)
    model.eval()
    logit, t = model(x)
    assert t.shape == (6, 4)
    torch.testing.assert_close(logit, t.sum(1) + model.bias)
    model.train()
    logit, t = model(x)
    assert not torch.allclose(logit, t.sum(1) + model.bias)


def test_pair_term_depends_only_on_its_features():
    torch.manual_seed(0)
    model = nam.NAM(3, "mlp", [8], 0.0, 0.0, pairs=[(0, 2)], pair_hidden=[8]).eval()
    x = torch.randn(4, 3)
    y = x.clone()
    y[:, 1] = 7.0
    torch.testing.assert_close(model.terms(x)[:, 3], model.terms(y)[:, 3])


def test_fit_member_learns_the_strong_feature(rng):
    x, y = toy(rng)
    s = nam.InputScaler.fit(x, 2.0, 0.01)
    z = torch.as_tensor(s.transform(x))
    tc = nam.TrainConfig(
        lr=0.01,
        weight_decay=0.0,
        lr_decay=1.0,
        output_penalty=0.0,
        batch_size=512,
        max_epochs=8,
        patience=3,
        pos_weight=1.0,
        amp=True,
    )
    torch.manual_seed(0)
    model = nam.build(4, {"kind": "mlp", "hidden": [16], "dropout": 0.0, "feature_dropout": 0.0})
    state, history = nam.fit_member(
        model, z[:3000], torch.tensor(y[:3000], dtype=torch.float32), z[3000:], y[3000:], tc, 0
    )
    assert 1 <= len(history) <= 8
    model.load_state_dict(state)
    assert max(h["val_pr_auc"] for h in history) > y[3000:].mean() * 2
    t = nam.predict_terms(model, z, 1000)
    spread = (t - t.mean(0)).std(0)
    assert spread.argmax() == 0
    np.testing.assert_allclose(
        nam.predict_logit(model, z, 700), t.sum(1) + model.bias.item(), rtol=1e-5, atol=1e-5
    )


def test_shape_grid_uses_distinct_values_or_quantiles(rng):
    x, _ = toy(rng)
    g = nam.shape_grid(x, 50)
    assert len(g) == 50
    assert g["flat"].unique().tolist() == [1.0]
    assert g["a"].is_monotonic_increasing
    assert g["a"].iloc[0] == x["a"].min()
    assert g["a"].iloc[-1] == x["a"].max()


def test_purify_pair_moves_main_effects_out_and_keeps_the_sum(rng):
    a, b = np.meshgrid(np.linspace(-1, 1, 6), np.linspace(0, 2, 5), indexing="ij")
    w = rng.integers(1, 20, size=a.shape).astype(float)
    w[0, 0] = 0.0
    values = 3 * a + np.sin(b) + a * b + 0.5
    pure, row, col, const = nam.purify_pair(values, w)
    np.testing.assert_allclose(pure + row[:, None] + col[None, :] + const, values, atol=1e-9)
    wn = w / w.sum()
    rows_mean = (wn * pure).sum(1) / wn.sum(1)
    cols_mean = (wn * pure).sum(0) / wn.sum(0)
    np.testing.assert_allclose(rows_mean, 0, atol=1e-8)
    np.testing.assert_allclose(cols_mean, 0, atol=1e-8)
    assert abs(wn.sum(1) @ row) < 1e-9
    assert abs(wn.sum(0) @ col) < 1e-9


def test_purify_pair_leaves_nothing_of_an_additive_term(rng):
    a, b = np.meshgrid(np.arange(4.0), np.arange(3.0), indexing="ij")
    w = np.outer(rng.random(4) + 0.1, rng.random(3) + 0.1)
    pure, _, _, _ = nam.purify_pair(2 * a - b**2, w)
    np.testing.assert_allclose(pure, 0, atol=1e-8)


def test_grid_index_picks_the_nearest_point():
    grid = np.array([0.0, 1.0, 4.0])
    assert nam.grid_index(np.array([-3, 0.4, 0.6, 2.4, 2.6, 9]), grid).tolist() == [
        0,
        0,
        1,
        1,
        2,
        2,
    ]


def test_fit_member_reports_each_epoch_and_stops_when_told(rng):
    x, y = toy(rng, n=1000)
    z = torch.as_tensor(nam.InputScaler.fit(x, 2.0, 0.01).transform(x))
    tc = nam.TrainConfig(0.01, 0.0, 1.0, 0.0, 256, 10, 10, 1.0, False)
    seen = []

    def stop_after_two(epoch, pr_auc):
        seen.append((epoch, pr_auc))
        if epoch == 1:
            raise RuntimeError("pruned")

    model = nam.build(4, {"kind": "mlp", "hidden": [8], "dropout": 0.0, "feature_dropout": 0.0})
    with pytest.raises(RuntimeError, match="pruned"):
        nam.fit_member(
            model,
            z[:800],
            torch.tensor(y[:800], dtype=torch.float32),
            z[800:],
            y[800:],
            tc,
            0,
            on_epoch=stop_after_two,
        )
    assert [e for e, _ in seen] == [0, 1]
