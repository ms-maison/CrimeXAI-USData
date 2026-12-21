"""E3: post hoc explanations of the tuned XGBoost (E1) and the tuned NAM-MLP (E2).

The NAM is additive, so its exact attribution of a row is known (xai.local); KernelSHAP,
LIME and ALE run on it are scored against that answer. On XGBoost, which has no such answer,
the same explainers are compared with TreeSHAP and with each other, and every explainer of
both models is scored by deletion and insertion. All margins are logits before Platt
scaling, which is affine on the logit and does not change rankings.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
import yaml

from crime_xai.eval.agreement import global_agreement, local_agreement
from crime_xai.eval.faithfulness import curve_scores, ground_truth_errors, removal_curves
from crime_xai.eval.metrics import mean_weekly_roc_auc
from crime_xai.experiments.e1_baseline import code_commit, dataset_info, source_result
from crime_xai.models import nam
from crime_xai.models.data import load_splits
from crime_xai.models.xgb import fit_xgb
from crime_xai.xai.ale import ale_1d, ale_edges, binned_mean, curve_agreement
from crime_xai.xai.importance import gain_importance, iteration_range, tree_shap
from crime_xai.xai.local import additive_attribution, kernel_shap, lime_attributions

log = logging.getLogger(__name__)

STRATA = ("TP", "FP", "FN", "TN")


class XGBMargin:
    def __init__(self, booster: xgb.Booster):
        self.booster, self.rounds = booster, iteration_range(booster)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.booster.inplace_predict(
            np.asarray(x, dtype=np.float32), iteration_range=self.rounds, predict_type="margin"
        ).astype(np.float64)


class NAMEnsemble:
    """The members of a NAM run, with the ensemble margin and per-member terms, in fp32."""

    def __init__(self, ckpt: Path, model_cfg: dict, n_features: int, device: str):
        self.scaler = nam.InputScaler.from_dict(json.loads((ckpt / "scaler.json").read_text()))
        self.device = torch.device(device)
        self.members = []
        for path in sorted(ckpt.glob("member_*.pt"), key=lambda p: int(p.stem.split("_")[1])):
            m = nam.build(n_features, model_cfg).to(self.device)
            m.load_state_dict(torch.load(path, map_location=self.device)["state"])
            self.members.append(m.eval())
        if not self.members:
            raise FileNotFoundError(f"no member_*.pt in {ckpt}")
        self.batch = model_cfg.get("batch_size", 16384)

    def member_terms(self, x: np.ndarray) -> np.ndarray:
        """Terms of every member, shape (members, n, n_features)."""
        z = self.scaler.transform(pd.DataFrame(np.asarray(x), columns=self.scaler.columns))
        z = torch.as_tensor(z, device=self.device)
        return np.stack([nam.predict_terms(m, z, self.batch) for m in self.members])

    def terms(self, x: np.ndarray) -> np.ndarray:
        return self.member_terms(x).mean(axis=0)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        bias = np.mean([m.bias.item() for m in self.members])
        return self.terms(x).sum(axis=1).astype(np.float64) + bias


def select_rows(
    margin: np.ndarray, y: np.ndarray, week: np.ndarray, top_share: float, per: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Test rows drawn per stratum, and the stratum of every test row. A row is predicted
    positive when it is in the top_share of the cells of its week by margin."""
    frame = pd.DataFrame({"m": margin, "w": week})
    rank = frame.groupby("w")["m"].rank(ascending=False, method="first")
    size = frame.groupby("w")["m"].transform("size")
    top = (rank <= np.ceil(top_share * size)).to_numpy()
    stratum = np.where(top, np.where(y == 1, "TP", "FP"), np.where(y == 1, "FN", "TN"))
    rng = np.random.default_rng(seed)
    rows = []
    for s in STRATA:
        idx = np.flatnonzero(stratum == s)
        rows.append(np.sort(rng.choice(idx, min(per, len(idx)), replace=False)))
    return np.concatenate(rows), stratum


def first_per_stratum(stratum: np.ndarray, per: int) -> np.ndarray:
    """Positions of the first `per` rows of each stratum in an instance list."""
    return np.concatenate([np.flatnonzero(stratum == s)[:per] for s in STRATA])


def summarise(rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Mean of every metric column per key and stratum, plus an 'all' stratum."""
    metrics = [c for c in rows.columns if c not in [*keys, "stratum"]]
    both = pd.concat([rows, rows.assign(stratum="all")])
    out = both.groupby([*keys, "stratum"], sort=False)[metrics].mean().reset_index()
    return out.assign(rows=both.groupby([*keys, "stratum"], sort=False).size().to_numpy())


def explain(
    f, x: np.ndarray, background: np.ndarray, lime_train: np.ndarray, features, cfg, seed
) -> dict[str, np.ndarray]:
    kcfg, lcfg = cfg["kernel_shap"], cfg["lime"]
    out = {}
    t = time.perf_counter()
    out["kernel_shap"] = kernel_shap(f, x, background, kcfg["nsamples"], kcfg["l1_reg"], seed)
    log.info("kernel_shap: %d rows in %.0f s", len(x), time.perf_counter() - t)
    for name, discretize in (("lime_quartile", True), ("lime_continuous", False)):
        t = time.perf_counter()
        out[name] = lime_attributions(
            f, x, lime_train, features, discretize, lcfg["num_samples"], seed
        )
        log.info("%s: %d rows in %.0f s", name, len(x), time.perf_counter() - t)
    return out


def pairwise(attr: dict[str, np.ndarray], pairs, stratum: np.ndarray, k: int) -> pd.DataFrame:
    """Per-row agreement of each (estimate, reference) pair of attributions."""
    rows = []
    for a, b in pairs:
        rows.append(local_agreement(attr[a], attr[b], k).assign(a=a, b=b, stratum=stratum))
    return pd.concat(rows, ignore_index=True)


def seed_stability(runs: list[np.ndarray], stratum: np.ndarray, k: int, **keys) -> pd.DataFrame:
    """Agreement between every two runs of one explainer (seeds, members), per row."""
    rows = [
        local_agreement(runs[i], runs[j], k).assign(stratum=stratum, run_a=i, run_b=j)
        for i, j in combinations(range(len(runs)), 2)
    ]
    return pd.concat(rows, ignore_index=True).assign(**keys).drop(columns=["run_a", "run_b"])


def weekly_stability(attr: np.ndarray, week: np.ndarray, features, k: int) -> pd.DataFrame:
    """Each test week's global ranking (mean |attribution|) against that of the whole year."""
    year = pd.Series(np.abs(attr).mean(axis=0), index=features)
    rows = []
    for w in np.unique(week):
        wk = pd.Series(np.abs(attr[week == w]).mean(axis=0), index=features)
        g = global_agreement(pd.DataFrame({"week": wk, "year": year}), k).iloc[0]
        rows.append({"week": int(w), **g.drop(["a", "b"]).to_dict()})
    return pd.DataFrame(rows)


def run(
    cfg: dict,
    panel_path: Path,
    xgb_model: Path,
    nam_ckpt: Path,
    out_dir: Path,
    device: str,
    ebm_run: Path | None = None,
) -> Path:
    start = time.perf_counter()
    seed, k = cfg["seed"], cfg["top_k"]
    dataset = dataset_info(panel_path)
    splits = load_splits(panel_path)
    train, test = splits["train"], splits["test"]
    features = list(test.x.columns)
    nf = len(features)
    k = min(k, nf)
    dirs = {d: out_dir / d for d in ("results", "attributions")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    runtimes = {}

    def lap(name: str, t0: float) -> float:
        runtimes[name] = round(time.perf_counter() - t0, 1)
        log.info("%s done in %.0f s", name, runtimes[name])
        return time.perf_counter()

    xgb_run, xgb_id = xgb_model.parent.parent, xgb_model.stem
    nam_run, nam_id = nam_ckpt.parent.parent, nam_ckpt.name
    sources = {
        "xgb": source_result(xgb_run, xgb_id, dataset["sha256"]),
        "nam": source_result(nam_run, nam_id, dataset["sha256"]),
    }
    xgb_record = json.loads((xgb_run / "results" / f"{xgb_id}.json").read_text())
    nam_record = json.loads((nam_run / "results" / f"{nam_id}.json").read_text())
    booster = xgb.Booster()
    booster.load_model(xgb_model)
    booster.set_param({"device": device})
    models = {
        "xgb": XGBMargin(booster),
        "nam": NAMEnsemble(nam_ckpt, nam_record["config"]["model"], nf, device),
    }
    x_test = test.x.to_numpy(np.float64)

    # Rows, background and LIME's training sample.
    t = time.perf_counter()
    margins = {m: f(x_test) for m, f in models.items()}
    icfg = cfg["instances"]
    rows, stratum_all = select_rows(
        margins["xgb"], test.y, test.week, icfg["top_share"], icfg["per_stratum"], seed
    )
    stratum = stratum_all[rows]
    x = x_test[rows]
    rng = np.random.default_rng(seed)
    x_train = train.x.to_numpy(np.float64)
    background = x_train[rng.choice(len(x_train), cfg["background_rows"], replace=False)]
    lime_train = x_train[rng.choice(len(x_train), cfg["lime"]["train_rows"], replace=False)]
    pd.DataFrame(
        {
            "test_row": rows,
            "cell_id": test.cell_id[rows],
            "week": test.week[rows],
            "y": test.y[rows],
            "stratum": stratum,
            "xgb_margin": margins["xgb"][rows],
            "nam_margin": margins["nam"][rows],
        }
    ).to_parquet(dirs["attributions"] / "e3_instances.parquet", index=False)

    # Local attributions of the instances.
    attr = {"xgb": {}, "nam": {}}
    attr["xgb"]["tree_shap"] = tree_shap(booster, pd.DataFrame(x, columns=features))[:, :-1]
    nam_bg_member = models["nam"].member_terms(background)
    nam_x_member = models["nam"].member_terms(x)
    attr["nam"]["exact"] = additive_attribution(nam_x_member.mean(0), nam_bg_member.mean(0))
    t = lap("setup", t)
    for m, f in models.items():
        attr[m].update(explain(f, x, background, lime_train, features, cfg, seed))
        t = lap(f"explain_{m}", t)
    pd.concat(
        [
            pd.DataFrame(a, columns=features).assign(model=m, method=meth, row=np.arange(len(a)))
            for m, d in attr.items()
            for meth, a in d.items()
        ],
        ignore_index=True,
    ).to_parquet(dirs["attributions"] / "e3_local.parquet", index=False)

    # Faithfulness against the NAM's exact attribution.
    truth = attr["nam"]["exact"]
    gt_rows = pd.concat(
        [
            ground_truth_errors(attr["nam"][meth], truth, k).assign(method=meth, stratum=stratum)
            for meth in ("kernel_shap", "lime_quartile", "lime_continuous")
        ],
        ignore_index=True,
    )
    gt_rows.to_parquet(dirs["attributions"] / "e3_ground_truth_rows.parquet", index=False)
    summarise(gt_rows, ["method"]).to_csv(dirs["results"] / "e3_ground_truth.csv", index=False)

    # Local agreement within each model and across the two.
    flat = {f"{m}:{meth}": a for m, d in attr.items() for meth, a in d.items()}
    pairs = [(f"{m}:{a}", f"{m}:{b}") for m in attr for b, a in combinations(list(attr[m]), 2)] + [
        ("nam:exact", "xgb:tree_shap"),
        ("nam:kernel_shap", "xgb:kernel_shap"),
    ]
    local = pairwise(flat, pairs, stratum, k)
    summarise(local, ["a", "b"]).to_csv(dirs["results"] / "e3_local_agreement.csv", index=False)
    t = lap("agreement", t)

    # Deletion and insertion, on a subset of the instances.
    rcfg = cfg["removal"]
    sub = first_per_stratum(stratum, rcfg["per_stratum"])
    bg_small = background[: rcfg["background_rows"]]
    removal = []
    for m, f in models.items():
        orders = {meth: np.argsort(-a[sub], axis=1, kind="stable") for meth, a in attr[m].items()}
        orders["random"] = np.argsort(rng.random((len(sub), nf)), axis=1)
        for meth, order in orders.items():
            d, i = removal_curves(f, x[sub], bg_small, order)
            removal.append(curve_scores(d, i).assign(model=m, method=meth, stratum=stratum[sub]))
    removal = pd.concat(removal, ignore_index=True)
    removal.to_parquet(dirs["attributions"] / "e3_removal_rows.parquet", index=False)
    summarise(removal, ["model", "method"]).to_csv(dirs["results"] / "e3_removal.csv", index=False)
    t = lap("removal", t)

    # Global rankings: full test for TreeSHAP, the exact NAM attribution and gain; the
    # stratified instances for the sampled explainers, next to the exact answer on them.
    shap_full = tree_shap(booster, test.x)[:, :-1]
    nam_full_member = models["nam"].member_terms(x_test)
    nam_full = additive_attribution(nam_full_member.mean(0), nam_bg_member.mean(0))
    table = pd.DataFrame(index=pd.Index(features, name="feature"))
    table["xgb:gain"] = gain_importance(booster, features)["gain"]
    perm = xgb_run / "results" / f"e1_xai_{xgb_id}.csv"
    if perm.exists():
        table["xgb:permutation"] = pd.read_csv(perm, index_col=0)["permutation"]
    table["xgb:tree_shap"] = np.abs(shap_full).mean(axis=0)
    table["nam:exact"] = np.abs(nam_full).mean(axis=0)
    for name, a in flat.items():
        table[f"{name} (instances)"] = np.abs(a).mean(axis=0)
    if ebm_run is not None:
        ebm = pd.read_csv(ebm_run / "results" / "e2_ebm_importance.csv")
        table["ebm"] = ebm[ebm["order"] == 1].set_index("term")["mean_abs"]
    table.to_csv(dirs["results"] / "e3_global_importance.csv")
    global_agreement(table.fillna(0.0), k).to_csv(
        dirs["results"] / "e3_global_agreement.csv", index=False
    )
    t = lap("global", t)

    # Stability: explainer seeds, NAM members, XGBoost seeds and test weeks.
    scfg = cfg["stability"]
    st = first_per_stratum(stratum, scfg["per_stratum"])
    stab = []
    for m, f in models.items():
        for meth, n_seeds in (
            ("lime_quartile", scfg["lime_seeds"]),
            ("lime_continuous", scfg["lime_seeds"]),
            ("kernel_shap", scfg["kernel_shap_seeds"]),
        ):
            runs = [attr[m][meth][st]]
            for s in range(1, n_seeds):
                if meth == "kernel_shap":
                    kc = cfg["kernel_shap"]
                    runs.append(
                        kernel_shap(f, x[st], background, kc["nsamples"], kc["l1_reg"], seed + s)
                    )
                else:
                    runs.append(
                        lime_attributions(
                            f,
                            x[st],
                            lime_train,
                            features,
                            meth == "lime_quartile",
                            cfg["lime"]["num_samples"],
                            seed + s,
                        )
                    )
            stab.append(seed_stability(runs, stratum[st], k, model=m, source=f"{meth} seeds"))
        t = lap(f"stability_seeds_{m}", t)
    member_attr = [
        additive_attribution(nam_x_member[j], nam_bg_member[j]) for j in range(len(nam_x_member))
    ]
    stab.append(seed_stability(member_attr, stratum, k, model="nam", source="exact, members"))

    xgb_seed_attr, xgb_seed_global, seed_auc = [attr["xgb"]["tree_shap"]], [], []
    xgb_seed_global.append(np.abs(shap_full).mean(axis=0))
    seed_auc.append(mean_weekly_roc_auc(test.y, margins["xgb"], test.week))
    # Rounds and early stopping of the final fit: the tuning ones for a tuned model.
    xcfg = xgb_record["config"].get("tuning") or xgb_record["config"]["xgboost"]
    for s in range(1, scfg["xgb_seeds"]):
        params = {**xgb_record["params"], "device": device, "seed": seed + s}
        b = fit_xgb(
            train.x,
            train.y,
            splits["val"].x,
            splits["val"].y,
            params,
            xcfg["num_boost_round"],
            xcfg["early_stopping_rounds"],
        )
        xgb_seed_attr.append(tree_shap(b, pd.DataFrame(x, columns=features))[:, :-1])
        xgb_seed_global.append(np.abs(tree_shap(b, test.x)[:, :-1]).mean(axis=0))
        seed_auc.append(mean_weekly_roc_auc(test.y, XGBMargin(b)(x_test), test.week))
        log.info("xgb seed %d: test ROC-AUC %.4f", seed + s, seed_auc[-1])
    stab.append(
        seed_stability(xgb_seed_attr, stratum, k, model="xgb", source="tree_shap, training seeds")
    )
    stab = pd.concat(stab, ignore_index=True)
    summarise(stab, ["model", "source"]).to_csv(
        dirs["results"] / "e3_stability_local.csv", index=False
    )
    nam_member_global = [
        np.abs(a).mean(axis=0)
        for a in (
            additive_attribution(nam_full_member[j], nam_bg_member[j])
            for j in range(len(nam_full_member))
        )
    ]
    glob_stab = []
    for m, runs in (("xgb", xgb_seed_global), ("nam", nam_member_global)):
        g = global_agreement(pd.DataFrame(np.array(runs).T, index=features), k)
        glob_stab.append(g.assign(model=m))
    pd.concat(glob_stab, ignore_index=True).to_csv(
        dirs["results"] / "e3_stability_global.csv", index=False
    )
    weekly = pd.concat(
        [
            weekly_stability(shap_full, test.week, features, k).assign(model="xgb"),
            weekly_stability(nam_full, test.week, features, k).assign(model="nam"),
        ],
        ignore_index=True,
    )
    weekly.to_csv(dirs["results"] / "e3_stability_weekly.csv", index=False)
    t = lap("stability", t)

    # Effects: ALE of both models, TreeSHAP dependence and the NAM's shape function.
    ecfg = cfg["effects"]
    x_ale = x_test[rng.choice(len(x_test), min(ecfg["rows"], len(x_test)), replace=False)]
    top = list(table["nam:exact"].nlargest(ecfg["features"]).index)
    curves, eff = [], []
    for name in top:
        j = features.index(name)
        edges = ale_edges(x_ale[:, j], ecfg["bins"])
        if len(edges) < 2:
            continue
        ale = {m: ale_1d(f, x_ale, j, edges) for m, f in models.items()}
        n_rows = ale["nam"]["rows"].to_numpy(np.float64)
        weight = (n_rows + np.append(n_rows[1:], 0)) / 2
        probe = np.repeat(x_ale[:1], len(edges), axis=0)
        probe[:, j] = edges
        c = {
            "nam:ale": ale["nam"]["value"].to_numpy(),
            "xgb:ale": ale["xgb"]["value"].to_numpy(),
            "nam:shape": models["nam"].terms(probe)[:, j].astype(np.float64),
            "xgb:shap_dependence": binned_mean(x_test[:, j], shap_full[:, j], edges),
        }
        for cname, v in c.items():
            curves.append(
                pd.DataFrame(
                    {"feature": name, "curve": cname, "x": edges, "value": v, "weight": weight}
                )
            )
        for a, b in (
            ("nam:ale", "nam:shape"),
            ("xgb:ale", "xgb:shap_dependence"),
            ("xgb:ale", "nam:ale"),
            ("xgb:ale", "nam:shape"),
            ("xgb:shap_dependence", "nam:shape"),
        ):
            eff.append({"feature": name, "a": a, "b": b, **curve_agreement(c[a], c[b], weight)})
    pd.concat(curves, ignore_index=True).to_parquet(
        dirs["attributions"] / "e3_effect_curves.parquet", index=False
    )
    pd.DataFrame(eff).to_csv(dirs["results"] / "e3_effects.csv", index=False)
    lap("effects", t)

    record = {
        "exp_id": "e3_xai",
        "models": sources,
        "dataset": dataset,
        "code_commit": code_commit(),
        "seed": seed,
        "device": device,
        "versions": {
            "xgboost": xgb.__version__,
            "torch": torch.__version__,
            "shap": __import__("shap").__version__,
            "lime": _lime_version(),
        },
        "config": cfg,
        "n_instances": {s: int((stratum == s).sum()) for s in STRATA},
        "xgb_seed_roc_auc": seed_auc,
        "nam_members": len(nam_x_member),
        "runtime_s": {**runtimes, "total": round(time.perf_counter() - start, 1)},
    }
    path = dirs["results"] / "e3_xai.json"
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    return path


def _lime_version() -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("lime")
    except PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="E3: post hoc explanations of XGBoost and NAM.")
    parser.add_argument("--config", default="configs/e3.yaml")
    parser.add_argument("--panel", default="data/processed/panel_dwelling.parquet")
    parser.add_argument("--xgb", type=Path, required=True, help="<run>/ckpt/<exp_id>.ubj")
    parser.add_argument("--nam", type=Path, required=True, help="<run>/ckpt/<exp_id>/")
    parser.add_argument("--ebm-run", type=Path, help="run directory with the EBM importance")
    parser.add_argument("--out", type=Path, default=Path("experiments"))
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text())
    run(cfg, Path(args.panel), args.xgb, args.nam, args.out, args.device, args.ebm_run)


if __name__ == "__main__":
    main()
