from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from crime_xai.eval.metrics import mean_weekly_roc_auc
from crime_xai.experiments.e1_baseline import code_commit, dataset_info, source_result
from crime_xai.models.data import load_splits
from crime_xai.reports.xai_figures import plot_dependence, plot_importance, plot_shap_summary
from crime_xai.xai.importance import (
    gain_importance,
    iteration_range,
    permutation_importance,
    rank_agreement,
    tree_shap,
)

log = logging.getLogger(__name__)

METHODS = ["gain", "permutation", "mean_abs_shap"]


def importance_table(
    booster: xgb.Booster, x: pd.DataFrame, y: np.ndarray, week: np.ndarray, cfg: dict
) -> tuple[pd.DataFrame, np.ndarray]:
    """Gain, permutation and mean |SHAP| per feature, and the SHAP matrix of every row."""
    features = list(x.columns)
    table = gain_importance(booster, features)
    rounds = iteration_range(booster)

    def predict(a: np.ndarray) -> np.ndarray:
        return booster.inplace_predict(a, iteration_range=rounds, predict_type="margin")

    # Platt scaling is monotone, so the margin ranks cells exactly like the calibrated output.
    drops = permutation_importance(
        predict,
        x.to_numpy(dtype=np.float32, copy=True),
        lambda margin: mean_weekly_roc_auc(y, margin, week),
        cfg["xai"]["permutation_repeats"],
        cfg["seed"],
    )
    table["permutation"] = drops.mean(axis=1)
    table["permutation_std"] = drops.std(axis=1, ddof=1)

    shap = tree_shap(booster, x)
    margin = predict(x.to_numpy(dtype=np.float32))
    gap = float(np.max(np.abs(shap.sum(axis=1) - margin)))
    if gap > 1e-3:
        raise RuntimeError(f"SHAP values do not add up to the margin (max gap {gap:.2e})")
    table["mean_abs_shap"] = np.abs(shap[:, :-1]).mean(axis=0)
    for method in METHODS:
        table[f"rank_{method}"] = table[method].rank(ascending=False, method="min").astype(int)
    return table, shap


def run(cfg: dict, panel_path: Path, models: list[Path], out_dir: Path, device: str) -> list[Path]:
    dataset = dataset_info(panel_path)
    test = load_splits(panel_path)["test"]
    xcfg = cfg["xai"]
    dirs = {name: out_dir / name for name in ("results", "figures", "shap")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    written = []
    for model_path in models:
        exp_id = model_path.stem
        source = source_result(model_path.parent.parent, exp_id, dataset["sha256"])
        start = time.perf_counter()
        booster = xgb.Booster()
        booster.load_model(model_path)
        booster.set_param({"device": device})

        table, shap = importance_table(booster, test.x, test.y, test.week, cfg)
        shap_frame = pd.DataFrame(shap[:, :-1], columns=test.x.columns).astype(np.float32)
        pd.concat(
            [pd.DataFrame({"cell_id": test.cell_id, "week": test.week}), shap_frame], axis=1
        ).assign(bias=shap[:, -1].astype(np.float32)).to_parquet(
            dirs["shap"] / f"{exp_id}.parquet", index=False
        )
        table.sort_values("rank_mean_abs_shap").to_csv(dirs["results"] / f"e1_xai_{exp_id}.csv")

        rows = np.random.default_rng(cfg["seed"]).choice(
            len(test.y), min(xcfg["figure_rows"], len(test.y)), replace=False
        )
        top_shap = list(table["mean_abs_shap"].nlargest(xcfg["top_k"]).index)
        prefix = dirs["figures"] / f"e1_xai_{exp_id}"
        plot_importance(
            table,
            xcfg["top_k"],
            f"{exp_id}: độ quan trọng toàn cục trên test 2019",
            Path(f"{prefix}_importance.png"),
        )
        plot_shap_summary(
            shap_frame.iloc[rows],
            test.x.iloc[rows],
            top_shap,
            f"{exp_id}: SHAP của {xcfg['top_k']} biến đứng đầu",
            Path(f"{prefix}_shap.png"),
            cfg["seed"],
        )
        plot_dependence(
            shap_frame.iloc[rows],
            test.x.iloc[rows],
            top_shap[: xcfg["dependence_top"]],
            f"{exp_id}: SHAP theo giá trị biến",
            Path(f"{prefix}_dependence.png"),
        )

        agreement = rank_agreement(table[METHODS], xcfg["top_k"])
        record = {
            "exp_id": f"e1_xai_{exp_id}",
            "model": source,
            "dataset": dataset,
            "code_commit": code_commit(),
            "seed": cfg["seed"],
            "device": device,
            "xgboost": xgb.__version__,
            "config": xcfg,
            "n_test_rows": len(test.y),
            "best_iteration": booster.best_iteration,
            "permutation_metric": "roc_auc_weekly on the margin",
            "agreement": agreement.to_dict(orient="records"),
            "top": {m: list(table[m].nlargest(xcfg["top_k"]).index) for m in METHODS},
            "runtime_s": round(time.perf_counter() - start, 1),
        }
        path = dirs["results"] / f"e1_xai_{exp_id}.json"
        path.write_text(json.dumps(record, indent=2) + "\n")
        log.info("%s: top SHAP %s", exp_id, ", ".join(top_shap[:5]))
        for row in agreement.itertuples(index=False):
            log.info("%s: %s vs %s spearman %.2f", exp_id, row[0], row[1], row[2])
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="E1: gain, permutation and TreeSHAP importance.")
    parser.add_argument("--config", default="configs/e1.yaml")
    parser.add_argument("--panel", default="data/processed/panel_dwelling.parquet")
    parser.add_argument(
        "--models",
        nargs="+",
        type=Path,
        required=True,
        help="<run>/ckpt/<exp_id>.ubj; <run>/results/<exp_id>.json must exist",
    )
    parser.add_argument("--out", type=Path, default=Path("experiments"))
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    matplotlib.use("Agg")
    cfg = yaml.safe_load(Path(args.config).read_text())
    run(cfg, Path(args.panel), args.models, args.out, args.device)


if __name__ == "__main__":
    main()
