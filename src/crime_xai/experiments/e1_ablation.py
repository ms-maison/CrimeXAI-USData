from __future__ import annotations

import argparse
import copy
import dataclasses
import fnmatch
import json
import logging
import time
from pathlib import Path

import pandas as pd
import yaml

from crime_xai.experiments.e1_baseline import (
    common_info,
    output_dirs,
    run_xgb,
    source_result,
    write_result,
)
from crime_xai.models.data import Split, load_splits

log = logging.getLogger(__name__)

HISTORY_MEAN = "hist_mean"


def assign_groups(features: list[str], patterns: dict[str, list[str]]) -> dict[str, list[str]]:
    """Features of each group; every feature must match the patterns of exactly one group."""
    groups = {
        name: [f for f in features if any(fnmatch.fnmatchcase(f, p) for p in pats)]
        for name, pats in patterns.items()
    }
    counts = pd.Series([f for members in groups.values() for f in members]).value_counts()
    unplaced = [f for f in features if f not in counts.index]
    twice = list(counts.index[counts > 1])
    if unplaced or twice:
        raise ValueError(f"features without a group: {unplaced}; in several groups: {twice}")
    return groups


def variants(
    features: list[str], groups: dict[str, list[str]], history_group: str
) -> dict[str, list[str]]:
    """Feature lists to fit: all features, each group left out, the history group alone, and
    the full and history-only sets with HISTORY_MEAN added."""
    out = {"full": features, f"full_{HISTORY_MEAN}": [*features, HISTORY_MEAN]}
    for name, members in groups.items():
        out[f"no_{name}"] = [f for f in features if f not in members]
    only = groups[history_group]
    out[f"only_{history_group}"] = only
    out[f"only_{history_group}_{HISTORY_MEAN}"] = [*only, HISTORY_MEAN]
    return out


def select(splits: dict[str, Split], columns: list[str]) -> dict[str, Split]:
    return {name: dataclasses.replace(s, x=s.x[columns]) for name, s in splits.items()}


def run(cfg: dict, panel_path: Path, tuned: Path, out_dir: Path, device: str) -> Path:
    acfg = cfg["ablation"]
    splits = load_splits(panel_path, history_mean=True)
    common = common_info(splits, panel_path, cfg, device)
    source = source_result(tuned.parent.parent, tuned.stem, common["dataset"]["sha256"])
    best_params = json.loads(tuned.read_text())["tuning"]["best_params"]
    features = [c for c in splits["train"].x.columns if c != HISTORY_MEAN]
    groups = assign_groups(features, acfg["groups"])

    fit_cfg = copy.deepcopy(cfg)
    fit_cfg["xgboost"]["num_boost_round"] = cfg["tuning"]["num_boost_round"]
    fit_cfg["xgboost"]["early_stopping_rounds"] = cfg["tuning"]["early_stopping_rounds"]
    _, ckpt, _ = output_dirs(out_dir)
    rows = []
    for variant, columns in variants(features, groups, acfg["history_group"]).items():
        start = time.perf_counter()
        exp_id = f"e1_ablation_{variant}"
        subset = select(splits, columns)
        probs, extra = run_xgb(subset, fit_cfg, acfg["branch"], device, ckpt, best_params, exp_id)
        record = {
            "config": {"ablation": acfg, "variant": variant},
            **common,
            "features": columns,
            "tuned_from": source,
            **extra,
            "runtime_s": round(time.perf_counter() - start, 1),
        }
        path = write_result(out_dir, subset, exp_id, f"xgb_{acfg['branch']}", probs, record, cfg)
        test = json.loads(path.read_text())["metrics"]["test"]
        rows.append({"variant": variant, "n_features": len(columns), **test})

    table = pd.DataFrame(rows).set_index("variant")
    path = out_dir / "results" / "e1_ablation.csv"
    table.to_csv(path)
    log.info(
        "test metrics by variant:\n%s",
        table[["n_features", "roc_auc_weekly", "pr_auc", "hit_rate@5", "hit_rate@20"]].round(4),
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="E1: feature-group ablation and hist_mean.")
    parser.add_argument("--config", default="configs/e1.yaml")
    parser.add_argument("--panel", default="data/processed/panel_dwelling.parquet")
    parser.add_argument(
        "--tuned",
        type=Path,
        default=Path("experiments/kaggle/e1_tuning_wide/results/e1_xgb_weighted_tuned.json"),
        help="result of a tuning run whose best parameters every variant uses",
    )
    parser.add_argument("--out", type=Path, default=Path("experiments"))
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text())
    run(cfg, Path(args.panel), args.tuned, args.out, args.device)


if __name__ == "__main__":
    main()
