from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
import yaml

from crime_xai.eval.metrics import evaluate
from crime_xai.models.calibration import Platt
from crime_xai.models.data import Split, load_splits
from crime_xai.models.logistic import fit_logistic
from crime_xai.models.xgb import fit_xgb, predict_margin, undersample
from crime_xai.provenance import code_version, sha256sum

log = logging.getLogger(__name__)

MODELS = ("logistic", "xgb_undersample", "xgb_weighted")


def code_commit() -> str | None:
    """Commit of the installed package: from pip's record of a git install (Kaggle), else
    from the working tree."""
    try:
        info = json.loads(
            importlib.metadata.distribution("crime-xai").read_text("direct_url.json") or "{}"
        )
    except importlib.metadata.PackageNotFoundError:
        info = {}
    commit = info.get("vcs_info", {}).get("commit_id")
    return commit[:7] if commit else code_version()


def dataset_info(panel_path: Path) -> dict:
    info = {"file": panel_path.name, "sha256": sha256sum(panel_path)}
    manifest = panel_path.with_name("manifest.json")
    if manifest.exists():
        entry = json.loads(manifest.read_text())["files"].get(panel_path.name, {})
        info["built_from"] = entry.get("code_version")
        info["matches_manifest"] = entry.get("sha256") == info["sha256"]
    return info


def source_result(run_dir: Path, exp_id: str, panel_sha256: str) -> dict:
    """Provenance of an earlier run's model, read from <run_dir>/results/<exp_id>.json; refuses
    a model trained on a different panel."""
    record = json.loads((run_dir / "results" / f"{exp_id}.json").read_text())
    if record["dataset"]["sha256"] != panel_sha256:
        raise ValueError(
            f"{exp_id} was trained on panel {record['dataset']['sha256'][:12]}, "
            f"not {panel_sha256[:12]}"
        )
    return {
        "exp_id": exp_id,
        "code_commit": record["code_commit"],
        "device": record["device"],
        "panel_sha256": record["dataset"]["sha256"],
    }


def scores(splits: dict[str, Split], probs: dict[str, np.ndarray], city_share_min: float) -> dict:
    out = {}
    for name in ("val", "test"):
        s = splits[name]
        out[name] = evaluate(s.y, probs[name], s.n_events, s.week)
    test = splits["test"]
    inside = test.city_share >= city_share_min
    out[f"test_city_share>={city_share_min}"] = evaluate(
        test.y[inside], probs["test"][inside], test.n_events[inside], test.week[inside]
    )
    return out


def run_logistic(splits: dict[str, Split], cfg: dict, ckpt: Path) -> tuple[dict, dict]:
    train = splits["train"]
    model = fit_logistic(train.x, train.y, seed=cfg["seed"], **cfg["logistic"])
    joblib.dump(model, ckpt / "e1_logistic.joblib")
    probs = {name: model.predict_proba(splits[name].x)[:, 1] for name in ("val", "test")}
    return probs, {"n_train_rows": len(train.y)}


def branch_setup(
    y_train: np.ndarray, cfg: dict, branch: str, device: str
) -> tuple[np.ndarray, dict]:
    """Training rows and XGBoost params of one branch, before any tuned values."""
    xcfg = cfg["xgboost"]
    params = {**xcfg["params"], "device": device, "seed": cfg["seed"]}
    rows = np.arange(len(y_train))
    if branch == "undersample":
        ratio = xcfg["branches"]["undersample"]["negatives_per_positive"]
        rows = undersample(y_train, ratio, cfg["seed"])
    elif branch == "weighted":
        params["scale_pos_weight"] = float((y_train == 0).sum() / (y_train == 1).sum())
    else:
        raise ValueError(f"unknown branch: {branch}")
    return rows, params


def run_xgb(
    splits: dict[str, Split],
    cfg: dict,
    branch: str,
    device: str,
    ckpt: Path,
    tuned: dict | None = None,
    name: str | None = None,
) -> tuple[dict, dict]:
    xcfg = cfg["xgboost"]
    train, val = splits["train"], splits["val"]
    rows, params = branch_setup(train.y, cfg, branch, device)
    params.update(tuned or {})
    booster = fit_xgb(
        train.x.iloc[rows],
        train.y[rows],
        val.x,
        val.y,
        params,
        xcfg["num_boost_round"],
        xcfg["early_stopping_rounds"],
    )
    booster.save_model(ckpt / f"{name or f'e1_xgb_{branch}'}.ubj")
    margins = {name: predict_margin(booster, splits[name].x) for name in ("val", "test")}
    # Platt on val, as P1 calibrates after training; ranking metrics are unaffected.
    platt = Platt().fit(margins["val"], val.y)
    probs = {name: platt.predict(m) for name, m in margins.items()}
    raw = 1 / (1 + np.exp(-margins["test"]))
    extra = {
        "n_train_rows": len(rows),
        "best_iteration": booster.best_iteration,
        "params": params,
        "test_uncalibrated": {
            "brier": float(np.mean((raw - splits["test"].y) ** 2)),
            "mean_prob": float(raw.mean()),
        },
    }
    return probs, extra


def common_info(splits: dict[str, Split], panel_path: Path, cfg: dict, device: str) -> dict:
    return {
        "dataset": dataset_info(panel_path),
        "code_commit": code_commit(),
        "seed": cfg["seed"],
        "device": device,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "features": list(splits["train"].x.columns),
    }


def output_dirs(out_dir: Path) -> tuple[Path, Path, Path]:
    dirs = out_dir / "results", out_dir / "ckpt", out_dir / "predictions"
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def write_result(
    out_dir: Path,
    splits: dict[str, Split],
    exp_id: str,
    model: str,
    probs: dict[str, np.ndarray],
    record: dict,
    cfg: dict,
) -> Path:
    """Score the val/test predictions, save them and write results/<exp_id>.json."""
    metrics = scores(splits, probs, cfg["city_share_min"])
    pd.concat(
        pd.DataFrame(
            {
                "split": name,
                "cell_id": splits[name].cell_id,
                "week": splits[name].week,
                "prob": probs[name].astype(np.float32),
            }
        )
        for name in ("val", "test")
    ).to_parquet(out_dir / "predictions" / f"{exp_id}.parquet", index=False)
    result = {"exp_id": exp_id, "model": model, **record, "metrics": metrics}
    path = out_dir / "results" / f"{exp_id}.json"
    path.write_text(json.dumps(result, indent=2, default=float) + "\n")
    log.info(
        "%s: test roc_auc_weekly %.3f, pr_auc %.4f, hit_rate@5 %.3f",
        exp_id,
        metrics["test"]["roc_auc_weekly"],
        metrics["test"]["pr_auc"],
        metrics["test"]["hit_rate@5"],
    )
    return path


def run(cfg: dict, panel_path: Path, out_dir: Path, device: str, models: list[str]) -> list[Path]:
    splits = load_splits(panel_path)
    _, ckpt, _ = output_dirs(out_dir)
    common = common_info(splits, panel_path, cfg, device)
    written = []
    for model in models:
        start = time.perf_counter()
        if model == "logistic":
            probs, extra = run_logistic(splits, cfg, ckpt)
            config = {"logistic": cfg["logistic"]}
        else:
            branch = model.removeprefix("xgb_")
            probs, extra = run_xgb(splits, cfg, branch, device, ckpt)
            config = {"xgboost": cfg["xgboost"], "branch": branch}
        record = {
            "config": config,
            **common,
            **extra,
            "runtime_s": round(time.perf_counter() - start, 1),
        }
        written.append(write_result(out_dir, splits, f"e1_{model}", model, probs, record, cfg))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="E1: logistic baseline and XGBoost branches.")
    parser.add_argument("--config", default="configs/e1.yaml")
    parser.add_argument("--panel", default="data/processed/panel_dwelling.parquet")
    parser.add_argument("--out", default="experiments")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text())
    run(cfg, Path(args.panel), Path(args.out), args.device, args.models)


if __name__ == "__main__":
    main()
