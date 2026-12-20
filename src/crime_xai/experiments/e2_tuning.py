from __future__ import annotations

import argparse
import copy
import logging
import time
from pathlib import Path

import optuna
import torch
import yaml

from crime_xai.experiments.e1_baseline import common_info, output_dirs
from crime_xai.experiments.e2_nam import run_model, train_config
from crime_xai.models import nam
from crime_xai.models.data import Split, load_splits

log = logging.getLogger(__name__)

MODELS = ("nam_exu", "nam_mlp")


def suggest(trial: optuna.Trial, space: dict) -> dict:
    out = {}
    for name, spec in space.items():
        if "choices" in spec:
            out[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            out[name] = trial.suggest_float(
                name, float(spec["low"]), float(spec["high"]), log=spec.get("log", False)
            )
    return out


def with_params(mcfg: dict, params: dict, train_keys: set[str]) -> dict:
    """Model config with the sampled values: training settings go under "train"."""
    out = copy.deepcopy(mcfg)
    out.setdefault("train", {})
    for k, v in params.items():
        (out["train"] if k in train_keys else out)[k] = v
    return out


def tune_model(
    splits: dict[str, Split], cfg: dict, name: str, device: str, storage: str
) -> optuna.Study:
    tcfg = cfg["nam"]["tuning"]
    mcfg = cfg["nam"]["models"][name]
    train, val = splits["train"], splits["val"]
    ncfg = cfg["nam"]
    scaler = nam.InputScaler.fit(train.x, ncfg["log_skew"], ncfg["clip_quantile"])
    dev = torch.device(device)
    x_train = torch.as_tensor(scaler.transform(train.x), device=dev)
    x_val = torch.as_tensor(scaler.transform(val.x), device=dev)
    y_train = torch.tensor(train.y, dtype=torch.float32, device=dev)
    train_keys = set(tcfg["space"]["train"])
    space = {**tcfg["space"]["train"], **tcfg["space"]["model"]}
    study = optuna.create_study(
        study_name=f"e2_{name}",
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=cfg["seed"]),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=tcfg["startup_trials"], n_warmup_steps=tcfg["warmup_epochs"]
        ),
    )

    def objective(trial: optuna.Trial) -> float:
        trial_cfg = with_params(mcfg, suggest(trial, space), train_keys)
        trial_cfg["train"].update(max_epochs=tcfg["max_epochs"], patience=tcfg["patience"])
        tc = train_config(cfg, trial_cfg, train.y)
        torch.manual_seed(cfg["seed"])
        model = nam.build(train.x.shape[1], trial_cfg).to(dev)

        def report(epoch: int, pr_auc: float) -> None:
            trial.report(pr_auc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        _, history = nam.fit_member(
            model, x_train, y_train, x_val, val.y, tc, cfg["seed"], on_epoch=report
        )
        trial.set_user_attr("epochs", len(history))
        return max(e["val_pr_auc"] for e in history)

    done = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    remaining = tcfg["n_trials"] - sum(t.state in done for t in study.trials)
    if remaining > 0:
        study.optimize(
            objective,
            n_trials=remaining,
            timeout=tcfg["timeout_hours"] * 3600,
            gc_after_trial=True,
        )
    return study


def run(cfg: dict, panel_path: Path, out_dir: Path, device: str, models: list[str]) -> list[Path]:
    splits = load_splits(panel_path)
    results, _, _ = output_dirs(out_dir)
    db = out_dir / "tuning" / "e2_tuning.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{db.resolve()}"
    common = common_info(splits, panel_path, cfg, device)
    tcfg = cfg["nam"]["tuning"]
    train_keys = set(tcfg["space"]["train"])
    written = []
    for name in models:
        start = time.perf_counter()
        study = tune_model(splits, cfg, name, device, storage)
        trials = study.trials_dataframe()
        trials.to_csv(results / f"e2_tuning_{name}.csv", index=False)
        final = copy.deepcopy(cfg)
        tuned = f"{name}_tuned"
        final["nam"]["models"][tuned] = with_params(
            cfg["nam"]["models"][name], study.best_params, train_keys
        )
        common_t = {
            **common,
            "tuning": {
                "trials": trials["state"].value_counts().to_dict(),
                "best_trial": study.best_trial.number,
                "best_val_pr_auc": study.best_value,
                "best_params": study.best_params,
                "search_runtime_s": round(time.perf_counter() - start, 1),
                "optuna": optuna.__version__,
            },
        }
        written.append(run_model(splits, final, tuned, device, out_dir, common_t, None))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="E2: Optuna tuning of the NAM ensembles.")
    parser.add_argument("--config", default="configs/e2.yaml")
    parser.add_argument("--panel", default="data/processed/panel_dwelling.parquet")
    parser.add_argument("--out", type=Path, default=Path("experiments"))
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--n-trials", type=int, help="override tuning.n_trials (smoke runs)")
    parser.add_argument("--max-epochs", type=int, help="override every max_epochs (smoke runs)")
    parser.add_argument("--members", type=int, help="override the ensemble size (smoke runs)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.n_trials is not None:
        cfg["nam"]["tuning"]["n_trials"] = args.n_trials
    if args.max_epochs:
        cfg["nam"]["tuning"]["max_epochs"] = args.max_epochs
        cfg["nam"]["train"]["max_epochs"] = args.max_epochs
    if args.members:
        cfg["nam"]["members"] = args.members
    run(cfg, Path(args.panel), args.out, args.device, args.models)


if __name__ == "__main__":
    main()
