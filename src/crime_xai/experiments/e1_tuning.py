from __future__ import annotations

import argparse
import copy
import logging
import shutil
import time
from pathlib import Path

import optuna
import xgboost as xgb
import yaml

from crime_xai.experiments.e1_baseline import (
    branch_setup,
    common_info,
    output_dirs,
    run_xgb,
    write_result,
)
from crime_xai.models.data import Split, load_splits
from crime_xai.models.xgb import matrices, train_booster

log = logging.getLogger(__name__)

BRANCHES = ("undersample", "weighted")


def suggest(trial: optuna.Trial, space: dict) -> dict:
    """Integer bounds without log scale give an integer parameter, anything else a float."""
    out = {}
    for name, spec in space.items():
        low, high, log_scale = spec["low"], spec["high"], spec.get("log", False)
        if isinstance(low, int) and isinstance(high, int) and not log_scale:
            out[name] = trial.suggest_int(name, low, high)
        else:
            out[name] = trial.suggest_float(name, float(low), float(high), log=log_scale)
    return out


class PruneOnVal(xgb.callback.TrainingCallback):
    """Report val PR-AUC to Optuna every `every` rounds and stop trials the pruner rejects."""

    def __init__(self, trial: optuna.Trial, metric: str, every: int) -> None:
        self.trial, self.metric, self.every = trial, metric, every

    def after_iteration(self, model, epoch: int, evals_log: dict) -> bool:
        if epoch % self.every == 0:
            self.trial.report(evals_log["val"][self.metric][-1], epoch)
            if self.trial.should_prune():
                raise optuna.TrialPruned()
        return False


def finished(study: optuna.Study) -> int:
    done = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    return sum(t.state in done for t in study.trials)


def tune_branch(
    splits: dict[str, Split], cfg: dict, branch: str, device: str, storage: str
) -> optuna.Study:
    tcfg = cfg["tuning"]
    train, val = splits["train"], splits["val"]
    rows, base = branch_setup(train.y, cfg, branch, device)
    dtrain, dval = matrices(train.x.iloc[rows], train.y[rows], val.x, val.y)
    study = optuna.create_study(
        study_name=f"e1_xgb_{branch}",
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=cfg["seed"]),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=tcfg["startup_trials"], n_warmup_steps=tcfg["warmup_rounds"]
        ),
    )

    def objective(trial: optuna.Trial) -> float:
        params = {**base, **suggest(trial, tcfg["space"])}
        booster = train_booster(
            params,
            dtrain,
            dval,
            tcfg["num_boost_round"],
            tcfg["early_stopping_rounds"],
            [PruneOnVal(trial, base["eval_metric"], tcfg["report_every"])],
        )
        trial.set_user_attr("best_iteration", booster.best_iteration)
        return float(booster.best_score)

    remaining = tcfg["n_trials"] - finished(study)
    if remaining > 0:
        log.info(
            "%s: %d trials to run, %d already in the study", branch, remaining, finished(study)
        )
        study.optimize(
            objective,
            n_trials=remaining,
            timeout=tcfg["timeout_hours"] * 3600,
            catch=(xgb.core.XGBoostError,),
            gc_after_trial=True,
        )
    return study


def run(
    cfg: dict,
    panel_path: Path,
    out_dir: Path,
    device: str,
    branches: list[str],
    resume_from: Path | None = None,
) -> list[Path]:
    splits = load_splits(panel_path)
    output_dirs(out_dir)
    db = out_dir / "tuning" / "e1_tuning.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    if resume_from and resume_from.resolve() != db.resolve():
        shutil.copy2(resume_from, db)
    storage = f"sqlite:///{db.resolve()}"
    common = common_info(splits, panel_path, cfg, device)
    final_cfg = copy.deepcopy(cfg)
    final_cfg["xgboost"]["num_boost_round"] = cfg["tuning"]["num_boost_round"]
    final_cfg["xgboost"]["early_stopping_rounds"] = cfg["tuning"]["early_stopping_rounds"]

    written = []
    for branch in branches:
        start = time.perf_counter()
        study = tune_branch(splits, cfg, branch, device, storage)
        trials = study.trials_dataframe()
        trials.to_csv(out_dir / "results" / f"e1_tuning_{branch}.csv", index=False)
        exp_id = f"e1_xgb_{branch}_tuned"
        probs, extra = run_xgb(
            splits, final_cfg, branch, device, out_dir / "ckpt", study.best_params, exp_id
        )
        states = trials["state"].value_counts().to_dict()
        record = {
            "config": {"xgboost": cfg["xgboost"], "tuning": cfg["tuning"], "branch": branch},
            **common,
            "tuning": {
                "trials": states,
                "best_trial": study.best_trial.number,
                "best_val_pr_auc": study.best_value,
                "best_params": study.best_params,
                "optuna": optuna.__version__,
            },
            **extra,
            "runtime_s": round(time.perf_counter() - start, 1),
        }
        written.append(write_result(out_dir, splits, exp_id, f"xgb_{branch}", probs, record, cfg))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="E1: Optuna tuning of the XGBoost branches.")
    parser.add_argument("--config", default="configs/e1.yaml")
    parser.add_argument("--panel", default="data/processed/panel_dwelling.parquet")
    parser.add_argument("--out", default="experiments")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--branches", nargs="+", default=list(BRANCHES), choices=BRANCHES)
    parser.add_argument("--resume-from", type=Path, help="earlier e1_tuning.db to continue")
    parser.add_argument("--n-trials", type=int, help="override tuning.n_trials (smoke runs)")
    parser.add_argument("--max-rounds", type=int, help="override tuning.num_boost_round")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.n_trials is not None:
        cfg["tuning"]["n_trials"] = args.n_trials
    if args.max_rounds is not None:
        cfg["tuning"]["num_boost_round"] = args.max_rounds
    run(cfg, Path(args.panel), Path(args.out), args.device, args.branches, args.resume_from)


if __name__ == "__main__":
    main()
