from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from crime_xai.experiments.e1_baseline import common_info, output_dirs, source_result, write_result
from crime_xai.models import nam
from crime_xai.models.calibration import Platt
from crime_xai.models.data import Split, load_splits

log = logging.getLogger(__name__)

MODELS = ("nam_exu", "nam_mlp", "na2m")


def train_config(cfg: dict, mcfg: dict, y_train: np.ndarray) -> nam.TrainConfig:
    """Training settings of the [nam.train] section, with the model's own overrides on top.
    pos_weight "auto" is (train negatives / positives) ** pos_weight_power."""
    tcfg = {**cfg["nam"]["train"], **mcfg.get("train", {})}
    power = tcfg.pop("pos_weight_power", 1.0)
    if tcfg["pos_weight"] == "auto":
        tcfg["pos_weight"] = float((y_train == 0).sum() / (y_train == 1).sum()) ** power
    return nam.TrainConfig(batch_size=mcfg["batch_size"], **tcfg)


def ebm_pairs(run_dir: Path, panel_sha256: str, features: list[str], n_pairs: int) -> list:
    """The n_pairs strongest EBM pairs, as feature indices; the EBM must share the panel."""
    source_result(run_dir, "e2_ebm", panel_sha256)
    record = json.loads((run_dir / "results" / "e2_ebm.json").read_text())
    pairs = record["pairs"][:n_pairs]
    if len(pairs) < n_pairs:
        raise ValueError(f"the EBM has {len(pairs)} pairs, {n_pairs} requested")
    return [(features.index(a), features.index(b)) for a, b in pairs]


def train_members(
    splits: dict[str, Split],
    cfg: dict,
    mcfg: dict,
    pairs: list,
    tensors: dict[str, torch.Tensor],
    tc: nam.TrainConfig,
    ckpt: Path,
) -> list[tuple[nam.NAM, list[dict]]]:
    """Fit or reload every member; a member whose checkpoint exists is not trained again."""
    device = tensors["train"].device
    y_train = torch.tensor(splits["train"].y, dtype=torch.float32, device=device)
    members = []
    for k in range(cfg["nam"]["members"]):
        seed = cfg["seed"] + k
        torch.manual_seed(seed)
        model = nam.build(len(splits["train"].x.columns), mcfg, pairs).to(device)
        path = ckpt / f"member_{k}.pt"
        if path.exists():
            saved = torch.load(path, map_location=device)
            log.info("member %d: loaded from %s", k, path)
        else:
            state, history = nam.fit_member(
                model, tensors["train"], y_train, tensors["val"], splits["val"].y, tc, seed
            )
            saved = {"state": state, "history": history}
            torch.save(saved, path)
        model.load_state_dict(saved["state"])
        members.append((model, saved["history"]))
    return members


class Purifier:
    """Purified NA2M terms. Each pair term is evaluated on a grid of pair_points train
    quantiles per axis, purified with the train joint frequencies of the grid cells as
    weights, and the parts moved out are added to the main terms. Row values are mapped to
    the nearest grid point, so the sum of the terms of a row is unchanged."""

    def __init__(self, members, scaler, x_train, x_centre, pairs, n_points):
        self.pairs, self.n_features = pairs, x_train.shape[1]
        small = nam.shape_grid(x_train, n_points)
        self.grids = [(small.iloc[:, i].unique(), small.iloc[:, j].unique()) for i, j in pairs]
        device = next(members[0].parameters()).device
        base = x_train.iloc[:1].to_numpy(np.float64)
        self.values, self.parts = [], []
        for p, ((i, j), (ga, gb)) in enumerate(zip(pairs, self.grids, strict=True)):
            a, b = np.meshgrid(ga, gb, indexing="ij")
            frame = pd.DataFrame(np.repeat(base, a.size, axis=0), columns=x_train.columns)
            frame.iloc[:, i], frame.iloc[:, j] = a.ravel(), b.ravel()
            z = torch.as_tensor(scaler.transform(frame), device=device)
            col = self.n_features + p
            vals = [nam.predict_terms(m, z, len(z))[:, col].reshape(a.shape) for m in members]
            w = np.zeros(a.shape)
            ia = nam.grid_index(x_centre.iloc[:, i].to_numpy(), ga)
            ib = nam.grid_index(x_centre.iloc[:, j].to_numpy(), gb)
            np.add.at(w, (ia, ib), 1.0)
            self.values.append((a, b))
            self.parts.append([nam.purify_pair(v, w) for v in vals])

    def apply(self, k: int, terms: np.ndarray, x: pd.DataFrame) -> np.ndarray:
        """Purified copy of member k's terms for the rows of x (original units)."""
        out = terms.copy()
        for p, ((i, j), (ga, gb)) in enumerate(zip(self.pairs, self.grids, strict=True)):
            _, row, col, const = self.parts[p][k]
            r = row[nam.grid_index(x.iloc[:, i].to_numpy(), ga)]
            c = col[nam.grid_index(x.iloc[:, j].to_numpy(), gb)]
            out[:, i] += r
            out[:, j] += c
            out[:, self.n_features + p] -= r + c + const
        return out


def shapes(
    members: list[nam.NAM],
    scaler: nam.InputScaler,
    x_train: pd.DataFrame,
    offsets: np.ndarray,
    pairs: list,
    scfg: dict,
    purifier: Purifier | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Centred (and, with pairs, purified) main and pair terms of each member on a grid in
    the original feature units."""
    features = list(x_train.columns)
    nf = len(features)
    grid = nam.shape_grid(x_train, scfg["points"])
    device = next(members[0].parameters()).device
    z = torch.as_tensor(scaler.transform(grid), device=device)
    rows = []
    for k, m in enumerate(members):
        terms = nam.predict_terms(m, z, len(z))
        if purifier is not None:
            terms = purifier.apply(k, terms, grid)
        values = terms[:, :nf] - offsets[k, :nf]
        for i, f in enumerate(features):
            x, first = np.unique(grid[f].to_numpy(), return_index=True)
            rows.append(pd.DataFrame({"term": f, "x": x, "member": k, "value": values[first, i]}))
    mains = pd.concat(rows, ignore_index=True)
    if purifier is None:
        return mains, None
    rows = []
    for p, (i, j) in enumerate(pairs):
        a, b = purifier.values[p]
        for k in range(len(members)):
            pure = purifier.parts[p][k][0]
            rows.append(
                pd.DataFrame(
                    {
                        "term": f"{features[i]} & {features[j]}",
                        "x1": a.ravel(),
                        "x2": b.ravel(),
                        "member": k,
                        "value": pure.ravel() - offsets[k, nf + p],
                    }
                )
            )
    return mains, pd.concat(rows, ignore_index=True)


def run_model(
    splits: dict[str, Split],
    cfg: dict,
    name: str,
    device: str,
    out_dir: Path,
    common: dict,
    pairs_run: Path | None,
) -> Path:
    start = time.perf_counter()
    ncfg, mcfg = cfg["nam"], cfg["nam"]["models"][name]
    train = splits["train"]
    features = list(train.x.columns)
    pairs = []
    if name == "na2m":
        if pairs_run is None:
            raise ValueError("na2m needs --pairs-from, the run directory of the EBM")
        pairs = ebm_pairs(pairs_run, common["dataset"]["sha256"], features, mcfg["n_pairs"])
    _, ckpt_root, _ = output_dirs(out_dir)
    ckpt = ckpt_root / f"e2_{name}"
    ckpt.mkdir(exist_ok=True)

    scaler = nam.InputScaler.fit(train.x, ncfg["log_skew"], ncfg["clip_quantile"])
    (ckpt / "scaler.json").write_text(json.dumps(scaler.to_dict()) + "\n")
    dev = torch.device(device)
    tensors = {
        s: torch.as_tensor(scaler.transform(splits[s].x), device=dev)
        for s in ("train", "val", "test")
    }
    tc = train_config(cfg, mcfg, train.y)
    fitted = train_members(splits, cfg, mcfg, pairs, tensors, tc, ckpt)
    models = [m for m, _ in fitted]

    rng = np.random.default_rng(cfg["seed"])
    n_centre = min(len(train.y), ncfg["shapes"]["centre_rows"])
    centre = np.sort(rng.choice(len(train.y), n_centre, replace=False))
    x_centre = train.x.iloc[centre]
    purifier = (
        Purifier(models, scaler, train.x, x_centre, pairs, ncfg["shapes"]["pair_points"])
        if pairs
        else None
    )

    def member_terms(k: int, s: str, x: pd.DataFrame, rows: torch.Tensor | None = None):
        t = tensors[s] if rows is None else tensors[s][rows]
        raw = nam.predict_terms(models[k], t, tc.batch_size, tc.amp)
        return raw, (purifier.apply(k, raw, x) if purifier is not None else raw)

    centre_t = torch.as_tensor(centre, device=dev)
    offsets = np.stack(
        [member_terms(k, "train", x_centre, centre_t)[1].mean(0) for k in range(len(models))]
    )
    logits, test_terms = {}, 0.0
    for s in ("val", "test"):
        member_logits = []
        for k, m in enumerate(models):
            raw, terms = member_terms(k, s, splits[s].x)
            member_logits.append(raw.sum(axis=1) + m.bias.item())
            if s == "test":
                test_terms = test_terms + (terms - offsets[k]) / len(models)
        logits[s] = np.mean(member_logits, axis=0)
    # The members are trained with pos_weight; Platt on val, as for XGBoost.
    platt = Platt().fit(logits["val"], splits["val"].y)
    probs = {s: platt.predict(v) for s, v in logits.items()}

    term_names = features + [f"{features[i]} & {features[j]}" for i, j in pairs]
    importance = (
        pd.DataFrame({"term": term_names, "mean_abs": np.abs(test_terms).mean(axis=0)})
        .sort_values("mean_abs", ascending=False, ignore_index=True)
        .assign(rank=lambda d: np.arange(1, len(d) + 1))
    )
    importance.to_csv(out_dir / "results" / f"e2_{name}_importance.csv", index=False)
    mains, pair_shapes = shapes(models, scaler, train.x, offsets, pairs, ncfg["shapes"], purifier)
    shape_dir = out_dir / "shapes"
    shape_dir.mkdir(exist_ok=True)
    mains.to_parquet(shape_dir / f"e2_{name}.parquet", index=False, compression="zstd")
    if pair_shapes is not None:
        pair_shapes.to_parquet(
            shape_dir / f"e2_{name}_pairs.parquet", index=False, compression="zstd"
        )

    record = {
        "config": {"nam": {k: v for k, v in ncfg.items() if k != "models"}, "model": mcfg},
        **common,
        "torch": torch.__version__,
        "pos_weight": tc.pos_weight,
        "pairs": [[features[i], features[j]] for i, j in pairs],
        # Importance and shapes of an NA2M are of its purified terms.
        "purified": bool(pairs),
        "members": [
            {
                "seed": cfg["seed"] + k,
                "epochs": len(h),
                "best_epoch": int(np.argmax([e["val_pr_auc"] for e in h])),
                "best_val_pr_auc": max(e["val_pr_auc"] for e in h),
            }
            for k, (_, h) in enumerate(fitted)
        ],
        "top_terms": importance["term"].head(20).tolist(),
        "runtime_s": round(time.perf_counter() - start, 1),
    }
    return write_result(out_dir, splits, f"e2_{name}", name, probs, record, cfg)


def run(
    cfg: dict,
    panel_path: Path,
    out_dir: Path,
    device: str,
    models: list[str],
    pairs_run: Path | None = None,
) -> list[Path]:
    splits = load_splits(panel_path)
    output_dirs(out_dir)
    common = common_info(splits, panel_path, cfg, device)
    return [run_model(splits, cfg, m, device, out_dir, common, pairs_run) for m in models]


def main() -> None:
    parser = argparse.ArgumentParser(description="E2: NAM (ExU, MLP) and NA2M ensembles.")
    parser.add_argument("--config", default="configs/e2.yaml")
    parser.add_argument("--panel", default="data/processed/panel_dwelling.parquet")
    parser.add_argument("--out", type=Path, default=Path("experiments"))
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument(
        "--pairs-from", type=Path, help="run directory with results/e2_ebm.json, for na2m"
    )
    parser.add_argument("--members", type=int, help="override the ensemble size (smoke runs)")
    parser.add_argument("--max-epochs", type=int, help="override max_epochs (smoke runs)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.members:
        cfg["nam"]["members"] = args.members
    if args.max_epochs:
        cfg["nam"]["train"]["max_epochs"] = args.max_epochs
    run(cfg, Path(args.panel), args.out, args.device, args.models, args.pairs_from)


if __name__ == "__main__":
    main()
