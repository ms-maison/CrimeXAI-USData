"""Neural Additive Models (Agarwal et al. 2021) and NA2M, the variant with pairwise terms.

All feature nets of one kind are evaluated in a single batched pass: the weights of net i
are slice i of one tensor, so a forward pass is a few einsums instead of a loop over
features.
"""

from __future__ import annotations

import copy
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from crime_xai.models.logistic import skewed_columns

log = logging.getLogger(__name__)


@dataclass
class InputScaler:
    """log1p on skewed non-negative columns, then the train quantile range
    [q, 1 - q] mapped onto [-1, 1] and clipped there."""

    columns: list[str]
    logged: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    @classmethod
    def fit(cls, x: pd.DataFrame, log_skew: float, clip_quantile: float) -> InputScaler:
        logged = np.isin(x.columns, skewed_columns(x, log_skew))
        v = _log(x.to_numpy(np.float64), logged)
        lo, hi = np.quantile(v, [clip_quantile, 1 - clip_quantile], axis=0)
        flat = hi <= lo
        lo[flat], hi[flat] = v.min(axis=0)[flat], v.max(axis=0)[flat]
        hi = np.where(hi > lo, hi, lo + 1.0)
        return cls(list(x.columns), logged, lo, hi)

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        v = _log(x[self.columns].to_numpy(np.float64), self.logged)
        z = 2 * (v - self.lo) / (self.hi - self.lo) - 1
        return np.clip(z, -1, 1).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "columns": self.columns,
            "logged": self.logged.tolist(),
            "lo": self.lo.tolist(),
            "hi": self.hi.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> InputScaler:
        return cls(d["columns"], np.array(d["logged"]), np.array(d["lo"]), np.array(d["hi"]))


def _log(v: np.ndarray, logged: np.ndarray) -> np.ndarray:
    v = v.copy()
    v[:, logged] = np.log1p(np.maximum(v[:, logged], 0))
    return v


class BatchedLinear(nn.Module):
    """n independent linear layers: (B, n, d_in) -> (B, n, d_out)."""

    def __init__(self, n: int, d_in: int, d_out: int):
        super().__init__()
        bound = 1 / math.sqrt(d_in)
        self.weight = nn.Parameter(torch.empty(n, d_in, d_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n, d_out).uniform_(-bound, bound))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bni,nio->bno", h, self.weight) + self.bias


class BatchedExU(nn.Module):
    """n ExU layers on scalar inputs, h = min(max(exp(w) (x - c), 0), 1): (B, n, 1) -> (B, n, H).
    Initialisation as in the NAM paper: w ~ N(4, 0.5), c ~ N(0, 0.5)."""

    def __init__(self, n: int, units: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, units).normal_(4.0, 0.5))
        self.center = nn.Parameter(torch.empty(n, units).normal_(0.0, 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(torch.exp(self.weight) * (x - self.center), 0, 1)


class FeatureNets(nn.Module):
    """One small net per input group: (B, n, d_in) -> (B, n). kind "exu" (d_in = 1 only) is one
    ExU layer and a linear output; kind "mlp" is ReLU layers of the given widths."""

    def __init__(self, n: int, d_in: int, kind: str, hidden: list[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        if kind == "exu":
            if d_in != 1 or len(hidden) != 1:
                raise ValueError("exu nets take one input and have one hidden layer")
            layers += [BatchedExU(n, hidden[0]), nn.Dropout(dropout)]
        elif kind == "mlp":
            width = d_in
            for h in hidden:
                layers += [BatchedLinear(n, width, h), nn.ReLU(), nn.Dropout(dropout)]
                width = h
        else:
            raise ValueError(f"unknown feature net kind: {kind}")
        layers.append(BatchedLinear(n, hidden[-1], 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class NAM(nn.Module):
    """logit = bias + sum_i f_i(x_i) + sum_(i,j) f_ij(x_i, x_j). Without pairs this is a NAM,
    with pairs an NA2M; the pair nets are always MLPs."""

    def __init__(
        self,
        n_features: int,
        kind: str,
        hidden: list[int],
        dropout: float,
        feature_dropout: float,
        pairs: list[tuple[int, int]] = (),
        pair_hidden: list[int] = (),
    ):
        super().__init__()
        self.mains = FeatureNets(n_features, 1, kind, list(hidden), dropout)
        self.register_buffer("pairs", torch.tensor(list(pairs), dtype=torch.long).reshape(-1, 2))
        self.pair_nets = (
            FeatureNets(len(pairs), 2, "mlp", list(pair_hidden), dropout) if pairs else None
        )
        self.feature_dropout = nn.Dropout(feature_dropout)
        self.bias = nn.Parameter(torch.zeros(1))

    def terms(self, x: torch.Tensor) -> torch.Tensor:
        """Output of every term before feature dropout: (B, n_features + n_pairs)."""
        t = self.mains(x.unsqueeze(-1))
        if self.pair_nets is not None:
            t = torch.cat([t, self.pair_nets(x[:, self.pairs])], dim=1)
        return t

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.terms(x)
        return self.feature_dropout(t).sum(dim=1) + self.bias, t


@dataclass
class TrainConfig:
    lr: float
    weight_decay: float
    lr_decay: float
    output_penalty: float
    batch_size: int
    max_epochs: int
    patience: int
    pos_weight: float
    amp: bool


def build(n_features: int, cfg: dict, pairs: list[tuple[int, int]] = ()) -> NAM:
    return NAM(
        n_features,
        cfg["kind"],
        cfg["hidden"],
        cfg["dropout"],
        cfg["feature_dropout"],
        pairs,
        cfg.get("pair_hidden", ()),
    )


def fit_member(
    model: NAM,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: np.ndarray,
    tc: TrainConfig,
    seed: int,
    on_epoch: Callable[[int, float], None] | None = None,
) -> tuple[dict, list[dict]]:
    """Train one member; returns the state with the best val PR-AUC and the epoch history.
    x and y live on the training device; y_val stays on the CPU for scoring. on_epoch gets
    the epoch and its val PR-AUC, and may raise to stop training (Optuna pruning)."""
    device = x_train.device
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=tc.lr_decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(tc.pos_weight, device=device))
    amp = tc.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    best, best_state, history, stale = -1.0, None, [], 0
    n = len(y_train)
    for epoch in range(tc.max_epochs):
        start = time.perf_counter()
        model.train()
        order = torch.randperm(n, generator=gen, device=device)
        total = 0.0
        for i in range(0, n, tc.batch_size):
            idx = order[i : i + tc.batch_size]
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logit, t = model(x_train[idx])
                loss = loss_fn(logit.float(), y_train[idx])
                loss = loss + tc.output_penalty * t.float().pow(2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(idx)
        sched.step()
        val_logit = predict_logit(model, x_val, tc.batch_size, amp)
        pr_auc = float(average_precision_score(y_val, val_logit))
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / n,
                "val_pr_auc": pr_auc,
                "seconds": round(time.perf_counter() - start, 1),
            }
        )
        log.info("epoch %d: loss %.4f, val pr_auc %.4f", epoch, total / n, pr_auc)
        if on_epoch is not None:
            on_epoch(epoch, pr_auc)
        if pr_auc > best:
            best, best_state, stale = pr_auc, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= tc.patience:
                break
    return best_state, history


@torch.no_grad()
def predict_terms(model: NAM, x: torch.Tensor, batch_size: int, amp: bool = False) -> np.ndarray:
    model.eval()
    amp = amp and x.device.type == "cuda"
    out = []
    for i in range(0, len(x), batch_size):
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
            out.append(model.terms(x[i : i + batch_size]).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def predict_logit(model: NAM, x: torch.Tensor, batch_size: int, amp: bool = False) -> np.ndarray:
    return predict_terms(model, x, batch_size, amp).sum(axis=1) + model.bias.item()


def shape_grid(x: pd.DataFrame, n_points: int) -> pd.DataFrame:
    """Per feature, its distinct train values if there are at most n_points of them, else
    n_points quantiles; columns are padded with their last value to a common length."""
    cols = {}
    for c in x.columns:
        v = np.unique(x[c].to_numpy())
        if len(v) > n_points:
            v = np.unique(np.quantile(x[c].to_numpy(), np.linspace(0, 1, n_points)))
        cols[c] = v
    length = max(len(v) for v in cols.values())
    return pd.DataFrame({c: np.pad(v, (0, length - len(v)), mode="edge") for c, v in cols.items()})


def grid_index(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Index of the nearest point of a sorted grid."""
    return np.searchsorted((grid[1:] + grid[:-1]) / 2, values)


def purify_pair(
    values: np.ndarray, weights: np.ndarray, tol: float = 1e-10, max_iter: int = 200
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Purification of a pair term on a grid (Lengerich et al. 2020): the weighted row and
    column means are moved out until both are zero. Returns the pure interaction, the parts
    moved to the first and second main term (each with weighted mean zero) and the constant
    moved to the intercept; values = pure + row[:, None] + col[None, :] + constant."""
    w = weights / weights.sum()
    wr, wc = w.sum(1), w.sum(0)
    f = values.astype(np.float64).copy()
    row, col = np.zeros(len(wr)), np.zeros(len(wc))
    for _ in range(max_iter):
        mr = np.divide((w * f).sum(1), wr, out=np.zeros_like(wr), where=wr > 0)
        f -= mr[:, None]
        row += mr
        mc = np.divide((w * f).sum(0), wc, out=np.zeros_like(wc), where=wc > 0)
        f -= mc[None, :]
        col += mc
        if max(np.abs(mr).max(), np.abs(mc).max()) < tol:
            break
    cr, cc = float(wr @ row), float(wc @ col)
    return f, row - cr, col - cc, cr + cc
