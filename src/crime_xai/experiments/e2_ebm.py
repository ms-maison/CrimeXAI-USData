from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import interpret
import joblib
import numpy as np
import pandas as pd
import yaml
from interpret.glassbox import ExplainableBoostingClassifier

from crime_xai.experiments.e1_baseline import common_info, output_dirs, write_result
from crime_xai.models.data import load_splits

log = logging.getLogger(__name__)


def shape_tables(ebm: ExplainableBoostingClassifier) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score of every bin of the main terms (with the bagging bounds) and of the pair terms."""
    explanation = ebm.explain_global()
    mains, pairs = [], []
    for t, name in enumerate(ebm.term_names_):
        d = explanation.data(t)
        if len(ebm.term_features_[t]) == 1:
            edges = np.asarray(d["names"], dtype=float)
            mains.append(
                pd.DataFrame(
                    {
                        "term": name,
                        "lo": edges[:-1],
                        "hi": edges[1:],
                        "score": d["scores"],
                        "lower": d["lower_bounds"],
                        "upper": d["upper_bounds"],
                    }
                )
            )
        else:
            left = np.asarray(d["left_names"], dtype=float)
            right = np.asarray(d["right_names"], dtype=float)
            i, j = np.meshgrid(np.arange(len(left) - 1), np.arange(len(right) - 1), indexing="ij")
            pairs.append(
                pd.DataFrame(
                    {
                        "term": name,
                        "x1_lo": left[i.ravel()],
                        "x1_hi": left[i.ravel() + 1],
                        "x2_lo": right[j.ravel()],
                        "x2_hi": right[j.ravel() + 1],
                        "score": np.asarray(d["scores"]).ravel(),
                    }
                )
            )
    return pd.concat(mains, ignore_index=True), pd.concat(pairs, ignore_index=True)


def run(cfg: dict, panel_path: Path, out_dir: Path) -> Path:
    start = time.perf_counter()
    splits = load_splits(panel_path)
    results, ckpt, _ = output_dirs(out_dir)
    train = splits["train"]
    features = list(train.x.columns)
    ebm = ExplainableBoostingClassifier(
        feature_names=features, random_state=cfg["seed"], **cfg["ebm"]["params"]
    )
    ebm.fit(train.x, train.y)
    joblib.dump(ebm, ckpt / "e2_ebm.joblib")
    probs = {s: ebm.predict_proba(splits[s].x)[:, 1] for s in ("val", "test")}

    importance = (
        pd.DataFrame(
            {
                "term": ebm.term_names_,
                "order": [len(f) for f in ebm.term_features_],
                "mean_abs": ebm.term_importances(),
            }
        )
        .sort_values("mean_abs", ascending=False, ignore_index=True)
        .assign(rank=lambda d: np.arange(1, len(d) + 1))
    )
    importance.to_csv(results / "e2_ebm_importance.csv", index=False)
    pairs = [
        [features[i] for i in ebm.term_features_[ebm.term_names_.index(term)]]
        for term in importance.loc[importance["order"] == 2, "term"]
    ]
    mains, pair_shapes = shape_tables(ebm)
    shape_dir = out_dir / "shapes"
    shape_dir.mkdir(exist_ok=True)
    mains.to_parquet(shape_dir / "e2_ebm.parquet", index=False, compression="zstd")
    pair_shapes.to_parquet(shape_dir / "e2_ebm_pairs.parquet", index=False, compression="zstd")

    record = {
        "config": {"ebm": cfg["ebm"]},
        **common_info(splits, panel_path, cfg, "cpu"),
        "interpret": interpret.__version__,
        "intercept": float(np.ravel(ebm.intercept_)[0]),
        # Strongest first, by mean |score| on train.
        "pairs": pairs,
        "top_terms": importance["term"].head(20).tolist(),
        "runtime_s": round(time.perf_counter() - start, 1),
    }
    return write_result(out_dir, splits, "e2_ebm", "ebm", probs, record, cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="E2: Explainable Boosting Machine.")
    parser.add_argument("--config", default="configs/e2.yaml")
    parser.add_argument("--panel", default="data/processed/panel_dwelling.parquet")
    parser.add_argument("--out", type=Path, default=Path("experiments"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text())
    run(cfg, Path(args.panel), args.out)


if __name__ == "__main__":
    main()
