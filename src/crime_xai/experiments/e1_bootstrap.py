from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from crime_xai.eval.bootstrap import paired_bootstrap, summarise
from crime_xai.experiments.e1_baseline import code_commit, dataset_info, source_result
from crime_xai.models.data import Split, load_splits

log = logging.getLogger(__name__)


def test_scores(test: Split, predictions: Path) -> np.ndarray:
    """Test probabilities of a saved prediction file, in the row order of the test split."""
    pred = pd.read_parquet(predictions)
    pred = pred.loc[pred["split"] == "test"].set_index(["cell_id", "week"])["prob"]
    keys = pd.MultiIndex.from_arrays([test.cell_id, test.week])
    if len(pred) != len(keys) or not keys.isin(pred.index).all():
        raise ValueError(f"{predictions} does not cover the test split row for row")
    return pred.reindex(keys).to_numpy(dtype=float)


def run(
    cfg: dict,
    panel_path: Path,
    predictions: list[Path],
    reference: str,
    out_dir: Path,
    name: str = "e1_bootstrap",
) -> Path:
    dataset = dataset_info(panel_path)
    test = load_splits(panel_path)["test"]
    sources, scores = [], {}
    for path in predictions:
        sources.append(source_result(path.parent.parent, path.stem, dataset["sha256"]))
        scores[path.stem] = test_scores(test, path)
    if reference not in scores:
        raise ValueError(f"reference {reference} is not among the predictions")

    bcfg = cfg["bootstrap"]
    inside = test.city_share >= cfg["city_share_min"]
    scopes = {
        "test": np.ones(len(test.y), dtype=bool),
        f"test_city_share>={cfg['city_share_min']}": inside,
    }
    tables = []
    for scope, mask in scopes.items():
        point, reps = paired_bootstrap(
            test.y[mask],
            {name: s[mask] for name, s in scores.items()},
            test.n_events[mask],
            test.week[mask],
            bcfg["n_boot"],
            cfg["seed"],
        )
        tables.append(summarise(point, reps, reference, bcfg["level"]).assign(scope=scope))
    table = pd.concat(tables, ignore_index=True)

    results = out_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    table.to_csv(results / f"{name}.csv", index=False)
    record = {
        "exp_id": name,
        "dataset": dataset,
        "code_commit": code_commit(),
        "seed": cfg["seed"],
        "bootstrap": {**bcfg, "unit": "test week", "reference": reference},
        "models": sources,
    }
    path = results / f"{name}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    main_scope = table.loc[table["scope"] == "test"]
    for row in main_scope.itertuples():
        log.info(
            "%-26s %-15s %.4f [%.4f, %.4f]  diff %+.4f [%+.4f, %+.4f]",
            row.model,
            row.metric,
            row.estimate,
            row.ci_low,
            row.ci_high,
            row.diff,
            row.diff_ci_low,
            row.diff_ci_high,
        )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="E1: paired bootstrap over test weeks.")
    parser.add_argument("--config", default="configs/e1.yaml")
    parser.add_argument("--panel", default="data/processed/panel_dwelling.parquet")
    parser.add_argument(
        "--predictions",
        nargs="+",
        type=Path,
        required=True,
        help="<run>/predictions/<exp_id>.parquet; <run>/results/<exp_id>.json must exist",
    )
    parser.add_argument("--reference", required=True, help="exp_id the others are compared to")
    parser.add_argument("--out", type=Path, default=Path("experiments"))
    parser.add_argument("--name", default="e1_bootstrap", help="stem of the output files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text())
    run(cfg, Path(args.panel), args.predictions, args.reference, args.out, args.name)


if __name__ == "__main__":
    main()
