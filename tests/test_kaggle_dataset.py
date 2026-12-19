from __future__ import annotations

import dataclasses
import json

import pytest

from crime_xai.config import load_data_config
from crime_xai.features.build import sha256sum
from crime_xai.kaggle_dataset import check_manifest, stage


def write_processed(tmp_path, version="abc1234"):
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "panel_dwelling.parquet").write_bytes(b"panel")
    (processed / "grid_200m.parquet").write_bytes(b"grid")
    entry = {
        "rows": 1234,
        "cells": 2,
        "positive_rate": {"train": 0.015, "val": 0.013, "test": 0.011},
        "sha256": sha256sum(processed / "panel_dwelling.parquet"),
        "code_version": version,
    }
    manifest = {"files": {"panel_dwelling.parquet": entry}}
    (processed / "manifest.json").write_text(json.dumps(manifest))
    return processed


def test_check_manifest_rejects_changed_file(tmp_path):
    processed = write_processed(tmp_path)
    (processed / "panel_dwelling.parquet").write_bytes(b"edited")
    with pytest.raises(ValueError, match="does not match"):
        check_manifest(processed)


def test_check_manifest_rejects_dirty_build_unless_allowed(tmp_path):
    processed = write_processed(tmp_path, version="abc1234-dirty")
    with pytest.raises(ValueError, match="uncommitted"):
        check_manifest(processed)
    assert check_manifest(processed, allow_dirty=True)["files"]


def test_stage_flattens_report_figures_and_writes_metadata(tmp_path):
    processed = write_processed(tmp_path)
    reports = tmp_path / "reports"
    (reports / "figures").mkdir(parents=True)
    (reports / "data_report.md").write_text("![a](figures/rate.png)\n")
    (reports / "figures" / "rate.png").write_bytes(b"png")
    cfg = load_data_config("configs/data.yaml")
    cfg = dataclasses.replace(cfg, paths=dataclasses.replace(cfg.paths, processed=processed))

    out = stage(cfg, tmp_path / "upload", reports)

    assert sorted(p.name for p in out.iterdir()) == [
        "data_report.md",
        "dataset-metadata.json",
        "grid_200m.parquet",
        "manifest.json",
        "panel_dwelling.parquet",
        "rate.png",
    ]
    assert (out / "data_report.md").read_text() == "![a](rate.png)\n"
    metadata = json.loads((out / "dataset-metadata.json").read_text())
    assert metadata["id"] == cfg.kaggle.dataset
    assert "| `panel_dwelling.parquet` | 1.234 | 2 | 1,50 / 1,30 / 1,10 | `abc1234` |" in (
        metadata["description"]
    )
