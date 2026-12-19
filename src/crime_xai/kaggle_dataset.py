from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
from pathlib import Path

from requests import HTTPError

from crime_xai.config import DataConfig, load_data_config
from crime_xai.features.build import sha256sum

log = logging.getLogger(__name__)

REPO_URL = "https://github.com/ms-maison/CrimeXAI-USData"


def check_manifest(processed: Path, allow_dirty: bool = False) -> dict:
    """Refuse to publish files that do not match the manifest or were built from uncommitted
    code, since the Kaggle version is the only record of what the models were trained on."""
    manifest = json.loads((processed / "manifest.json").read_text())
    for name, entry in manifest["files"].items():
        if sha256sum(processed / name) != entry["sha256"]:
            raise ValueError(f"{name} does not match manifest.json; rerun crime_xai.features.build")
        version = entry.get("code_version")
        if not allow_dirty and (not version or version.endswith("-dirty")):
            raise ValueError(
                f"{name} was built from uncommitted code ({version}); commit and rebuild first"
            )
    return manifest


def description(cfg: DataConfig, manifest: dict) -> str:
    lines = [
        "Bảng ô × tuần dự báo trộm nhà ở Chicago 2015–2019, lưới "
        f"{int(cfg.cell_size_m)} m. Dựng bằng {REPO_URL}.",
        "",
        "| File | Dòng | Ô | Tỷ lệ dương train / val / test (%) | Commit |",
        "|---|---|---|---|---|",
    ]
    for name, entry in manifest["files"].items():
        rate = entry["positive_rate"]
        rates = " / ".join(
            f"{rate[s] * 100:.2f}".replace(".", ",") for s in ("train", "val", "test")
        )
        rows, cells = (f"{entry[k]:,}".replace(",", ".") for k in ("rows", "cells"))
        lines.append(f"| `{name}` | {rows} | {cells} | {rates} | `{entry['code_version']}` |")
    lines += [
        "",
        f"- `grid_{int(cfg.cell_size_m)}m.parquet`: lưới GeoParquet ({cfg.crs}), cột `kept` "
        "đánh dấu ô có trong panel.",
        "- `manifest.json`: kiểu cột, sha256 và commit đã dựng của từng panel.",
        "- `data_report.md`: báo cáo dữ liệu (tỷ lệ dương, dữ liệu thiếu, phân bố biến).",
        "",
        "Nguồn: Chicago Data Portal (crime, giấy phép kinh doanh, ranh giới), CMAP Land Use "
        "Inventory 2015, NOAA GSOD và GHCN-Daily, Census ACS 2015–2019, OpenStreetMap "
        "(© OpenStreetMap contributors, ODbL), EPA Smart Location Database v3.",
    ]
    return "\n".join(lines)


def stage(cfg: DataConfig, out: Path, report_dir: Path, allow_dirty: bool = False) -> Path:
    """Copy the files of one dataset version into `out` with its dataset-metadata.json.
    Subfolders are flattened because the Kaggle upload skips them."""
    processed = cfg.paths.processed
    manifest = check_manifest(processed, allow_dirty)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    names = [*manifest["files"], f"grid_{int(cfg.cell_size_m)}m.parquet", "manifest.json"]
    for name in names:
        shutil.copy2(processed / name, out / name)
    report = (report_dir / "data_report.md").read_text()
    out.joinpath("data_report.md").write_text(re.sub(r"\]\(figures/", "](", report))
    for figure in sorted((report_dir / "figures").glob("*.png")):
        shutil.copy2(figure, out / figure.name)
    metadata = {
        "title": cfg.kaggle.title,
        "id": cfg.kaggle.dataset,
        "licenses": [{"name": cfg.kaggle.license}],
        "description": description(cfg, manifest),
    }
    out.joinpath("dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    )
    return out


def upload(cfg: DataConfig, folder: Path, message: str | None) -> None:
    """Create the dataset (private) on first upload, otherwise add a version."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    try:
        api.dataset_status(cfg.kaggle.dataset)
    except HTTPError as err:
        # Kaggle answers 403, not 404, for a dataset that does not exist yet.
        if err.response is None or err.response.status_code not in (403, 404):
            raise
        log.info("creating private dataset %s", cfg.kaggle.dataset)
        api.dataset_create_new(str(folder), public=False, convert_to_csv=False)
        return
    if not message:
        raise ValueError(f"{cfg.kaggle.dataset} exists; pass --message for the version notes")
    log.info("new version of %s: %s", cfg.kaggle.dataset, message)
    api.dataset_create_version(str(folder), message, convert_to_csv=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage and upload the panel to Kaggle.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--out", default="data/kaggle_upload")
    parser.add_argument("--message", help="version notes, required after the first upload")
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_data_config(args.config)
    folder = stage(cfg, Path(args.out), Path(args.reports), args.allow_dirty)
    log.info("staged %s", sorted(p.name for p in folder.iterdir()))
    if not args.stage_only:
        upload(cfg, folder, args.message)


if __name__ == "__main__":
    main()
