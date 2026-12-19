from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crime_xai.config import DataConfig, load_data_config
from crime_xai.features import acs, poi, smart_location
from crime_xai.ingest import chicago_boundary, chicago_crime

log = logging.getLogger(__name__)

NOT_FEATURES = ("cell_id", "week", "week_start", "split", "n_events", "y", "city_share")
# Groups found by column prefix rather than listed.
PREFIX_GROUPS = {"Lịch sử crime": ("lag_", "ring"), "Sử dụng đất": ("lu_",)}
SPLIT_ORDER = ["train", "val", "test"]

INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
LINE = "#257de0"
EMPTY = "#efefef"
# Sequential blue, light to dark.
RAMP = ["#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]


def feature_groups(cfg: DataConfig) -> dict[str, list[str]]:
    return {
        "Thời gian, thời tiết": ["week_of_year", "holiday", "temp_c", "rh", "prcp_mm"],
        "Kinh tế–xã hội (ACS)": list(acs.FEATURES),
        "POI hạ tầng (OSM)": poi.feature_names(cfg.poi),
        "Cơ sở kinh doanh (giấy phép)": poi.feature_names(cfg.licenses),
        "Hình thái đô thị (SLD)": smart_location.feature_names(cfg),
    }


def group_features(columns: list[str], groups: dict[str, list[str]]) -> dict[str, list[str]]:
    """Assign every feature column to a group. Anything left over is reported under its own
    heading rather than dropped."""
    features = [c for c in columns if c not in NOT_FEATURES]
    out = {name: [c for c in features if c.startswith(p)] for name, p in PREFIX_GROUPS.items()}
    out |= {name: [c for c in members if c in features] for name, members in groups.items()}
    placed = {c for members in out.values() for c in members}
    rest = [c for c in features if c not in placed]
    if rest:
        out["Khác"] = rest
    return {name: members for name, members in out.items() if members}


def target_by_split(panel: pd.DataFrame) -> pd.DataFrame:
    g = panel.groupby("split")
    out = pd.DataFrame(
        {
            "Tuần": g["week"].nunique(),
            "Số vụ": g["n_events"].sum(),
            "Ô–tuần dương": g["y"].sum(),
            "Tỷ lệ dương (%)": g["y"].mean() * 100,
            "Ô–tuần ≥ 2 vụ": g["n_events"].apply(lambda s: int((s > 1).sum())),
        }
    )
    return out.reindex([s for s in SPLIT_ORDER if s in out.index])


def target_by_year(panel: pd.DataFrame) -> pd.DataFrame:
    year = panel["week_start"].dt.year.astype(str).rename("Năm")
    g = panel.groupby(year)
    return pd.DataFrame({"Số vụ": g["n_events"].sum(), "Tỷ lệ dương (%)": g["y"].mean() * 100})


def concentration(panel: pd.DataFrame, split: str, shares=(0.01, 0.05, 0.10, 0.20)) -> pd.Series:
    """Share of the split's events in the top fraction of cells ranked by their own count."""
    per_cell = panel.loc[panel["split"] == split].groupby("cell_id")["n_events"].sum()
    ranked = per_cell.sort_values(ascending=False).cumsum() / per_cell.sum()
    n = len(ranked)
    return pd.Series(
        {
            f"{share:.0%} ô nhiều vụ nhất": ranked.iloc[max(int(n * share), 1) - 1]
            for share in shares
        }
    )


def label_shares(
    by_year: pd.DataFrame, location_groups: dict[str, tuple[str, ...]]
) -> pd.DataFrame:
    """Per year, the share of all burglaries carrying each configured residential label."""
    rows = {}
    for group, labels in location_groups.items():
        for label in chicago_crime.normalize_label(pd.Series(labels, dtype=str)):
            values = by_year.loc[label] if label in by_year.index else 0.0
            rows[(group, label)] = values * 100
    out = pd.DataFrame(rows).T
    out.index.names = ["Nhóm", "Nhãn"]
    out.columns = [str(c) for c in out.columns]
    return out


def unmapped_residential(
    by_year: pd.DataFrame, location_groups: dict[str, tuple[str, ...]]
) -> pd.DataFrame:
    """Residential-looking labels that no location group uses, with their yearly share."""
    mapped = {
        label
        for labels in location_groups.values()
        for label in chicago_crime.normalize_label(pd.Series(labels, dtype=str))
    }
    looks = by_year.index.str.contains(
        "RESIDEN|APARTMENT|PORCH|YARD"
    ) & ~by_year.index.str.contains("NON")
    out = by_year.loc[looks & ~by_year.index.isin(mapped)] * 100
    out.columns = [str(c) for c in out.columns]
    return out.rename_axis("Nhãn")


def feature_summary(rows: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    x = rows[features].astype(float)
    return pd.DataFrame(
        {
            "Trung bình": x.mean(),
            "Độ lệch chuẩn": x.std(),
            "Min": x.min(),
            "Trung vị": x.median(),
            "P99": x.quantile(0.99),
            "Max": x.max(),
            "% bằng 0": (x == 0).mean() * 100,
        }
    ).rename_axis("Biến")


def correlated_pairs(rows: pd.DataFrame, features: list[str], threshold: float) -> pd.DataFrame:
    rho = rows[features].astype(float).corr(method="spearman")
    upper = rho.where(np.triu(np.ones(rho.shape, dtype=bool), k=1)).stack()
    strong = upper[upper.abs() >= threshold].sort_values(key=np.abs, ascending=False)
    out = strong.rename("Spearman ρ").reset_index()
    out.columns = ["Biến 1", "Biến 2", "Spearman ρ"]
    return out


def city_share_sensitivity(panel: pd.DataFrame, threshold: float) -> pd.DataFrame:
    side = np.where(panel["city_share"] >= threshold, f"≥ {threshold}", f"< {threshold}")
    g = panel.groupby([side, "split"])
    out = pd.DataFrame(
        {
            "Số ô": g["cell_id"].nunique(),
            "Số vụ": g["n_events"].sum(),
            "Tỷ lệ dương (%)": g["y"].mean() * 100,
        }
    ).unstack("split")
    out.index.name = "city_share"
    return out.reindex(columns=SPLIT_ORDER, level=1)


def markdown_table(frame: pd.DataFrame, digits: int = 2, index: bool = True) -> str:
    frame = frame.reset_index() if index else frame
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [" ".join(str(p) for p in c if p != "").strip() for c in frame.columns]

    def cell(value) -> str:
        if isinstance(value, bool | np.bool_):
            return "có" if value else "không"
        if isinstance(value, int | np.integer):
            return f"{value:,}".replace(",", ".")
        if isinstance(value, float | np.floating):
            if np.isnan(value):
                return ""
            if abs(value) >= 1000:
                return f"{round(value):,}".replace(",", ".")
            text = f"{value:,.{digits}f}"
            return text.replace(",", " ").replace(".", ",").replace(" ", ".")
        return str(value)

    head = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def style_axes(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_weekly_rate(panel: pd.DataFrame, path: Path) -> None:
    weekly = panel.groupby("week_start").agg(rate=("y", "mean"), split=("split", "first"))
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=150)
    ax.plot(weekly.index, weekly["rate"] * 100, color=LINE, linewidth=1.5)
    style_axes(ax)
    top = weekly["rate"].max() * 100 * 1.12
    ax.set_ylim(0, top)
    for split in SPLIT_ORDER:
        weeks = weekly.index[weekly["split"] == split]
        if len(weeks) == 0:
            continue
        if split != SPLIT_ORDER[0]:
            ax.axvline(weeks.min(), color=MUTED, linewidth=0.8, linestyle="--")
        middle = weeks.min() + (weeks.max() - weeks.min()) / 2
        ax.text(middle, top * 0.97, split, ha="center", va="top", fontsize=9, color=INK)
    ax.set_ylabel("Ô–tuần có ≥ 1 vụ (%)", fontsize=9, color=INK)
    n_cells = f"{panel['cell_id'].nunique():,}".replace(",", ".")
    ax.set_title(f"Tỷ lệ dương theo tuần, {n_cells} ô được giữ", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_event_map(
    cells: gpd.GeoDataFrame, boundary: gpd.GeoDataFrame, panel: pd.DataFrame, path: Path
) -> None:
    counts = panel.loc[panel["split"] == "train"].groupby("cell_id")["n_events"].sum()
    kept = cells.loc[cells["kept"]].merge(counts.rename("events"), on="cell_id", how="left")
    kept["events"] = kept["events"].fillna(0)
    edges = [1, 2, 4, 7, 11]
    labels = ["1", "2–3", "4–6", "7–10", f"≥ {edges[-1]}"]
    bins = np.digitize(kept["events"], edges)  # 0 = no events

    fig, ax = plt.subplots(figsize=(6.2, 7.4), dpi=150)
    boundary.boundary.plot(ax=ax, color=MUTED, linewidth=0.6)
    kept.loc[bins == 0].plot(ax=ax, color=EMPTY, linewidth=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=EMPTY, label="0")]
    for i, (colour, label) in enumerate(zip(RAMP, labels, strict=True), start=1):
        part = kept.loc[bins == i]
        if len(part):
            part.plot(ax=ax, color=colour, linewidth=0)
        handles.append(plt.Rectangle((0, 0), 1, 1, color=colour, label=label))
    ax.legend(
        handles=handles,
        title="Số vụ 2015–2017",
        loc="lower left",
        fontsize=8,
        title_fontsize=8,
        frameon=False,
    )
    ax.set_axis_off()
    ax.set_title("Số vụ trộm nhà ở mỗi ô 200 m trong tập train", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build_report(cfg: DataConfig, out_dir: Path, sample_rows: int = 200_000) -> Path:
    processed = cfg.paths.processed
    target = cfg.crime.target_name
    panel_file = f"panel_{target}.parquet"
    manifest = json.loads((processed / "manifest.json").read_text())["files"][panel_file]
    panel = pd.read_parquet(processed / panel_file)
    cells = gpd.read_parquet(processed / f"grid_{int(cfg.cell_size_m)}m.parquet")
    boundary = chicago_boundary.load_boundary(cfg).to_crs(cfg.crs)
    raw = pd.read_parquet(chicago_crime.raw_path(cfg))
    events = pd.read_parquet(chicago_crime.clean_path(cfg))
    by_year = pd.read_csv(chicago_crime.location_report_path(cfg), index_col=0)
    kept_ids = cells.loc[cells["kept"], "cell_id"]
    acs_table = pd.read_parquet(acs.features_path(cfg)).set_index("cell_id").loc[kept_ids]
    sld_table = pd.read_parquet(smart_location.features_path(cfg)).set_index("cell_id")
    sld_table = sld_table.loc[kept_ids]

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_weekly_rate(panel, fig_dir / "weekly_positive_rate.png")
    plot_event_map(cells, boundary, panel, fig_dir / "train_events_map.png")

    groups = group_features(list(panel.columns), feature_groups(cfg))
    features = [c for members in groups.values() for c in members]
    train = panel.loc[panel["split"] == "train"]
    sample = train.sample(min(sample_rows, len(train)), random_state=0)

    in_target = events["location_group"].isin(cfg.crime.target_groups)
    in_period = events["date"] >= pd.Timestamp(cfg.period.start)
    target_events = int((in_target & in_period).sum())
    in_panel = int(panel["n_events"].sum())
    labels = chicago_crime.normalize_label(raw["location_description"])
    target_labels = {
        label
        for group in cfg.crime.target_groups
        for label in chicago_crime.normalize_label(
            pd.Series(cfg.crime.location_groups[group], dtype=str)
        )
    }
    raw_target = raw.loc[labels.isin(target_labels)]
    no_coords = pd.to_numeric(raw_target["latitude"], errors="coerce").isna()

    imputed = {
        "median_income": int(acs_table["imputed_median_income"].sum()),
        **{
            name: int(sld_table[f"imputed_{name}"].sum())
            for name in smart_location.feature_names(cfg)
        },
    }
    missing = pd.DataFrame(
        {
            "Số lượng": [
                int(no_coords.sum()),
                target_events - in_panel,
                *imputed.values(),
                int(panel[features].isna().sum().sum()),
            ]
        },
        index=[
            "Vụ trộm nhà ở không có toạ độ (bị loại)",
            "Vụ 2015–2019 rơi vào ô bị loại hoặc ngoài lưới",
            *[f"Ô được giữ phải lấy `{name}` từ ô lân cận" for name in imputed],
            "Giá trị trống còn lại trong panel",
        ],
    )
    missing.index.name = "Mục"

    n_feat = len(features)
    unmapped = unmapped_residential(by_year, cfg.crime.location_groups)
    rate = target_by_split(panel)
    lines = [
        "# Báo cáo dữ liệu",
        "",
        f"Panel `{panel_file}`, phiên bản code `{manifest['code_version']}`, dựng lúc "
        f"{manifest['built_at']} (UTC). Sinh bằng `python -m crime_xai.reports.data_report`.",
        "",
        "## 1. Tổng quan",
        "",
        f"- Biến mục tiêu: có ít nhất một vụ trộm nhà ở (nhóm `{', '.join(cfg.crime.target_groups)}`) "
        "trong ô–tuần.",
        f"- Lưới {int(cfg.cell_size_m)} m ({cfg.crs}): giữ {manifest['cells']:,} / "
        f"{manifest['grid_cells']:,} ô có ít nhất "
        f"{cfg.landuse.min_residential_share:.0%} diện tích là đất ở.".replace(",", "."),
        f"- Tuần thứ Hai–Chủ nhật từ {manifest['weeks'][0]} đến {manifest['weeks'][1]}; "
        f"{manifest['rows']:,} dòng ô–tuần.".replace(",", "."),
        f"- {n_feat} biến đầu vào trong {len(groups)} nhóm, cộng `city_share` dùng cho phân tích "
        "độ nhạy.",
        "",
        markdown_table(
            pd.DataFrame(
                {"Số biến": [len(m) for m in groups.values()]}, index=pd.Index(groups, name="Nhóm")
            )
        ),
        "",
        "## 2. Biến mục tiêu",
        "",
        markdown_table(rate.rename_axis("Split")),
        "",
        markdown_table(target_by_year(panel)),
        "",
        "![Tỷ lệ dương theo tuần](figures/weekly_positive_rate.png)",
        "",
        "Tỷ lệ dương giảm dần qua các năm, nên ngưỡng chọn trên val có thể cần hiệu chỉnh lại "
        "khi áp dụng cho test. Hit rate và PAI ở top k% không phụ thuộc trực tiếp vào mức này.",
        "",
        "Mức tập trung không gian của các vụ trong train:",
        "",
        markdown_table(
            (concentration(panel, "train") * 100).rename("% số vụ").rename_axis("Nhóm ô").to_frame()
        ),
        "",
        "![Bản đồ số vụ trong train](figures/train_events_map.png)",
        "",
        "## 3. Độ nhất quán của `location_description`",
        "",
        "Tỷ lệ (%) trên toàn bộ vụ trộm của từng nhãn dùng để xác định nhóm địa điểm. Nhãn kiểu "
        "mới (dạng `RESIDENCE - ...`) đã xuất hiện lẻ tẻ trước 2020 và được gộp cùng nhãn kiểu cũ "
        "trong `configs/data.yaml`, nên định nghĩa mỗi nhóm không đổi giữa các năm.",
        "",
        markdown_table(label_shares(by_year, cfg.crime.location_groups)),
        "",
        "Nhãn có vẻ liên quan đến nhà ở nhưng không thuộc nhóm nào (%):",
        "",
        markdown_table(unmapped) if len(unmapped) else "Không có.",
        "",
        "## 4. Dữ liệu thiếu và cách xử lý",
        "",
        markdown_table(missing),
        "",
        "Build dừng nếu panel còn giá trị trống, nên mô hình không nhận NaN.",
        "",
        "## 5. Phân bố biến (train)",
        "",
        f"Tính trên {len(train):,} dòng ô–tuần của train.".replace(",", "."),
        "",
    ]
    for name, members in groups.items():
        lines += [f"### {name}", "", markdown_table(feature_summary(train, members)), ""]
    pairs = correlated_pairs(sample, features, threshold=0.8)
    lines += [
        "### Cặp biến tương quan mạnh",
        "",
        "Spearman |ρ| ≥ 0,8 trên mẫu ngẫu nhiên "
        + f"{len(sample):,}".replace(",", ".")
        + " dòng train. Các cặp `dist_` / `cnt_` cùng lớp tương quan âm là điều dự kiến.",
        "",
        markdown_table(pairs, index=False) if len(pairs) else "Không có cặp nào.",
        "",
        "## 6. Độ nhạy theo `city_share`",
        "",
        "Ô biên có phần lớn diện tích ngoài thành phố được giữ trong panel. Bảng so sánh hai "
        "nhóm để có thể đánh giá lại trên `city_share ≥ 0.5` mà không dựng lại dữ liệu.",
        "",
        markdown_table(city_share_sensitivity(panel, 0.5)),
        "",
        "## 7. Hạn chế đã biết",
        "",
        "- POI từ OSM và giấy phép kinh doanh là bản chụp ngày "
        f"{cfg.licenses.snapshot.isoformat()}, dùng chung cho mọi năm; ACS "
        f"{cfg.acs.year - 4}–{cfg.acs.year} và SLD v3 cũng là số liệu tĩnh.",
        "- Giấy phép kinh doanh chỉ có ở Chicago, nên `dist_*` của các lớp này có thể lớn hơn "
        "thực tế ở ô sát ranh giới.",
        "- Thời tiết lấy đúng tuần dự báo (`lag_weeks: 0`), tức giả định có dự báo thời tiết "
        "chính xác cho tuần tới.",
        "- Dữ liệu crime là số vụ được báo cáo; mức độ báo cáo có thể khác nhau giữa các khu vực.",
        "",
    ]
    out = out_dir / "data_report.md"
    out.write_text("\n".join(lines))
    log.info("report -> %s", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Data report for the processed panel.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    matplotlib.use("Agg")
    build_report(load_data_config(args.config), Path(args.out))


if __name__ == "__main__":
    main()
