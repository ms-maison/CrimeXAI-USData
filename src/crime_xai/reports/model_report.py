"""Report of E1 and E2 for the advisor, built from the committed Kaggle results only."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crime_xai.reports.style import INK, MUTED, style_axes

log = logging.getLogger(__name__)

LABELS = {
    "e1_logistic": "LR",
    "e1_xgb_undersample_tuned": "XGBoost undersample + Platt",
    "e1_xgb_weighted_tuned": "XGBoost scale_pos_weight",
    "e2_ebm": "EBM",
    "e2_nam_exu": "NAM-ExU",
    "e2_nam_exu_tuned": "NAM-ExU, tinh chỉnh",
    "e2_nam_mlp": "NAM-MLP",
    "e2_nam_mlp_tuned": "NAM-MLP, tinh chỉnh",
    "e2_na2m": "NA2M",
}
REFERENCE = "e1_xgb_weighted_tuned"
# Reported in P1 for Ghent (mean weekly ROC-AUC; hit rates at 5/10/15/20% of the area).
P1 = {
    "roc_auc_weekly": 0.78,
    "hit_rate@5": 0.21,
    "hit_rate@10": 0.36,
    "hit_rate@15": 0.49,
    "hit_rate@20": 0.58,
}
ABLATION = {
    "full": "Đủ 55 biến",
    "full_hist_mean": "Đủ biến + hist_mean",
    "no_crime_history": "Bỏ lịch sử crime",
    "no_land_use": "Bỏ sử dụng đất",
    "no_time_weather": "Bỏ thời gian, thời tiết",
    "no_acs": "Bỏ ACS",
    "no_poi_osm": "Bỏ POI OSM",
    "no_licenses": "Bỏ giấy phép KD",
    "no_urban_form": "Bỏ hình thái đô thị",
    "only_crime_history": "Chỉ lịch sử crime",
    "only_crime_history_hist_mean": "Chỉ lịch sử crime + hist_mean",
}
# Categorical slots 1-3 of the report palette, in fixed order.
SERIES = {"NAM-MLP": "#257de0", "EBM": "#f47230", "NA2M": "#00b894"}


def load_results(runs: list[Path]) -> dict[str, dict]:
    """results/<exp_id>.json of every run; a later run replaces an earlier one's exp_id."""
    out = {}
    for run in runs:
        for p in sorted((run / "results").glob("e*.json")):
            r = json.loads(p.read_text())
            if "metrics" in r and r["exp_id"] in LABELS:
                out[r["exp_id"]] = r | {"run": str(run)}
    return out


def latest(runs: list[Path], relative: str) -> Path | None:
    found = [run / relative for run in runs if (run / relative).exists()]
    return found[-1] if found else None


def num(x: float, digits: int) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def pct(x: float) -> str:
    return num(100 * x, 1)


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def performance_table(results: dict, boot: pd.DataFrame | None) -> str:
    rows = []
    for exp_id in LABELS:
        if exp_id not in results:
            continue
        m = results[exp_id]["metrics"]["test"]
        auc = num(m["roc_auc_weekly"], 3)
        if boot is not None:
            b = boot[(boot["model"] == exp_id) & (boot["metric"] == "roc_auc_weekly")]
            if len(b):
                b = b.iloc[0]
                auc += f" [{num(b.ci_low, 3)}; {num(b.ci_high, 3)}]"
        rows.append(
            [LABELS[exp_id], auc, num(m["pr_auc"], 4)]
            + [pct(m[f"hit_rate@{k}"]) for k in (5, 10, 15, 20)]
            + [num(m["pai@20"], 2), num(m["brier"], 4), num(m["ece"], 4)]
        )
    rows.append(
        ["P1 (Ghent, số trong bài)", num(P1["roc_auc_weekly"], 2), "–"]
        + [num(100 * P1[f"hit_rate@{k}"], 0) for k in (5, 10, 15, 20)]
        + ["–"] * 3
    )
    header = [
        "Mô hình",
        "ROC-AUC tuần [KTC 95%]",
        "PR-AUC",
        "HR@5",
        "HR@10",
        "HR@15",
        "HR@20",
        "PAI@20",
        "Brier",
        "ECE",
    ]
    return table(header, rows)


def diff_table(boot: pd.DataFrame, metrics: list[str]) -> str:
    rows = []
    for exp_id in LABELS:
        if exp_id == REFERENCE or exp_id not in set(boot["model"]):
            continue
        row = [LABELS[exp_id]]
        for metric in metrics:
            b = boot[(boot["model"] == exp_id) & (boot["metric"] == metric)].iloc[0]
            scale, digits = (
                (100, 1) if metric.startswith("hit") else (1, 4 if metric == "pr_auc" else 3)
            )
            cell = (
                f"{num(scale * b['diff'], digits)} [{num(scale * b.diff_ci_low, digits)}; "
                f"{num(scale * b.diff_ci_high, digits)}]"
            )
            if b.diff_ci_low > 0 or b.diff_ci_high < 0:
                cell = f"**{cell}**"
            row.append(cell)
        rows.append(row)
    names = {
        "roc_auc_weekly": "ROC-AUC tuần",
        "pr_auc": "PR-AUC",
        "hit_rate@10": "HR@10 (điểm %)",
        "hit_rate@20": "HR@20 (điểm %)",
    }
    return table(["Mô hình"] + [names[m] for m in metrics], rows)


def plot_diffs(boot: pd.DataFrame, path: Path) -> None:
    b = boot[(boot["metric"] == "roc_auc_weekly") & (boot["model"] != REFERENCE)]
    b = (
        b[b["model"].isin(LABELS)]
        .set_index("model")
        .reindex([m for m in LABELS if m in set(b["model"])])
    )
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(b) + 1.0), dpi=150)
    y = np.arange(len(b))[::-1]
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.hlines(y, b["diff_ci_low"], b["diff_ci_high"], color=SERIES["NAM-MLP"], linewidth=2)
    ax.plot(
        b["diff"],
        y,
        "o",
        color=SERIES["NAM-MLP"],
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=1.5,
    )
    ax.set_yticks(y, [LABELS[m] for m in b.index], color=INK, fontsize=9)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 3).replace("-", "\u2212"))
    )
    ax.set_xlabel("Chênh lệch ROC-AUC tuần so với mốc E1", color=MUTED, fontsize=9)
    style_axes(ax, grid_axis="x")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def nam_curve(shapes: pd.DataFrame, term: str) -> pd.DataFrame:
    d = shapes[shapes["term"] == term].pivot_table(index="x", columns="member", values="value")
    return pd.DataFrame({"mean": d.mean(axis=1), "sd": d.std(axis=1)})


def plot_shapes(
    terms: list[str],
    nam: pd.DataFrame,
    ebm: pd.DataFrame,
    na2m: pd.DataFrame | None,
    path: Path,
    nam_label: str = "NAM-MLP",
) -> None:
    cols = 3
    rows = int(np.ceil(len(terms) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(9.6, 2.7 * rows), dpi=150, squeeze=False)
    for ax, term in zip(axes.ravel(), terms, strict=False):
        # Every curve is centred on its mean over the NAM grid (train quantiles), so the
        # three are on one level and differ only in shape.
        c = nam_curve(nam, term)
        x = c.index.to_numpy()
        e = ebm[ebm["term"] == term].sort_values("lo")
        e = e[(e["hi"] > x.min()) & (e["lo"] < x.max())]
        at = e["score"].to_numpy()[np.clip(np.searchsorted(e["hi"].to_numpy(), x), 0, len(e) - 1)]
        ax.step(
            e["lo"].clip(x.min(), x.max()),
            e["score"] - at.mean(),
            where="post",
            color=SERIES["EBM"],
            linewidth=1.6,
            label="EBM",
        )
        mean = c["mean"] - c["mean"].mean()
        ax.fill_between(
            x, mean - c["sd"], mean + c["sd"], color=SERIES["NAM-MLP"], alpha=0.2, linewidth=0
        )
        ax.plot(x, mean, color=SERIES["NAM-MLP"], linewidth=2, label=nam_label)
        if na2m is not None:
            c2 = nam_curve(na2m, term)["mean"]
            ax.plot(
                c2.index,
                c2 - c2.mean(),
                color=SERIES["NA2M"],
                linewidth=1.6,
                linestyle="--",
                label="NA2M (purify)",
            )
        ax.set_title(term, fontsize=10, color=INK, loc="left")
        style_axes(ax)
    for ax in axes.ravel()[len(terms) :]:
        ax.axis("off")
    axes[0, 0].set_ylabel("Đóng góp vào logit", color=MUTED, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def ranking_table(results: dict, runs: list[Path], k: int = 10) -> str:
    cols = {}
    xai = latest(runs, "results/e1_xai_e1_xgb_weighted_tuned.json")
    if xai:
        cols["XGBoost (SHAP)"] = json.loads(xai.read_text())["top"]["mean_abs_shap"]
    for exp_id in ("e2_ebm", "e2_nam_mlp_tuned", "e2_nam_mlp", "e2_na2m"):
        if exp_id in results:
            cols[LABELS[exp_id]] = results[exp_id]["top_terms"]
    rows = [
        [str(i + 1)] + [f"`{c[i]}`" if i < len(c) else "" for c in cols.values()] for i in range(k)
    ]
    return table(["Hạng", *cols], rows)


def build_report(runs: list[Path], ablation_run: Path | None, out_dir: Path) -> Path:
    results = load_results(runs)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    boot_path = latest(runs, "results/e2_bootstrap.csv")
    boot = pd.read_csv(boot_path) if boot_path else None
    test_boot = boot[boot["scope"] == "test"] if boot is not None else None

    sources = sorted(
        {(r["exp_id"], r["code_commit"], r["dataset"]["sha256"][:8]) for r in results.values()}
    )
    panels = {s[2] for s in sources}
    lines = [
        "# Báo cáo E1–E2: XGBoost và các mô hình glass-box",
        "",
        "Sinh bằng `python -m crime_xai.reports.model_report` từ kết quả Kaggle đã commit "
        f"({', '.join(f'`{r}`' for r in runs)}). Mọi mô hình train trên cùng panel "
        f"(sha256 `{', '.join(sorted(panels))}`), chia train 2015–2017, val 2018, test 2019.",
        "",
        "## 1. Hiệu năng trên test 2019",
        "",
        "ROC-AUC tuần là trung bình ROC-AUC của từng tuần; HR@k là tỷ lệ số vụ rơi vào k% ô có "
        "điểm cao nhất của tuần (%), PAI@20 là HR@20 chia cho 20%. KTC 95% từ bootstrap ghép "
        "cặp theo tuần test (cùng một bộ tuần cho mọi mô hình).",
        "",
        performance_table(results, test_boot),
        "",
    ]
    if test_boot is not None:
        plot_diffs(test_boot, fig_dir / "e2_roc_auc_diff.png")
        lines += [
            f"Chênh lệch so với {LABELS[REFERENCE]} (mốc E1), KTC 95%; in đậm khi khoảng không "
            "chứa 0:",
            "",
            diff_table(test_boot, ["roc_auc_weekly", "pr_auc", "hit_rate@10", "hit_rate@20"]),
            "",
            "![Chênh lệch ROC-AUC tuần](figures/e2_roc_auc_diff.png)",
            "",
        ]
    lines += [
        "## 2. So với P1",
        "",
        "Khoảng cách với P1 (ROC-AUC 0,78) không nên đọc là chênh lệch về mô hình: P1 dùng dữ "
        "liệu Ghent của cảnh sát, toạ độ chính xác, 1.859 ô; dữ liệu Chicago chỉ định vị ở "
        "mức block, 10.470 ô, và bộ biến chỉ có 35/76 biến tương đương với P1 (xem "
        "`reports/p1_feature_mapping.md`). Bốn mô hình khác hẳn nhau cùng dừng ở khoảng 0,73, "
        "nên giới hạn nằm ở dữ liệu và bộ biến hơn là ở loại mô hình.",
        "",
    ]
    if ablation_run and (ablation_run / "results" / "e1_ablation.csv").exists():
        abl = pd.read_csv(ablation_run / "results" / "e1_ablation.csv").set_index("variant")
        ab = pd.read_csv(ablation_run / "results" / "e1_bootstrap.csv")
        ab = ab[(ab["scope"] == "test") & (ab["metric"] == "roc_auc_weekly")]
        ab = ab.set_index(ab["model"].str.removeprefix("e1_ablation_"))
        rows = []
        for v, label in ABLATION.items():
            if v not in abl.index:
                continue
            d = ab.loc[v] if v in ab.index else None
            diff = (
                "–"
                if v == "full" or d is None
                else (f"{num(d['diff'], 4)} [{num(d.diff_ci_low, 4)}; {num(d.diff_ci_high, 4)}]")
            )
            rows.append(
                [
                    label,
                    str(int(abl.loc[v, "n_features"])),
                    num(abl.loc[v, "roc_auc_weekly"], 3),
                    diff,
                    pct(abl.loc[v, "hit_rate@20"]),
                ]
            )
        lines += [
            "## 3. Ablation theo nhóm biến (E1, panel v1)",
            "",
            "XGBoost `scale_pos_weight` với tham số đã tinh chỉnh giữ cố định, bỏ lần lượt "
            "từng nhóm biến. Mức giảm là cận dưới của tầm quan trọng vì các nhóm tương quan "
            "bù cho nhau. Kết quả này dẫn tới panel v2 (thêm `hist_mean` và các cửa sổ lịch "
            "sử của P1).",
            "",
            table(["Biến thể", "Số biến", "ROC-AUC tuần", "Chênh lệch [KTC 95%]", "HR@20"], rows),
            "",
        ]
    lines += [
        "## 4. Độ quan trọng và shape function",
        "",
        "Mười biến hoặc term đứng đầu theo từng mô hình (XGBoost: mean |SHAP| trên test; EBM: "
        "mean |score| trên train; NAM: mean |f| trên test sau khi trừ trung bình trên train):",
        "",
        ranking_table(results, runs),
        "",
    ]
    nam_id = "e2_nam_mlp_tuned" if "e2_nam_mlp_tuned" in results else "e2_nam_mlp"
    nam_path = latest(runs, f"shapes/{nam_id}.parquet")
    ebm_path = latest(runs, "shapes/e2_ebm.parquet")
    if nam_path and ebm_path:
        nam = pd.read_parquet(nam_path)
        ebm = pd.read_parquet(ebm_path)
        na2m = None
        if results.get("e2_na2m", {}).get("purified"):
            na2m = pd.read_parquet(latest(runs, "shapes/e2_na2m.parquet"))
        terms = [t for t in results[nam_id]["top_terms"] if " & " not in t][:6]
        plot_shapes(terms, nam, ebm, na2m, fig_dir / "e2_shapes.png", LABELS[nam_id])
        lines += [
            f"Shape function của sáu biến đứng đầu theo {LABELS[nam_id]}: đường xanh là trung "
            "bình của 5 thành viên ensemble, dải mờ là ±1 độ lệch chuẩn giữa các thành viên; "
            "EBM vẽ theo bin. Mỗi đường được trừ trung bình của nó trên lưới phân vị của train, "
            "nên chỉ so được hình dạng, không so được mức. Ở hai đầu trục dữ liệu thưa, dải "
            "bất định của NAM rộng ra và hai mô hình có thể lệch nhau.",
            "",
            "![Shape function](figures/e2_shapes.png)",
            "",
        ]
    path = out_dir / "e1_e2_report.md"
    path.write_text("\n".join(lines))
    log.info("wrote %s", path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Report of E1 and E2 from committed results.")
    parser.add_argument(
        "--runs",
        nargs="+",
        type=Path,
        default=[
            Path(f"experiments/kaggle/{r}") for r in ("e1_v2", "e2_ebm", "e2_nam", "e2_tuning")
        ],
        help="run directories, later ones replacing earlier results with the same exp_id",
    )
    parser.add_argument("--ablation", type=Path, default=Path("experiments/kaggle/e1_ablation"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    build_report([r for r in args.runs if r.exists()], args.ablation, args.out)


if __name__ == "__main__":
    main()
