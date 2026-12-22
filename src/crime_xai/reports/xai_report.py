"""Report of E3 (comparison of XAI methods), built from the committed Kaggle results only."""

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

from crime_xai.reports.model_report import num, table
from crime_xai.reports.style import INK, LINE, MUTED, RAMP_CMAP, style_axes

log = logging.getLogger(__name__)

STRATA = ["TP", "FP", "FN", "TN"]
METHODS = {
    "exact": "đáp án chuẩn",
    "tree_shap": "TreeSHAP",
    "kernel_shap": "KernelSHAP",
    "lime_quartile": "LIME quartile",
    "lime_continuous": "LIME liên tục",
    "random": "Thứ tự ngẫu nhiên",
}
MODELS = {"xgb": "XGBoost", "nam": "NAM-MLP"}
# Categorical slots 1-3 of the report palette, in fixed order.
SERIES = ["#257de0", "#f47230", "#00b894"]
GLOBAL = {
    "xgb:gain": "XGB gain",
    "xgb:permutation": "XGB permutation",
    "xgb:tree_shap": "XGB TreeSHAP",
    "xgb:kernel_shap (instances)": "XGB KernelSHAP*",
    "xgb:lime_quartile (instances)": "XGB LIME-Q*",
    "xgb:lime_continuous (instances)": "XGB LIME-C*",
    "nam:exact": "NAM chuẩn",
    "nam:lime_quartile (instances)": "NAM LIME-Q*",
    "nam:lime_continuous (instances)": "NAM LIME-C*",
    "ebm": "EBM",
}
SOURCES = {
    "lime_quartile seeds": "LIME quartile, seed explainer",
    "lime_continuous seeds": "LIME liên tục, seed explainer",
    "kernel_shap seeds": "KernelSHAP, seed explainer",
    "exact, members": "đáp án chuẩn, thành viên ensemble",
    "tree_shap, training seeds": "TreeSHAP, seed train mô hình",
}
CURVES = {
    "nam:shape": ("Shape function NAM", SERIES[0], "-"),
    "xgb:ale": ("ALE XGBoost", SERIES[1], "-"),
    "xgb:shap_dependence": ("SHAP dependence XGBoost", SERIES[2], "--"),
}
EFFECT_PAIRS = {
    ("xgb:ale", "xgb:shap_dependence"): "ALE ↔ SHAP dep. (XGB)",
    ("xgb:ale", "nam:shape"): "ALE XGB ↔ shape NAM",
    ("xgb:shap_dependence", "nam:shape"): "SHAP dep. XGB ↔ shape NAM",
}


def label(key: str) -> str:
    model, _, method = key.partition(":")
    return f"{MODELS.get(model, model)} {METHODS.get(method, method)}"


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def mean_ci(values: pd.Series) -> tuple[float, float]:
    v = values.dropna()
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


def ground_truth_table(gt: pd.DataFrame) -> str:
    rows = []
    for method in ("kernel_shap", "lime_continuous", "lime_quartile"):
        r = gt[(gt["method"] == method) & (gt["stratum"] == "all")].iloc[0]
        rows.append(
            [METHODS[method], num(r["mae"], 4)]
            + [num(r[c], 3) for c in ("pearson", "spearman", "jaccard@10", "sign@10")]
        )
    return table(["Phương pháp", "MAE", "Pearson", "Spearman", "Jaccard@10", "Đúng dấu@10"], rows)


def plot_ground_truth(rows: pd.DataFrame, path: Path) -> None:
    methods = ["kernel_shap", "lime_continuous", "lime_quartile"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), dpi=150, sharey=True)
    y = np.arange(len(STRATA))[::-1]
    for ax, metric, title in zip(
        axes, ("pearson", "jaccard@10"), ("Pearson", "Jaccard@10"), strict=True
    ):
        for i, method in enumerate(methods):
            d = rows[rows["method"] == method]
            stats = [mean_ci(d.loc[d["stratum"] == s, metric]) for s in STRATA]
            m = np.array([s[0] for s in stats])
            h = np.array([s[1] for s in stats])
            yy = y + (1 - i) * 0.22
            ax.hlines(yy, m - h, m + h, color=SERIES[i], linewidth=2)
            ax.plot(
                m,
                yy,
                "o",
                color=SERIES[i],
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label=METHODS[method],
            )
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, 1.05)
        style_axes(ax, grid_axis="x")
    axes[0].set_yticks(y, STRATA, color=INK, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path)
    plt.close(fig)


def local_agreement_table(local: pd.DataFrame) -> str:
    d = local[local["stratum"] == "all"]
    rows = [
        [label(r.a), label(r.b), num(r.spearman, 3), num(r["jaccard@10"], 3), num(r["sign@10"], 3)]
        for _, r in d.iterrows()
        if not (r.a.startswith("nam:") and r.b.startswith("nam:") and "exact" in r.a + r.b)
    ]
    return table(["A", "B", "Spearman", "Jaccard@10", "Đúng dấu@10"], rows)


def removal_table(removal: pd.DataFrame) -> str:
    d = removal[removal["stratum"] == "all"]
    rows = [
        [
            MODELS[r.model],
            cap(METHODS[r.method]),
            num(r.deletion, 3),
            num(r.insertion, 3),
            num(r.gap, 3),
        ]
        for _, r in d.iterrows()
        if not (r.model == "nam" and r.method == "kernel_shap")
    ]
    return table(["Mô hình", "Thứ tự xoá", "Deletion ↓", "Insertion ↑", "Chênh lệch ↑"], rows)


def plot_removal(rows: pd.DataFrame, path: Path) -> None:
    order = {
        "xgb": ["tree_shap", "kernel_shap", "lime_continuous", "lime_quartile", "random"],
        "nam": ["exact", "lime_continuous", "lime_quartile", "random"],
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.6), dpi=150)
    for ax, (model, methods) in zip(axes, order.items(), strict=True):
        y = np.arange(len(methods))[::-1]
        for yy, method in zip(y, methods, strict=True):
            m, h = mean_ci(rows.loc[(rows["model"] == model) & (rows["method"] == method), "gap"])
            color = MUTED if method == "random" else LINE
            ax.hlines(yy, m - h, m + h, color=color, linewidth=2)
            ax.plot(
                m, yy, "o", color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.5
            )
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_yticks(y, [cap(METHODS[m]) for m in methods], color=INK, fontsize=9)
        ax.set_title(MODELS[model], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Insertion \u2212 deletion (logit)", color=MUTED, fontsize=9)
        style_axes(ax, grid_axis="x")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def stability_table(local: pd.DataFrame) -> str:
    d = local[local["stratum"] == "all"]
    rows = [
        [
            MODELS[r.model],
            cap(SOURCES.get(r.source, r.source)),
            num(r.spearman, 3),
            num(r["jaccard@10"], 3),
            num(r["sign@10"], 3),
        ]
        for _, r in d.iterrows()
    ]
    return table(["Mô hình", "Nguồn dao động", "Spearman", "Jaccard@10", "Đúng dấu@10"], rows)


def spread_table(glob: pd.DataFrame, weekly: pd.DataFrame) -> str:
    rows = []
    for model in ("xgb", "nam"):
        g = glob[glob["model"] == model]
        w = weekly[weekly["model"] == model]
        rows.append(
            [
                MODELS[model],
                f"{num(g.spearman.mean(), 3)} [{num(g.spearman.min(), 3)}; "
                f"{num(g.spearman.max(), 3)}]",
                num(g["jaccard@10"].mean(), 3),
                f"{num(w.spearman.mean(), 3)} [{num(w.spearman.min(), 3)}; "
                f"{num(w.spearman.max(), 3)}]",
                num(w["jaccard@10"].mean(), 3),
            ]
        )
    return table(
        [
            "Mô hình",
            "Giữa seed/thành viên: Spearman [min; max]",
            "Jaccard@10",
            "Từng tuần so với cả năm: Spearman [min; max]",
            "Jaccard@10",
        ],
        rows,
    )


def agreement_matrix(glob: pd.DataFrame) -> pd.DataFrame:
    keys = list(GLOBAL)
    m = pd.DataFrame(np.eye(len(keys)), index=keys, columns=keys)
    for _, r in glob.iterrows():
        if r.a in m.index and r.b in m.index:
            m.loc[r.a, r.b] = m.loc[r.b, r.a] = r.spearman
    return m


def plot_agreement(m: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 5.6), dpi=150)
    ax.imshow(m.to_numpy(), cmap=RAMP_CMAP, vmin=0, vmax=1)
    names = [GLOBAL[k] for k in m.index]
    ax.set_xticks(range(len(m)), names, rotation=45, ha="right", fontsize=8, color=INK)
    ax.set_yticks(range(len(m)), names, fontsize=8, color=INK)
    for i in range(len(m)):
        for j in range(len(m)):
            v = m.iat[i, j]
            ax.text(
                j,
                i,
                num(v, 2),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if v > 0.6 else INK,
            )
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def ranking_table(imp: pd.DataFrame, k: int = 10) -> str:
    cols = {
        "XGB gain": "xgb:gain",
        "XGB permutation": "xgb:permutation",
        "XGB TreeSHAP": "xgb:tree_shap",
        "NAM chuẩn": "nam:exact",
        "EBM": "ebm",
    }
    tops = {
        name: imp.set_index("feature")[c].nlargest(k).index.tolist() for name, c in cols.items()
    }
    rows = [[str(i + 1)] + [f"`{t[i]}`" for t in tops.values()] for i in range(k)]
    return table(["Hạng", *tops], rows)


def effects_table(eff: pd.DataFrame) -> str:
    rows = []
    for feature in dict.fromkeys(eff["feature"]):
        d = eff[eff["feature"] == feature].set_index(["a", "b"])
        rows.append([f"`{feature}`"] + [num(d.loc[p, "corr"], 3) for p in EFFECT_PAIRS])
    return table(["Biến", *EFFECT_PAIRS.values()], rows)


def plot_effects(curves: pd.DataFrame, path: Path) -> None:
    features = list(dict.fromkeys(curves["feature"]))
    cols = 4
    nrows = int(np.ceil(len(features) / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(10.4, 2.5 * nrows), dpi=150, squeeze=False)
    for ax, feature in zip(axes.ravel(), features, strict=False):
        for key, (name, color, style) in CURVES.items():
            d = curves[(curves["feature"] == feature) & (curves["curve"] == key)].dropna()
            # Each curve is centred on its row-weighted mean, so only the shapes are compared.
            v = d["value"] - np.average(d["value"], weights=d["weight"])
            ax.plot(d["x"], v, color=color, linestyle=style, linewidth=1.8, label=name)
        ax.set_title(feature, fontsize=10, color=INK, loc="left")
        style_axes(ax)
    for ax in axes.ravel()[len(features) :]:
        ax.axis("off")
    axes[0, 0].set_ylabel("Đóng góp vào logit", color=MUTED, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def build_report(run: Path, out_dir: Path) -> Path:
    res, att = run / "results", run / "attributions"
    meta = json.loads((res / "e3_xai.json").read_text())
    gt = pd.read_csv(res / "e3_ground_truth.csv")
    gt_rows = pd.read_parquet(att / "e3_ground_truth_rows.parquet")
    local = pd.read_csv(res / "e3_local_agreement.csv")
    removal = pd.read_csv(res / "e3_removal.csv")
    removal_rows = pd.read_parquet(att / "e3_removal_rows.parquet")
    stab = pd.read_csv(res / "e3_stability_local.csv")
    stab_glob = pd.read_csv(res / "e3_stability_global.csv")
    weekly = pd.read_csv(res / "e3_stability_weekly.csv")
    glob = pd.read_csv(res / "e3_global_agreement.csv")
    imp = pd.read_csv(res / "e3_global_importance.csv")
    eff = pd.read_csv(res / "e3_effects.csv")
    curves = pd.read_parquet(att / "e3_effect_curves.parquet")
    cfg = meta["config"]

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_ground_truth(gt_rows, fig_dir / "e3_ground_truth.png")
    plot_removal(removal_rows, fig_dir / "e3_removal.png")
    matrix = agreement_matrix(glob)
    plot_agreement(matrix, fig_dir / "e3_global_agreement.png")
    plot_effects(curves, fig_dir / "e3_effects.png")

    g = gt.set_index(["method", "stratum"])
    loc = local[local["stratum"] == "all"].set_index(["a", "b"])
    rem = removal[removal["stratum"] == "all"].set_index(["model", "method"])
    st = stab[stab["stratum"] == "all"].set_index(["model", "source"])
    sg = stab_glob.groupby("model")["spearman"]
    lq_pos = g.loc[[("lime_quartile", s) for s in ("TP", "FP")], "pearson"].mean()
    lq_neg = g.loc[[("lime_quartile", s) for s in ("FN", "TN")], "pearson"].mean()
    n_rows = sum(meta["n_instances"].values())
    xgb_auc = meta["xgb_seed_roc_auc"]

    def m(key: str) -> str:
        return f"{meta['models'][key]['exp_id']}` (commit `{meta['models'][key]['code_commit']}"

    lines = [
        "# Báo cáo E3: so sánh các phương pháp XAI",
        "",
        "Sinh bằng `python -m crime_xai.reports.xai_report` từ kết quả Kaggle đã commit "
        f"(`{run}`, code `{meta['code_commit']}`, panel sha256 "
        f"`{meta['dataset']['sha256'][:8]}`). Hai mô hình được giải thích: XGBoost "
        f"`{m('xgb')}`) và NAM-MLP tinh chỉnh `{m('nam')}`), cả hai train trên cùng panel. "
        f"Thư viện: shap {meta['versions']['shap']}, lime {meta['versions']['lime']}.",
        "",
        "## 1. Thiết kế",
        "",
        f"- **Mẫu giải thích:** {thousands(n_rows)} dòng của test 2019, mỗi tầng TP/FP/FN/TN {cfg['instances']['per_stratum']} dòng. Tầng xác định "
        f"theo top {num(100 * cfg['instances']['top_share'], 0)}% ô mỗi tuần theo điểm "
        "XGBoost (dương tính là ô có vụ trong tuần).",
        "- **Thang đo:** mọi giải thích tính trên logit trước bước hiệu chỉnh Platt, để "
        "đóng góp các biến cộng lại đúng bằng đầu ra của mô hình.",
        f"- **Background:** {cfg['background_rows']} dòng train. KernelSHAP không dùng "
        f"L1, giữ đủ 78 biến; LIME dùng {thousands(cfg['lime']['num_samples'])} mẫu nhiễu, ở hai chế độ: quartile (mặc định của thư viện) và liên tục.",
        "- **Đáp án chuẩn:** NAM là mô hình cộng tính, nên SHAP đúng của biến i với "
        "background B là f_i(x_i) \u2212 trung bình f_i trên B. Mỗi explainer chạy trên NAM được "
        "so với giá trị này.",
        "- **Top 10:** Jaccard@10 là độ trùng của tập 10 biến có |đóng góp| lớn nhất; "
        "đúng dấu@10 là tỷ lệ biến trong top 10 của tham chiếu có cùng dấu.",
        "",
        "## 2. Trung thực so với đáp án chuẩn (NAM-MLP)",
        "",
        ground_truth_table(gt),
        "",
        "![Trung thực theo tầng](figures/e3_ground_truth.png)",
        "",
        "Điểm là trung bình trên các dòng của tầng; KTC 95% hẹp hơn kích thước điểm nên không thấy.",
        "",
        f"- **KernelSHAP trùng đáp án chuẩn** (MAE {num(g.loc[('kernel_shap', 'all'), 'mae'], 4)}"
        "). Đây là kiểm tra tính đúng của cài đặt hơn là một phát hiện: với mô hình cộng tính "
        "thuần, hàm giá trị của KernelSHAP là tuyến tính theo liên minh nên hồi quy có trọng "
        "số luôn khớp đúng, bất kể số mẫu. Phép thử này vì vậy không đo được sai số lấy mẫu "
        "của KernelSHAP; muốn đo cần một mô hình có tương tác mà vẫn biết đáp án đúng "
        "(NA2M đã purify).",
        f"- **LIME liên tục** khá sát (Pearson {num(g.loc[('lime_continuous', 'all'), 'pearson'], 2)}"
        f", Jaccard@10 {num(g.loc[('lime_continuous', 'all'), 'jaccard@10'], 2)}), còn "
        f"**LIME quartile** chỉ trùng khoảng {num(10 * g.loc[('lime_quartile', 'all'), 'jaccard@10'], 0)}"
        "/10 biến top 10 với đáp án chuẩn. Chế độ quartile giải thích việc biến rơi vào cùng "
        "khoảng tứ phân vị với dòng được giải thích, không phải đóng góp của giá trị biến, "
        "nên bị lệch ngay cả trên một mô hình cộng tính.",
        f"- Dấu gần như luôn đúng (≥ {num(min(g.loc[(m_, 'all'), 'sign@10'] for m_ in ('lime_quartile', 'lime_continuous')), 2)}"
        "), nên LIME sai chủ yếu ở độ lớn và thứ hạng, ít khi sai chiều.",
        f"- LIME quartile kém hơn ở FN/TN (Pearson {num(lq_neg, 2)}) so với TP/FP "
        f"({num(lq_pos, 2)}): ở các dòng điểm thấp, đóng góp của các biến nhỏ và gần nhau, "
        "nên nhiễu của LIME chiếm tỷ trọng lớn hơn.",
        "",
        "## 3. Đồng thuận cục bộ",
        "",
        "So theo từng dòng giữa hai explainer, trung bình trên 2.000 dòng. Với NAM, KernelSHAP "
        "trùng đáp án chuẩn nên chỉ giữ các cặp với KernelSHAP.",
        "",
        local_agreement_table(local),
        "",
        "- Trên XGBoost, KernelSHAP gần TreeSHAP (Spearman "
        f"{num(loc.loc[('xgb:kernel_shap', 'xgb:tree_shap'), 'spearman'], 2)}); phần lệch còn "
        "lại đến từ việc TreeSHAP dùng phân phối có điều kiện theo đường đi của cây, còn "
        "KernelSHAP dùng background độc lập. LIME cách xa cả hai.",
        "- Hai mô hình khác nhau (XGBoost và NAM) có lời giải thích cục bộ gần nhau ở mức "
        f"Spearman {num(loc.loc[('nam:kernel_shap', 'xgb:kernel_shap'), 'spearman'], 2)}, "
        "cao hơn mức giữa LIME và SHAP trên cùng một XGBoost: chọn explainer làm thay đổi "
        "lời giải thích nhiều hơn chọn mô hình.",
        "",
        "## 4. Deletion và insertion",
        "",
        f"{cfg['removal']['per_stratum']} dòng mỗi tầng. Lần lượt thay các biến theo thứ tự "
        "|đóng góp| giảm dần bằng giá trị background "
        f"({cfg['removal']['background_rows']} dòng train) và đo logit trung bình. Deletion là "
        "diện tích dưới đường cong khi xoá dần (càng nhỏ càng tốt), insertion là khi thêm dần "
        "(càng lớn càng tốt). Logit của hai mô hình khác thang, chỉ so trong cùng một mô hình.",
        "",
        removal_table(removal),
        "",
        "![Deletion và insertion](figures/e3_removal.png)",
        "",
        "- Mọi explainer đều tốt hơn thứ tự ngẫu nhiên rất xa. Trên XGBoost, KernelSHAP "
        f"({num(rem.loc[('xgb', 'kernel_shap'), 'gap'], 2)}) và TreeSHAP "
        f"({num(rem.loc[('xgb', 'tree_shap'), 'gap'], 2)}) nhỉnh hơn LIME "
        f"({num(rem.loc[('xgb', 'lime_quartile'), 'gap'], 2)}–"
        f"{num(rem.loc[('xgb', 'lime_continuous'), 'gap'], 2)}).",
        "- Phép thử này dùng cùng background với KernelSHAP, nên có lợi cho KernelSHAP; "
        "kết quả thứ hạng nên đọc cùng mục 2.",
        "",
        "## 5. Ổn định",
        "",
        f"{cfg['stability']['per_stratum']} dòng mỗi tầng. LIME chạy "
        f"{cfg['stability']['lime_seeds']} seed, KernelSHAP {cfg['stability']['kernel_shap_seeds']}"
        f" seed; NAM so giữa {meta['nam_members']} thành viên ensemble; XGBoost train lại "
        f"{cfg['stability']['xgb_seeds']} seed với cùng tham số (ROC-AUC tuần "
        f"{num(min(xgb_auc), 4)}–{num(max(xgb_auc), 4)}). Giá trị là trung bình theo mọi cặp.",
        "",
        stability_table(stab),
        "",
        "Xếp hạng độ quan trọng toàn cục giữa các seed hoặc thành viên, và xếp hạng của từng "
        "tuần test so với cả năm:",
        "",
        spread_table(stab_glob, weekly),
        "",
        "- LIME quartile dao động mạnh theo seed (Spearman "
        f"{num(st.loc[('xgb', 'lime_quartile seeds'), 'spearman'], 2)} trên XGBoost); "
        "KernelSHAP ổn định hơn nhiều "
        f"({num(st.loc[('xgb', 'kernel_shap seeds'), 'spearman'], 2)}).",
        "- Bản thân mô hình cũng là nguồn dao động. XGBoost qua các seed train giữ xếp hạng "
        f"toàn cục gần như nguyên (Spearman {num(sg.min()['xgb'], 3)}–{num(sg.max()['xgb'], 3)}), "
        f"nhưng giữa các thành viên NAM chỉ đạt {num(sg.min()['nam'], 2)}–"
        f"{num(sg.max()['nam'], 2)}. Một NAM đơn lẻ "
        "có đáp án chuẩn chính xác cho chính nó, nhưng đáp án đó thay đổi theo seed; "
        "ensemble làm trơn phần này, và shape function nên báo cáo kèm dải dao động giữa "
        "các thành viên.",
        "- Xếp hạng theo từng tuần rất gần xếp hạng cả năm, nên lời giải thích toàn cục "
        "không phụ thuộc mùa.",
        "",
        "## 6. Đồng thuận toàn cục",
        "",
        "Spearman giữa các xếp hạng độ quan trọng trên 78 biến. Dấu * là tính trên 2.000 dòng "
        "của mục 1, còn lại tính trên toàn bộ test (EBM trên train).",
        "",
        "![Đồng thuận toàn cục](figures/e3_global_agreement.png)",
        "",
        ranking_table(imp),
        "",
        "- Ba thước đo của cùng một XGBoost (gain, permutation, TreeSHAP) chỉ đồng thuận "
        f"{num(matrix.loc['xgb:gain', 'xgb:permutation'], 2)}–"
        f"{num(matrix.loc['xgb:gain', 'xgb:tree_shap'], 2)}. Gain thiên về biến được chia "
        "nhiều lần, permutation bị ảnh hưởng bởi các biến tương quan (bỏ một biến thì biến "
        "kia bù lại).",
        "- TreeSHAP của XGBoost và EBM đồng thuận "
        f"{num(matrix.loc['xgb:tree_shap', 'ebm'], 2)}, cao hơn giữa ba thước đo của chính "
        "XGBoost. Hai mô hình học những quan hệ giống nhau; khác biệt trong bảng xếp hạng "
        "phần lớn đến từ thước đo.",
        "",
        "## 7. Hiệu ứng của từng biến",
        "",
        f"Tám biến đứng đầu theo NAM. ALE và SHAP dependence tính trên "
        f"{thousands(cfg['effects']['rows'])} dòng test, chia {cfg['effects']['bins']} bin theo phân vị; tương quan có trọng "
        "số theo số dòng mỗi bin. ALE của NAM trùng shape function (tương quan 1,000) nên "
        "không vẽ riêng.",
        "",
        effects_table(eff),
        "",
        "![Hiệu ứng](figures/e3_effects.png)",
        "",
        "- Trong cùng XGBoost, ALE và SHAP dependence gần như trùng nhau.",
        "- Giữa XGBoost và NAM, hình dạng hiệu ứng khớp tốt (tương quan ≥ 0,9) ở các biến "
        "lịch sử crime. Lệch nhiều nhất ở `lu_transport_utility` và `lu_res_multi`, và chủ yếu ở "
        "bin cuối: bin này rộng nhưng chỉ chứa khoảng một nửa số dòng của các bin khác; XGBoost "
        "giữ hằng số ở đó, còn NAM tiếp tục giảm. Với `lu_transport_utility`, khoảng 2/3 dòng "
        "panel bằng 0, nên phần lớn đường cong được ước lượng từ phần đuôi ít dữ liệu.",
        "- Mỗi điểm trên hình đặt ở cận trên của bin, nên đoạn thẳng cuối kéo dài qua cả bin "
        "rộng cuối cùng và trông dốc hơn thực tế.",
        "",
        "## 8. Hạn chế",
        "",
        "- Đáp án chuẩn chỉ có cho mô hình cộng tính, nên chưa kiểm tra được KernelSHAP khi có "
        "tương tác; NA2M đã purify là bước tiếp theo.",
        "- Deletion/insertion dùng cùng background với KernelSHAP.",
        "- Mẫu giải thích chọn theo điểm XGBoost, nên tầng TP/FP/FN/TN của NAM chỉ xấp xỉ.",
        f"- Tổng thời gian chạy {num(meta['runtime_s']['total'] / 3600, 1)} giờ trên GPU "
        "Kaggle, phần lớn cho KernelSHAP và LIME trên NAM.",
        "",
    ]
    path = out_dir / "e3_report.md"
    path.write_text("\n".join(lines))
    log.info("wrote %s", path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Report of E3 from committed results.")
    parser.add_argument("--run", type=Path, default=Path("experiments/kaggle/e3_xai"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    build_report(args.run, args.out)


if __name__ == "__main__":
    main()
