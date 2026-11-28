"""Build every static figure and the results tables from ``results/*.csv``.

Usage: ``python experiments/make_figures.py``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from qfraud.evaluation import summarize
from qfraud.synthetic_trades import FAMILIES, FAMILY_LABELS

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"

QUANTUM, CLASSICAL, OTHER = "#257de0", "#f47230", "#9a9a9a"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white",
})

UNSUP = ["Q-OCSVM, plain ZZ map", "Q-OCSVM, tuned bandwidth", "RBF OCSVM, tuned width", "Isolation Forest",
         "Q-OCSVM pseudo-labels + RF"]
SUP = ["QSVM (supervised)", "RBF SVM (supervised)", "Random forest (supervised)"]
ORDER = UNSUP + SUP
DATASET_TITLES = {"trades": "Synthetic trades (3 % anomalies)", "breast_cancer": "Breast cancer (malignant = positive)"}


def model_color(m: str) -> str:
    if m.startswith("Q"):
        return QUANTUM
    if m.startswith("RBF"):
        return CLASSICAL
    return OTHER


def benchmark():
    df = pd.read_csv(RES / "benchmark.csv")
    metrics = ["ap", "auroc", "f1", "mcc", "recall_at_budget"]
    s = summarize(df, ["dataset", "model"], metrics)

    # markdown table for the README
    lines = []
    for ds in ["trades", "breast_cancer"]:
        sub = s[s.dataset == ds].set_index("model").reindex(ORDER).dropna(how="all")
        lines.append(f"**{DATASET_TITLES[ds]}**, {df[df.dataset == ds].seed.nunique()} seeds, mean ± 95 % CI\n")
        lines.append("| Model | Avg. precision | ROC AUC | F1 | MCC |")
        lines.append("|---|---|---|---|---|")
        for m, r in sub.iterrows():
            lines.append(f"| {m} | {r.ap:.3f} ± {r.ap_ci:.3f} | {r.auroc:.3f} ± {r.auroc_ci:.3f} | "
                         f"{r.f1:.3f} ± {r.f1_ci:.3f} | {r.mcc:.3f} ± {r.mcc_ci:.3f} |")
        lines.append("")
    (RES / "benchmark_summary.md").write_text("\n".join(lines), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, ds in zip(axes, ["trades", "breast_cancer"]):
        sub = s[s.dataset == ds].set_index("model").reindex(ORDER)
        y = np.arange(len(ORDER))
        ax.barh(y, sub["ap"], xerr=sub["ap_ci"], color=[model_color(m) for m in ORDER], height=0.62,
                error_kw=dict(ecolor=TEXT, lw=1, capsize=2))
        for yi, v in zip(y, sub["ap"]):
            ax.text(v + sub["ap_ci"].max() + 0.01, yi, f"{v:.2f}", va="center", fontsize=8.5, color=TEXT)
        ax.axhline(len(UNSUP) - 0.5, color=GRID, lw=1)
        ax.set_xlim(0, 1.08)
        ax.set_title(DATASET_TITLES[ds], fontsize=10.5, color=TEXT)
        ax.set_xlabel("average precision on the test split")
        base = {"trades": 0.03, "breast_cancer": 212 / 569}[ds]
        ax.axvline(base, color=MUTED, ls=":", lw=1)
        ax.text(base + 0.01, len(ORDER) - 0.4, "random", fontsize=8, color=MUTED)
    axes[0].set_yticks(np.arange(len(ORDER)))
    axes[0].set_yticklabels(ORDER)
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (QUANTUM, CLASSICAL, OTHER)]
    fig.legend(handles, ["quantum kernel", "classical kernel", "other"], loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.6, -0.06))
    fig.savefig(FIG / "benchmark.png")
    plt.close(fig)

    # recall per anomaly family on the synthetic trades
    fam_cols = [f"recall_{f}" for f in FAMILIES]
    t = df[df.dataset == "trades"].groupby("model")[fam_cols].mean().reindex(ORDER)
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    im = ax.imshow(t.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(FAMILIES)))
    ax.set_xticklabels([FAMILY_LABELS[f] for f in FAMILIES], rotation=25, ha="right")
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels(ORDER)
    for i in range(len(ORDER)):
        for j in range(len(FAMILIES)):
            v = t.to_numpy()[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.6 else TEXT)
    ax.set_title("Share of each family caught when flagging the top 3 % of test trades", fontsize=10.5)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.savefig(FIG / "family_recall.png")
    plt.close(fig)


def concentration():
    d = pd.read_csv(RES / "kernel_concentration.csv")
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4))
    shades = {1.0: "#0b3d91", 0.5: "#257de0", 0.2: "#6fa8ec", 0.1: "#b4d3f6"}
    for c, col in shades.items():
        for reps, ls in [(1, "-"), (2, "--")]:
            s = d[(d.bandwidth == c) & (d.reps == reps)]
            a0.plot(s.n_qubits, s["var"], ls, color=col, lw=2, marker="o", ms=4,
                    label=f"c = {c:g}" if reps == 1 else None)
    haar = d[d.reps == 0]
    a0.plot(haar.n_qubits, haar["var"], ":", color=MUTED, lw=1.5, label="Haar-random states")
    a0.plot([], [], "-", color=TEXT, label="1 layer")
    a0.plot([], [], "--", color=TEXT, label="2 layers")
    a0.set_yscale("log")
    a0.set_xlabel("number of qubits n")
    a0.set_ylabel("variance of off-diagonal K(x, x')")
    a0.set_title("The plain map (c = 1) concentrates as n grows", fontsize=10.5)
    a0.legend(frameon=False, fontsize=8, ncol=2)

    for c, col in [(1.0, "#0b3d91"), (0.2, "#6fa8ec")]:
        s = d[(d.bandwidth == c) & (d.reps == 1)]
        a1.fill_between(s.n_qubits, s.q05, s.q95, color=col, alpha=0.25, lw=0)
        a1.plot(s.n_qubits, s["mean"], color=col, lw=2, label=f"c = {c:g}: mean and 5 to 95 % range")
    a1.plot(haar.n_qubits, haar["mean"], ":", color=MUTED, lw=1.5, label="Haar-random mean 1/2^n")
    a1.set_xlabel("number of qubits n")
    a1.set_ylabel("off-diagonal kernel values")
    a1.set_ylim(-0.02, 1.02)
    a1.set_title("Where the off-diagonal values sit (1 layer)", fontsize=10.5)
    a1.legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "kernel_concentration.png")
    plt.close(fig)


def vqc():
    df = pd.read_csv(RES / "vqc_eval.csv")
    per_seed = df.groupby(["method", "seed"]).agg(ap=("ap", "first"), f1=("f1", "mean")).reset_index()
    s = summarize(per_seed, ["method"], ["ap", "f1"])
    order = ["VQC v1 (Bermejo-Orus)", "VQC v3", "k-means distance"]
    s = s.set_index("method").reindex(order)
    lines = ["| Method | Avg. precision | F1 (threshold from the other half) |", "|---|---|---|"]
    for m, r in s.iterrows():
        lines.append(f"| {m} | {r.ap:.3f} ± {r.ap_ci:.3f} | {r.f1:.3f} ± {r.f1_ci:.3f} |")
    (RES / "vqc_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.5, 3))
    y = np.arange(len(order))
    cols = [QUANTUM, QUANTUM, OTHER]
    ax.barh(y - 0.18, s["ap"], 0.34, xerr=s["ap_ci"], color=cols, error_kw=dict(ecolor=TEXT, lw=1, capsize=2))
    ax.barh(y + 0.18, s["f1"], 0.34, xerr=s["f1_ci"], color=cols, alpha=0.45,
            error_kw=dict(ecolor=TEXT, lw=1, capsize=2))
    for yi, (a, ac, f, fc) in enumerate(zip(s["ap"], s["ap_ci"], s["f1"], s["f1_ci"])):
        ax.text(a + ac + 0.02, yi - 0.18, f"AP {a:.2f}", va="center", fontsize=8.5)
        ax.text(f + fc + 0.02, yi + 0.18, f"F1 {f:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("score on 200 synthetic trades with 10 anomalies (5 subsamples)")
    fig.savefig(FIG / "vqc_detection.png")
    plt.close(fig)


def circuit():
    """Schematic of the compute-uncompute estimate of K(x, x')."""
    fig, ax = plt.subplots(figsize=(8, 2.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.2, 2.2)
    ax.axis("off")
    for yq in (0.4, 1.0, 1.6):
        ax.plot([0.9, 7.4], [yq, yq], color=TEXT, lw=1, zorder=0)
        ax.text(0.75, yq, r"$|0\rangle$", ha="right", va="center", fontsize=12)
    for x0, label, col in [(2.0, r"$U_{ZZ}(x)$", QUANTUM), (4.7, r"$U_{ZZ}(x')^{\dagger}$", "#0b3d91")]:
        ax.add_patch(FancyBboxPatch((x0, 0.15), 2.0, 1.7, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=col, ec="none", zorder=2))
        ax.text(x0 + 1.0, 1.0, label, color="white", ha="center", va="center", fontsize=13, zorder=3)
    for yq in (0.4, 1.0, 1.6):
        ax.add_patch(FancyBboxPatch((7.4, yq - 0.2), 0.5, 0.4, boxstyle="round,pad=0.01", fc="white", ec=TEXT, zorder=2))
        ax.text(7.65, yq, "M", ha="center", va="center", fontsize=8, zorder=3)
    ax.text(8.2, 1.0, r"$K(x,x') = P(0\cdots0) = |\langle\psi(x')|\psi(x)\rangle|^2$", va="center", fontsize=11)
    fig.savefig(FIG / "compute_uncompute.png")
    plt.close(fig)


def pca_variance():
    """Share of each standardised trade feature's variance kept by the 6 principal components."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    from qfraud.features import FEATURE_NAMES, TradeFeaturizer
    from qfraud.synthetic_trades import generate_trades

    trades = generate_trades(n_trades=3000, seed=0)
    X = TradeFeaturizer().fit(trades).transform(trades)
    Z = StandardScaler().fit_transform(np.nan_to_num(X))
    pca = PCA(6).fit(Z)
    kept = (pca.components_ ** 2 * pca.explained_variance_[:, None]).sum(0) / Z.var(0)
    pretty = {"hour_sin": "booking hour (sin)", "hour_cos": "booking hour (cos)", "weekend": "weekend",
              "notional_z": "notional vs product", "maturity_z": "maturity vs product",
              "log_booking_delay": "booking delay", "modified_by_other": "edited by other user",
              "editor_remote": "editor remote", "cross_border": "cross-border", "pair_rarity": "country-pair rarity"}
    names = [pretty.get(f, f.replace("desk_", "desk: ")) for f in FEATURE_NAMES]
    order = np.argsort(kept)
    highlight = {"notional vs product", "maturity vs product", "booking delay"}
    fig, ax = plt.subplots(figsize=(7, 4.6))
    cols = [CLASSICAL if names[i] in highlight else OTHER for i in order]
    ax.barh([names[i] for i in order], kept[order], color=cols, height=0.7)
    for k, i in enumerate(order):
        ax.text(kept[i] + 0.01, k, f"{kept[i]:.0%}", va="center", fontsize=8.5, color=TEXT)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("share of the feature's variance kept by the 6 principal components")
    ax.set_title(f"PCA to 6 components keeps {pca.explained_variance_ratio_.sum():.0%} of the variance, "
                 "but not evenly", loc="left", fontsize=10.5)
    fig.savefig(FIG / "pca_variance_kept.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    circuit()
    pca_variance()
    for f in (benchmark, concentration, vqc):
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skipped", f.__name__, e)
