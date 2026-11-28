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


def preprocessing_schematic():
    """Three diagrams: how SMOTE adds a point, how Tomek links remove points, what PCA keeps."""
    MAJ, MIN, SYN = "#9a9a9a", "#f47230", "#f9b38a"
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
        a.set_aspect("equal")
        a.set_xlim(-0.5, 10.5)
        a.set_ylim(-3.4, 9.2)
        for s in a.spines.values():
            s.set_visible(False)

    # SMOTE
    a = axes[0]
    mino = np.array([[2.2, 5.6], [3.6, 6.6], [4.1, 4.9], [2.6, 3.9], [5.6, 6.0], [7.6, 2.0]])
    maj = rng.uniform([0, 0], [10, 8.5], (60, 2))
    maj = maj[np.min(np.linalg.norm(maj[:, None] - mino[None], axis=-1), axis=1) > 0.9]
    a.scatter(*maj.T, s=22, c=MAJ, lw=0)
    xi = mino[2]
    nn = np.argsort(np.linalg.norm(mino - xi, axis=1))[1:4]
    for j in nn:
        a.plot(*zip(xi, mino[j]), color=MIN, lw=1, ls=(0, (3, 3)), alpha=0.7)
    xnn = mino[nn[0]]
    new = xi + 0.45 * (xnn - xi)
    a.plot(*zip(xi, xnn), color=MIN, lw=2.2)
    a.scatter(*mino.T, s=70, c=MIN, edgecolors="white", lw=1, zorder=3)
    a.scatter(*new, s=90, c=SYN, edgecolors=MIN, lw=1.5, zorder=4, marker="D")
    a.annotate(r"$x_i$", xi, xytext=(8, -16), textcoords="offset points", fontsize=12)
    a.annotate(r"$x_{\mathrm{nn}}$", xnn, xytext=(-34, 8), textcoords="offset points", fontsize=12)
    a.annotate(r"$\tilde{x} = x_i + \lambda\,(x_{\mathrm{nn}} - x_i)$", new, xytext=(4.6, 8.4),
               fontsize=11, va="center", arrowprops=dict(arrowstyle="-", color=TEXT, lw=0.8))
    a.set_title("SMOTE: add a synthetic anomaly", loc="left", fontsize=11.5)
    a.text(0, -0.6, "dashed: the nearest anomalous neighbours of $x_i$.\n"
           "One of them is drawn at random, and the new point\n"
           r"sits at a random fraction $\lambda \in [0, 1]$ of the way.", fontsize=9, color=MUTED, va="top")

    # Tomek links
    a = axes[1]
    p_maj, p_min = np.array([5.3, 4.6]), np.array([5.95, 4.2])
    left = rng.normal([3, 4.2], [1.3, 1.5], (30, 2))
    right = rng.normal([7.7, 4.2], [1.0, 1.4], (14, 2))
    left = left[(np.linalg.norm(left - p_min, axis=1) > 1.2) & (left[:, 0] < 5.6)]
    right = right[(np.linalg.norm(right - p_maj, axis=1) > 1.2) & (right[:, 0] > 6.4)]
    a.scatter(*left.T, s=22, c=MAJ, lw=0)
    a.scatter(*right.T, s=55, c=MIN, edgecolors="white", lw=1)
    a.plot(*zip(p_maj, p_min), color=TEXT, lw=2)
    a.scatter(*p_maj, s=40, c=MAJ, zorder=3)
    a.scatter(*p_min, s=70, c=MIN, edgecolors="white", lw=1, zorder=3)
    mid = (p_maj + p_min) / 2
    a.add_patch(plt.Circle(mid, 0.8, fill=False, ec=TEXT, lw=1.3, ls=(0, (4, 3))))
    a.annotate("Tomek link: two classes, each point is\nthe other's nearest neighbour,\nso both are removed",
               mid + np.array([0, 0.8]), xytext=(1.0, 8.9), fontsize=9.5, va="top",
               arrowprops=dict(arrowstyle="-", color=TEXT, lw=0.8))
    a.set_title("Tomek links: clean the boundary", loc="left", fontsize=11.5)
    a.text(0, -0.6, "Such pairs sit on the boundary between the\nclasses; removing them gives the classifier\n"
           "a cleaner frontier to learn.", fontsize=9, color=MUTED, va="top")

    # PCA
    a = axes[2]
    cloud = rng.multivariate_normal([5, 4], [[4.0, 2.6], [2.6, 2.4]], 70)
    a.scatter(*cloud.T, s=22, c=MAJ, lw=0)
    vals, vecs = np.linalg.eigh(np.cov(cloud.T))
    order = np.argsort(vals)[::-1]
    c0 = cloud.mean(0)
    v1 = vecs[:, order[0]] * np.sign(vecs[0, order[0]])
    v2 = vecs[:, order[1]] * np.sign(vecs[1, order[1]])
    for v, k, name, col in [(v1, order[0], "PC1: kept", QUANTUM), (v2, order[1], "PC2: dropped", MUTED)]:
        L = 2.2 * np.sqrt(vals[k])
        a.annotate("", c0 + L * v, c0, arrowprops=dict(arrowstyle="-|>", color=col, lw=2.4))
        tip = c0 + L * v
        if col == QUANTUM:
            pos, ha = c0 + 0.65 * L * v + 1.4 * np.array([v[1], -v[0]]), "center"
        else:
            pos, ha = tip + np.array([-0.4, 0.5]), "right"
        a.text(*pos, f"{name}\n({vals[k] / vals.sum():.0%} of variance)", fontsize=9, color=col, ha=ha,
               va="center", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=5)
    pt = c0 - 1.0 * v1 + 1.9 * v2
    proj = c0 - 1.0 * v1
    a.plot(*zip(pt, proj), color=MIN, lw=1.2, ls=(0, (2, 2)))
    a.scatter(*pt, s=70, c=MIN, edgecolors="white", lw=1, zorder=3)
    a.scatter(*proj, s=60, c=MIN, marker="x", zorder=3)
    a.annotate("an anomaly that differs only along PC2\nlands among normal points\nonce projected on PC1", pt,
               xytext=(0.0, 8.9), fontsize=9.5, va="top", arrowprops=dict(arrowstyle="-", color=TEXT, lw=0.8))
    a.set_title("PCA: keep the directions of largest variance", loc="left", fontsize=11.5)
    a.text(0, -0.6, "The projection keeps what varies most,\nnot what separates anomalies.",
           fontsize=9, color=MUTED, va="top")

    fig.savefig(FIG / "preprocessing_schematic.png")
    plt.close(fig)

if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    circuit()
    pca_variance()
    preprocessing_schematic()
    for f in (benchmark, concentration, vqc):
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skipped", f.__name__, e)
