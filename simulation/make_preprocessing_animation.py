"""Animation: the preprocessing pipeline, step by step, on a 2D example.

Left panel: the training data as it goes through the pipeline used before the
supervised QSVM.

1. raw standardised data, 380 normal points and 12 anomalies (3 %);
2. SMOTE: synthetic anomalies appear on segments between an anomaly and one
   of its nearest anomalous neighbours, until both classes have the same size;
3. Tomek links: pairs of opposite-class points that are each other's nearest
   neighbour are linked, then both points are removed (as in imblearn's
   SMOTETomek);
4. PCA: the cloud is rotated onto its principal axes (in 2D nothing is
   dropped, with the 15 trade features PCA also keeps only 6 axes);
5. rescaling of every axis to [0, pi], the angles fed to the qubits.

Right panel: a QSVM (2-qubit ZZ kernel, bandwidth 0.5, no class weights) trained on the data
of the current step, with its decision region and its recall and precision on
a large test set drawn from the same distribution. SMOTE and Tomek links come
from imblearn, so the numbers are those of the real pipeline.

Usage: ``python simulation/make_preprocessing_animation.py`` -> ``figures/preprocessing.gif``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import TomekLinks
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from qfraud.kernels import QuantumKernel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "preprocessing.gif"

NORMAL, ANOM, SYNTH, QBLUE, TEXT, MUTED = "#9a9a9a", "#f47230", "#f9b38a", "#257de0", "#191919", "#666666"
COV = np.array([[2.2, 1.6], [1.6, 1.6]])
ANOM_MEAN, ANOM_SD = (1.6, -0.6), 0.6


def generate(n_normal, n_anom, rng):
    X = np.r_[rng.multivariate_normal([0, 0], COV, n_normal), rng.normal(ANOM_MEAN, ANOM_SD, (n_anom, 2))]
    y = np.r_[np.zeros(n_normal), np.ones(n_anom)].astype(int)
    return X, y


def smote_parents(Z_anom, synth, k=5):
    """For each synthetic point, the pair of real anomalies whose segment it lies on."""
    d = np.linalg.norm(Z_anom[:, None] - Z_anom[None], axis=-1)
    nn = np.argsort(d, axis=1)[:, 1:k + 1]
    pairs = [(i, j) for i in range(len(Z_anom)) for j in nn[i]]
    out = []
    for s in synth:
        best, best_d = None, np.inf
        for i, j in pairs:
            a, b = Z_anom[i], Z_anom[j]
            t = np.clip(np.dot(s - a, b - a) / np.dot(b - a, b - a), 0, 1)
            dist = np.linalg.norm(a + t * (b - a) - s)
            if dist < best_d:
                best, best_d = (i, j), dist
        out.append(best)
    return out


def main(seed: int = 3):
    rng = np.random.default_rng(seed)
    X, y = generate(380, 12, rng)
    X_test, y_test = generate(3000, 95, rng)

    ss = StandardScaler().fit(X)
    Z, Z_test = ss.transform(X), ss.transform(X_test)
    n_real = len(Z)

    Z_sm, y_sm = SMOTE(random_state=0).fit_resample(Z, y)
    synth = Z_sm[n_real:]
    parents = smote_parents(Z[y == 1], synth)
    anom_idx = np.where(y == 1)[0]

    tl = TomekLinks(sampling_strategy="all")
    tl.fit_resample(Z_sm, y_sm)
    keep = np.zeros(len(Z_sm), bool)
    keep[tl.sample_indices_] = True
    removed = np.where(~keep)[0]
    d_sm = np.linalg.norm(Z_sm[removed][:, None] - Z_sm[None], axis=-1)
    d_sm[np.arange(len(removed)), removed] = np.inf
    links = sorted({tuple(sorted((int(i), int(np.argmin(row))))) for i, row in zip(removed, d_sm)})
    Z_tl, y_tl = Z_sm[keep], y_sm[keep]

    # QSVM on each training set, in the angle space of the raw training data.
    mm = MinMaxScaler((0, np.pi)).fit(Z)
    to_angles = lambda A: np.clip(mm.transform(A), -0.5, np.pi + 0.5)  # noqa: E731
    kernel = QuantumKernel(bandwidth=0.5)
    lim = (-3.2, 3.8)
    gx, gy = np.meshgrid(np.linspace(*lim, 140), np.linspace(*lim, 140))
    grid = np.c_[gx.ravel(), gy.ravel()]

    def train(Ztr, ytr):
        A = to_angles(Ztr)
        model = SVC(kernel="precomputed", C=1.0).fit(kernel(A), ytr)
        dec = model.decision_function(kernel(to_angles(grid), A)).reshape(gx.shape)
        pred = model.predict(kernel(to_angles(Z_test), A))
        rec = (pred[y_test == 1] == 1).mean()
        prec = (y_test[pred == 1] == 1).mean() if pred.sum() else 0.0
        return dec, rec, prec

    stages = {"raw": train(Z, y), "smote": train(Z_sm, y_sm), "tomek": train(Z_tl, y_tl)}

    pca = PCA(2).fit(Z_tl)
    V = pca.components_.copy()
    if np.linalg.det(V) < 0:
        V[1] *= -1
    theta = np.arctan2(V[0, 1], V[0, 0])
    center = pca.mean_
    P_final = (Z_tl - center) @ V.T
    S_final = MinMaxScaler((0, np.pi)).fit_transform(P_final)

    def rot(t):
        c, s = np.cos(-t * theta), np.sin(-t * theta)
        return np.array([[c, -s], [s, c]])

    # ---- timeline -----------------------------------------------------------
    n_syn = len(synth)
    per = int(np.ceil(n_syn / 34))
    timeline = [("raw", 0)] * 14
    timeline += [("smote", k) for k in range(1, 35)] + [("smote_hold", 0)] * 12
    timeline += [("links", 0)] * 10 + [("remove", k) for k in range(1, 9)] + [("tomek_hold", 0)] * 10
    timeline += [("axes", 0)] * 8 + [("pca", k) for k in range(1, 21)] + [("pca_hold", 0)] * 6
    timeline += [("scale", k) for k in range(1, 13)] + [("end", 0)] * 18

    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, (ax, axr) = plt.subplots(1, 2, figsize=(12, 5.6), dpi=80)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.83, bottom=0.07, wspace=0.12)
    suptitle = fig.text(0.5, 0.94, "", ha="center", fontsize=13.5, weight="bold", color=TEXT)
    subtitle = fig.text(0.5, 0.895, "", ha="center", fontsize=10.5, color=MUTED)

    def draw_points(a, pts, labels, alpha=None, synth_mask=None):
        normal = labels == 0
        a.scatter(pts[normal, 0], pts[normal, 1], s=10, c=NORMAL, lw=0, alpha=0.8 if alpha is None else alpha[normal])
        an = ~normal
        if synth_mask is not None:
            real = an & ~synth_mask
            syn = an & synth_mask
            a.scatter(pts[syn, 0], pts[syn, 1], s=14, c=SYNTH, edgecolors=ANOM, lw=0.4,
                      alpha=1 if alpha is None else alpha[syn])
            an = real
        a.scatter(pts[an, 0], pts[an, 1], s=34, c=ANOM, edgecolors="white", lw=0.8, zorder=4,
                  alpha=1 if alpha is None else alpha[an])

    def setup_left(title):
        ax.clear()
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10.5, color=TEXT)

    def draw_right(stage, note):
        axr.clear()
        dec, rec, prec = stages[stage]
        Ztr, ytr = {"raw": (Z, y), "smote": (Z_sm, y_sm), "tomek": (Z_tl, y_tl)}[stage]
        axr.contourf(gx, gy, dec, levels=[0, dec.max() + 1], colors=[QBLUE], alpha=0.13)
        axr.contour(gx, gy, dec, levels=[0], colors=[QBLUE], linewidths=2)
        draw_points(axr, Ztr, ytr, synth_mask=np.arange(len(ytr)) >= n_real if stage != "raw" else None)
        axr.set_xlim(*lim)
        axr.set_ylim(*lim)
        axr.set_aspect("equal")
        axr.set_xticks([])
        axr.set_yticks([])
        axr.set_title("QSVM trained on this data (blue: predicted anomaly)", fontsize=10.5, color=TEXT)
        axr.text(0.03, 0.04, f"on 3,095 test trades:  recall {rec:.2f}   precision {prec:.2f}",
                 transform=axr.transAxes, fontsize=10.5, color=TEXT,
                 bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#d0d0d0"))
        if note:
            axr.text(0.03, 0.95, note, transform=axr.transAxes, fontsize=9, color=MUTED, va="top")

    synth_mask_all = np.arange(len(Z_sm)) >= n_real

    def update(f):
        kind, k = timeline[f]
        if kind == "raw":
            suptitle.set_text("Preprocessing, step by step")
            subtitle.set_text("1. Standardised training data: 380 normal trades and 12 anomalies (3 %)")
            setup_left("raw data")
            draw_points(ax, Z, y)
            draw_right("raw", "3 % anomalies: the model predicts 'normal' almost everywhere")
        elif kind in ("smote", "smote_hold"):
            m = n_syn if kind == "smote_hold" else min(n_syn, k * per)
            subtitle.set_text("2. SMOTE: new anomalies on segments between an anomaly and a close anomalous neighbour")
            setup_left(f"SMOTE: {m} synthetic anomalies added")
            draw_points(ax, Z, y)
            if m:
                ax.scatter(synth[:m, 0], synth[:m, 1], s=14, c=SYNTH, edgecolors=ANOM, lw=0.4)
            if kind == "smote":
                for s_i in range(max(0, m - per), m):
                    i, j = parents[s_i]
                    a, b = Z[anom_idx[i]], Z[anom_idx[j]]
                    ax.plot([a[0], b[0]], [a[1], b[1]], color=ANOM, lw=0.8, alpha=0.6)
                draw_right("raw", "")
            else:
                draw_right("smote", "balanced classes: recall up, precision down")
        elif kind in ("links", "remove", "tomek_hold"):
            subtitle.set_text("3. Tomek links: opposite-class pairs that are each other's nearest neighbour are removed")
            alpha = np.ones(len(Z_sm))
            if kind == "remove":
                alpha[removed] = 1 - k / 8
            if kind == "tomek_hold":
                alpha[removed] = 0
            setup_left(f"{len(links)} Tomek link{'s' if len(links) > 1 else ''}, {len(removed)} points removed")
            draw_points(ax, Z_sm, y_sm, alpha=alpha * 0.85, synth_mask=synth_mask_all)
            if kind != "tomek_hold":
                for i, j in links:
                    ax.plot(*zip(Z_sm[i], Z_sm[j]), color=TEXT, lw=2.4, alpha=1 if kind == "links" else 1 - k / 8)
                    ax.scatter(*Z_sm[i], s=260, facecolors="none", edgecolors=TEXT, lw=1.8,
                               alpha=1 if kind == "links" else 1 - k / 8)
            draw_right("tomek" if kind == "tomek_hold" else "smote",
                       "only 2 points removed: almost no change here" if kind == "tomek_hold" else "")
        elif kind in ("axes", "pca", "pca_hold"):
            t = 0 if kind == "axes" else (1 if kind == "pca_hold" else k / 20)
            t = 0.5 - 0.5 * np.cos(np.pi * t)
            subtitle.set_text("4. PCA: rotate onto the principal axes "
                              "(with 15 trade features it also keeps only 6 of them)")
            pts = (Z_tl - t * center) @ rot(t).T
            setup_left("PCA rotation")
            draw_points(ax, pts, y_tl, synth_mask=np.zeros(len(y_tl), bool))
            if kind == "axes":
                for v, ev in zip(V, pca.explained_variance_):
                    ax.annotate("", center + 2.2 * np.sqrt(ev) * v, center,
                                arrowprops=dict(arrowstyle="-|>", color=QBLUE, lw=2.2))
            draw_right("tomek", "")
        else:
            t = 1 if kind == "end" else k / 12
            t = 0.5 - 0.5 * np.cos(np.pi * t)
            subtitle.set_text("5. Rescale every axis to [0, π]: one angle per qubit")
            pts = (1 - t) * P_final + t * S_final
            setup_left("angles in [0, π]²")
            ax.add_patch(plt.Rectangle((0, 0), np.pi, np.pi, fill=False, ec=QBLUE, lw=1.5, ls="--", alpha=t))
            draw_points(ax, pts, y_tl, synth_mask=np.zeros(len(y_tl), bool))
            draw_right("tomek", "")
        return []

    anim = FuncAnimation(fig, update, frames=len(timeline), interval=100, blit=False)
    OUT.parent.mkdir(exist_ok=True)
    anim.save(OUT, writer=PillowWriter(fps=10))
    print("wrote", OUT, "| raw/smote/tomek (recall, precision):",
          {s: (round(v[1], 2), round(v[2], 2)) for s, v in stages.items()}, "| removed:", len(removed))


if __name__ == "__main__":
    main()
