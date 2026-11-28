"""Animation: variational quantum clustering (version 3) learning its clusters.

Three Gaussian blobs in R^3 plus a handful of outliers, encoded on 3 qubits.
At every L-BFGS-B iteration we redraw: the points coloured by the cluster
whose state they are closest to (faded when no cluster claims them, which is
exactly the anomaly score), the cost going down, and the fidelity matrix
F_ic = |<phi_c|psi_i>|^2 sorted by true blob, with the outliers at the bottom.

Usage: ``python simulation/make_vqc_animation.py`` -> ``figures/vqc_training.gif``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

from qfraud.vqc import VariationalClusterer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "vqc_training.gif"
COLORS = np.array(["#2e86de", "#e17055", "#00a8a8"])


def main(seed: int = 2):
    X, y = make_blobs(90, centers=3, n_features=3, cluster_std=0.9, random_state=seed)
    rng = np.random.default_rng(seed)
    lo, hi = X.min(0), X.max(0)
    outliers = rng.uniform(lo - 2, hi + 2, size=(40, 3))
    d = np.min(np.linalg.norm(outliers[:, None] - X[None], axis=-1), axis=1)
    outliers = outliers[np.argsort(-d)[:6]]  # keep the six farthest from every blob
    X = np.r_[X, outliers]
    y = np.r_[y, np.full(6, -1)]
    # angles in [0, pi/2]: the encoding applies R_Y(2x), so [0, pi] would wrap around
    angles = MinMaxScaler((0, np.pi / 2)).fit_transform(X)

    frames = []
    model = VariationalClusterer(n_qubits=3, n_clusters=3, n_layers=2, version="v3", maxiter=120, seed=seed)
    model.fit(angles, callback=lambda F, c: frames.append((F.copy(), c)))

    P = PCA(2).fit_transform(X)
    order = np.r_[np.argsort(y[y >= 0], kind="stable"), np.where(y < 0)[0]]
    costs = [c for _, c in frames]

    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(12, 4), dpi=80, gridspec_kw={"width_ratios": [1.3, 1, 0.7]})
    fig.subplots_adjust(wspace=0.35, left=0.03, right=0.97, top=0.85, bottom=0.14)
    sc = a0.scatter(P[:, 0], P[:, 1], s=30, c="grey")
    a0.scatter(P[y < 0, 0], P[y < 0, 1], s=140, facecolors="none", edgecolors="black", lw=1.2, label="outliers")
    a0.legend(loc="lower right", frameon=False, fontsize=8)
    a0.set_xticks([])
    a0.set_yticks([])
    (line,) = a1.plot([], [], color="#333333")
    dot = a1.scatter([], [], color="#d62728", zorder=3)
    a1.set_xlim(0, len(frames))
    a1.set_ylim(min(costs) * 0.9, max(costs) * 1.05)
    a1.set_yscale("log")
    a1.set_xlabel("L-BFGS-B iteration")
    a1.set_title("cost")
    im = a2.imshow(frames[0][0][order], aspect="auto", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    a2.axhline(len(order) - 6.5, color="white", lw=1)
    a2.set_xticks(range(3))
    a2.set_xticklabels([f"$\\phi_{c}$" for c in range(3)])
    a2.set_yticks([])
    a2.set_ylabel("points (sorted by blob, outliers last)")
    a2.set_title(r"$F_{ic}=|\langle\phi_c|\psi_i\rangle|^2$")
    fig.colorbar(im, ax=a2, fraction=0.08)
    title = fig.suptitle("")

    def update(k):
        F, c = frames[k]
        conf = F.max(axis=1)
        rgba = plt.matplotlib.colors.to_rgba_array(COLORS[F.argmax(axis=1)])
        rgba[:, 3] = 0.15 + 0.85 * np.clip(conf, 0, 1)
        sc.set_facecolors(rgba)
        sc.set_edgecolors("none")
        a0.set_title("points coloured by closest cluster state\n(faded = unclaimed = suspicious)", fontsize=10)
        line.set_data(range(k + 1), costs[: k + 1])
        dot.set_offsets([[k, c]])
        im.set_data(F[order])
        title.set_text(f"Variational quantum clustering, version 3 (3 qubits)  iteration {k}")
        return sc, line, dot, im

    idx = list(range(len(frames))) + [len(frames) - 1] * 15
    anim = FuncAnimation(fig, lambda i: update(idx[i]), frames=len(idx), interval=80)
    OUT.parent.mkdir(exist_ok=True)
    anim.save(OUT, writer=PillowWriter(fps=12))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
