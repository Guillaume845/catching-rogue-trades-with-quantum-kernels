"""Animation: a stream of synthetic trades scored live by the Q-OCSVM.

The detector (bandwidth 0.7, the value picked most often on validation in the
benchmark) is trained once on 2,000 unlabeled trades. Its alert threshold is
also label-free: the 97th percentile of the training scores, i.e. "flag the
3 % most unusual trades", which is what we did on the real data. New trades
then arrive one by one. Each is placed on a 2D map (kernel PCA of the same
quantum kernel) and coloured by its anomaly score; when it crosses the
threshold it lights up and the ground-truth family appears, so you can see
which weak signals the model catches and which ones it misses.

The stream is generated with 6 % anomalies (twice the training rate) so that
every family shows up a few times in a short animation.

Usage: ``python simulation/make_trade_stream.py`` -> ``figures/trade_stream.gif``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.decomposition import KernelPCA

from qfraud.detectors import KernelOCSVM
from qfraud.features import TradeFeaturizer
from qfraud.kernels import QuantumKernel
from qfraud.preprocessing import Preprocessor
from qfraud.synthetic_trades import FAMILIES, FAMILY_LABELS, generate_trades

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "trade_stream.gif"
N_STREAM = 400
PER_FRAME = 3
FAMILY_COLORS = dict(zip(FAMILIES, ["#257de0", "#f47230", "#00b894", "#ee7fac", "#f2a600", "#6a4ce2"]))


def main(bandwidth: float = 0.7, seed: int = 7):
    train = generate_trades(n_trades=2000, anomaly_rate=0.03, seed=seed)
    stream = generate_trades(n_trades=N_STREAM, anomaly_rate=0.06, seed=seed + 1)

    feat = TradeFeaturizer().fit(train)
    prep = Preprocessor(6, seed=seed).fit(feat.transform(train))
    Z_tr = prep.transform(feat.transform(train))
    Z_st = prep.transform(feat.transform(stream))

    kernel = QuantumKernel(bandwidth=bandwidth)
    det = KernelOCSVM(kernel, nu=0.05).fit(Z_tr)
    s_tr, s_st = det.score(Z_tr), det.score(Z_st)
    thr = np.quantile(s_tr, 0.97)

    kpca = KernelPCA(2, kernel="precomputed").fit(kernel(Z_tr))
    E_tr = kpca.transform(kernel(Z_tr))
    E_st = kpca.transform(kernel(Z_st, Z_tr))

    lo, hi = np.quantile(s_tr, 0.02), np.quantile(np.r_[s_tr, s_st], 0.995)
    norm = plt.Normalize(lo, hi)
    cmap = plt.get_cmap("viridis")
    fam = stream["family"].to_numpy()
    flagged = s_st >= thr

    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(12.5, 5.8), dpi=80)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1, 0.13], wspace=0.62, hspace=0.3)
    ax = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axt = fig.add_subplot(gs[1, :])
    axt.axis("off")

    ax.scatter(E_tr[:, 0], E_tr[:, 1], s=6, c="#c8c8c8", lw=0, label="training trades (no labels)")
    pad = 0.08 * (E_tr.max(0) - E_tr.min(0))
    allE = np.r_[E_tr, E_st]
    ax.set_xlim(allE[:, 0].min() - pad[0], allE[:, 0].max() + pad[0])
    ax.set_ylim(allE[:, 1].min() - pad[1], allE[:, 1].max() + pad[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Live trades on the quantum-kernel map (kernel PCA)")
    pts = ax.scatter([], [], s=22, c=[], cmap=cmap, norm=norm, edgecolors="none", zorder=3)
    rings = ax.scatter([], [], s=150, facecolors="none", edgecolors="#d62728", lw=1.6, zorder=4)
    cb = fig.colorbar(pts, ax=ax, fraction=0.04, pad=0.015)
    cb.set_label("anomaly score (red line = alert threshold)", fontsize=8.5)
    cb.ax.axhline(thr, color="#d62728", lw=2)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    labels = []

    names = [FAMILY_LABELS[f] for f in FAMILIES]
    bars = axb.barh(names, np.zeros(len(FAMILIES)), color=[FAMILY_COLORS[f] for f in FAMILIES])
    axb.set_xlim(0, 1)
    axb.invert_yaxis()
    axb.set_xlabel("share of each family caught so far")
    axb.set_title("Recall by weak-signal family")
    counts = [axb.text(0.98, i, "", va="center", ha="right", fontsize=9) for i in range(len(FAMILIES))]
    summary = axb.text(0.0, -0.2, "", transform=axb.transAxes, fontsize=9)
    ticker = axt.text(0.0, 0.5, "", family="monospace", fontsize=9.5, va="center", color="#191919")

    n_frames = N_STREAM // PER_FRAME + 12

    def update(frame):
        n = min(N_STREAM, (frame + 1) * PER_FRAME)
        pts.set_offsets(E_st[:n])
        pts.set_array(s_st[:n])
        f_idx = np.where(flagged[:n])[0]
        rings.set_offsets(E_st[f_idx] if len(f_idx) else np.empty((0, 2)))
        for t in labels:
            t.remove()
        labels.clear()
        for k, i in enumerate(f_idx[-2:]):
            txt = FAMILY_LABELS[fam[i]] if fam[i] != "normal" else "false alarm"
            col = FAMILY_COLORS.get(fam[i], "#555555")
            offset = (10, 14) if k == len(f_idx[-2:]) - 1 else (10, -18)
            labels.append(ax.annotate(txt, E_st[i], xytext=offset, textcoords="offset points", fontsize=9,
                                      color=col, weight="bold", zorder=5,
                                      bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85)))
        for j, f in enumerate(FAMILIES):
            seen = fam[:n] == f
            caught = (seen & flagged[:n]).sum()
            bars[j].set_width(caught / seen.sum() if seen.sum() else 0)
            counts[j].set_text(f"{caught}/{seen.sum()}")
        tp = (flagged[:n] & (fam[:n] != "normal")).sum()
        summary.set_text(f"trades seen: {n}    alerts: {flagged[:n].sum()}    true anomalies among alerts: {tp}")
        r = stream.iloc[n - 1]
        status = "ALERT" if flagged[n - 1] else "ok"
        ticker.set_text(
            f"#{n:3d} {r['product']:<16} {r.trader_country[:13]:>13} > {r.portfolio_country[:13]:<13} "
            f"{r.local_input_hour:4.1f}h {r.notional_eur / 1e6:8.1f}M EUR  mat {int(r.maturity_days):5d}d  "
            f"delay {int(r.booking_delay_days):3d}d  edited {'Y' if r.modified_by_other else 'N'}  "
            f"score {s_st[n - 1]:+.2f} [{status}]")
        return pts, rings

    anim = FuncAnimation(fig, update, frames=n_frames, interval=70, blit=False)
    OUT.parent.mkdir(exist_ok=True)
    anim.save(OUT, writer=PillowWriter(fps=14))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
