"""Variational quantum clustering as a fraud detector.

Same setting as section 4.3 of the report (200 points, 10 anomalies, 6 qubits
after PCA, k = 3 clusters, score 1 - max_c F_ic), here on synthetic trades so
that we know which points are anomalies. Every method clusters the 200 points
without labels. The detection threshold is chosen on a random half of the
points and F1 is computed on the other half, so the threshold never sees the
anomalies it is scored on. Repeated on 5 independent subsamples.

Output: ``results/vqc_eval.csv``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from qfraud.data import trades
from qfraud.detectors import KMeansDistance
from qfraud.evaluation import best_f1_threshold, threshold_metrics
from qfraud.vqc import BermejoOrusClustering, VariationalClusterer

ROOT = Path(__file__).resolve().parents[1]
N, N_ANOM, N_QUBITS = 200, 10, 6


def subsample(seed: int):
    ds = trades(n=N, anomaly_rate=N_ANOM / N, seed=100 + seed)
    X, _ = ds.features(np.arange(N), [])
    Z = PCA(N_QUBITS, random_state=seed).fit_transform(StandardScaler().fit_transform(X))
    return Z, ds.y


def scores(Z: np.ndarray, seed: int) -> dict:
    # angles in [0, pi/2]: the encoding applies R_Y(2x), so [0, pi] would wrap around
    angles = MinMaxScaler((0, np.pi / 2)).fit_transform(Z)
    return {
        "VQC v1 (Bermejo-Orus)": BermejoOrusClustering(N_QUBITS, 3, lam=10, maxiter=30, seed=seed)
        .fit(Z).anomaly_score_,
        "VQC v3": VariationalClusterer(N_QUBITS, 3, n_layers=2, version="v3", maxiter=150, seed=seed)
        .fit(angles).score(angles),
        "k-means distance": KMeansDistance(3, seed=seed).fit(Z).score(Z),
    }


def run(seeds: int = 5) -> pd.DataFrame:
    rows = []
    for seed in range(seeds):
        Z, y = subsample(seed)
        idx = np.arange(len(y))
        for method, s in scores(Z, seed).items():
            for half in range(4):
                a, b = train_test_split(idx, test_size=0.5, stratify=y, random_state=1000 * seed + half)
                row = dict(seed=seed, half=half, method=method, ap=average_precision_score(y, s))
                row.update(threshold_metrics(y[b], s[b], best_f1_threshold(y[a], s[a])))
                rows.append(row)
        print("vqc seed", seed, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    (ROOT / "results").mkdir(exist_ok=True)
    run().to_csv(ROOT / "results" / "vqc_eval.csv", index=False)
