"""Exponential concentration of the ZZ fidelity kernel.

We measure the spread of the off-diagonal kernel values as the number of
qubits grows, for several depths and angle bandwidths. When every value
crowds around the same number, the Gram matrix is close to the identity plus
a constant, and a kernel method has nothing left to learn from (Thanasilp et
al., 2022). For comparison, Haar-random states give a mean of 1/d and a
variance of (d - 1) / (d^2 (d + 1)), with d = 2^n.

Output: ``results/kernel_concentration.csv``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from qfraud.data import trades
from qfraud.kernels import QuantumKernel, off_diagonal
from qfraud.preprocessing import Preprocessor

ROOT = Path(__file__).resolve().parents[1]
QUBITS = list(range(2, 13))
REPS = [1, 2]
BANDWIDTHS = [1.0, 0.5, 0.2, 0.1]


def concentration() -> pd.DataFrame:
    ds = trades(n=1500, seed=0)
    idx = np.arange(len(ds.y))
    X, _ = ds.features(idx, [])
    rows = []
    rng = np.random.default_rng(0)
    sample = rng.choice(len(X), 300, replace=False)
    for n in QUBITS:
        Z, _ = Preprocessor(n).fit_resample(X)
        Z = Z[sample]
        for reps in REPS:
            for c in BANDWIDTHS:
                off = off_diagonal(QuantumKernel(reps=reps, bandwidth=c)(Z))
                rows.append(dict(n_qubits=n, reps=reps, bandwidth=c, mean=off.mean(), var=off.var(),
                                 q05=np.quantile(off, 0.05), q95=np.quantile(off, 0.95)))
        d = 2**n
        rows.append(dict(n_qubits=n, reps=0, bandwidth=np.nan, mean=1 / d, var=(d - 1) / (d**2 * (d + 1)),
                         q05=np.nan, q95=np.nan))
        print("concentration", n, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    (ROOT / "results").mkdir(exist_ok=True)
    concentration().to_csv(ROOT / "results" / "kernel_concentration.csv", index=False)
