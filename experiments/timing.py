"""Compute time of every model of the benchmark, on one split of the synthetic trades.

Each model is fitted on the training split (1,500 trades) and scores the test
split (900 trades) with one fixed configuration (the one chosen most often on
validation in the benchmark), so the times do not include the hyperparameter
search. Times are wall-clock medians over 3 repeats on the machine running the
script; quantum kernels are simulated exactly with NumPy.

For the quantum kernels we also count the kernel entries a quantum computer
would have to estimate (distinct training pairs, plus test-by-training pairs
when the kernel model scores the test trades)
and turn that into an order of magnitude of hardware time, assuming
``SHOTS`` shots per entry and ``SHOTS_PER_SECOND`` shots per second. These two
numbers are assumptions, not measurements.

Usage: ``python experiments/timing.py`` -> ``results/timing.csv``, ``results/timing_summary.md``
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from qfraud.data import LOADERS
from qfraud.detectors import (IsolationForestDetector, KernelOCSVM, KernelSVC, PseudoLabelRF,
                              RandomForest)
from qfraud.evaluation import split_indices
from qfraud.kernels import QuantumKernel, RBFKernel, median_heuristic_gamma
from qfraud.preprocessing import Preprocessor

ROOT = Path(__file__).resolve().parents[1]
N_QUBITS = 6
NU = 0.05
REPEATS = 3
SHOTS = 10_000            # enough to resolve differences of about 0.01 between entries
SHOTS_PER_SECOND = 5_000  # rough throughput of a current cloud device, an assumption


def timed(make, X_fit, y_fit, X_score):
    times = []
    for _ in range(REPEATS):
        model = make()
        t0 = time.perf_counter()
        model.fit(X_fit) if y_fit is None else model.fit(X_fit, y_fit)
        model.score(X_score)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main(seed: int = 0):
    ds = LOADERS["trades"](seed)
    sp = split_indices(ds.y, seed)
    X_tr, (X_va, X_te) = ds.features(sp.train, [sp.val, sp.test])
    y_tr = ds.y[sp.train]

    prep = Preprocessor(N_QUBITS, seed=seed).fit(X_tr)
    Z_tr, Z_te = prep.transform(X_tr), prep.transform(X_te)
    prep_s = Preprocessor(N_QUBITS, resample="smote_tomek", seed=seed)
    Zs_tr, ys_tr = prep_s.fit_resample(X_tr, y_tr)
    Zs_te = prep_s.transform(X_te)
    g0, g0s = median_heuristic_gamma(Z_tr), median_heuristic_gamma(Zs_tr)

    n, m, ns = len(Z_tr), len(Z_te), len(Zs_tr)
    unsup_entries = n * (n - 1) // 2 + m * n
    sup_entries = ns * (ns - 1) // 2 + m * ns

    models = [
        ("Q-OCSVM, plain ZZ map", lambda: KernelOCSVM(QuantumKernel(bandwidth=1.0), nu=NU), False, unsup_entries),
        ("Q-OCSVM, tuned bandwidth", lambda: KernelOCSVM(QuantumKernel(bandwidth=0.7), nu=NU), False, unsup_entries),
        ("RBF OCSVM, tuned width", lambda: KernelOCSVM(RBFKernel(g0), nu=NU), False, None),
        ("Isolation Forest", lambda: IsolationForestDetector(seed=seed), False, None),
        ("Q-OCSVM pseudo-labels + RF",
         lambda: PseudoLabelRF(KernelOCSVM(QuantumKernel(bandwidth=0.7), nu=NU), seed=seed), False,
         n * (n - 1) // 2),  # the random forest scores new trades without the kernel
        ("QSVM (supervised)", lambda: KernelSVC(QuantumKernel(bandwidth=0.5), C=10.0), True, sup_entries),
        ("RBF SVM (supervised)", lambda: KernelSVC(RBFKernel(g0s), C=10.0), True, None),
        ("Random forest (supervised)", lambda: RandomForest(seed=seed), True, None),
    ]

    rows = []
    for name, make, supervised, entries in models:
        if supervised:
            t = timed(make, Zs_tr, ys_tr, Zs_te)
        else:
            t = timed(make, Z_tr, None, Z_te)
        hw_hours = None if entries is None else entries * SHOTS / SHOTS_PER_SECOND / 3600
        rows.append(dict(model=name, seconds_laptop=t, kernel_entries=entries, hardware_hours_estimate=hw_hours))
        print(f"{name:30s} {t:7.3f} s", flush=True)

    df = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "timing.csv", index=False)

    lines = [f"**Compute time on the synthetic trades** ({n} training trades, {ns} after SMOTE-Tomek, "
             f"{m} test trades), fit and score, one configuration, median of {REPEATS} runs",
             "", "| Model | Laptop, simulated (s) | Kernel entries | Hardware estimate |", "|---|---|---|---|"]
    for r in rows:
        ent = "" if r["kernel_entries"] is None else f"{r['kernel_entries']:,}"
        hw = "" if r["hardware_hours_estimate"] is None else f"about {r['hardware_hours_estimate'] / 24:.0f} days"
        lines.append(f"| {r['model']} | {r['seconds_laptop']:.2f} | {ent} | {hw} |")
    lines += ["", f"Hardware estimate: {SHOTS:,} shots per kernel entry at {SHOTS_PER_SECOND:,} shots per second, "
              "an order of magnitude only."]
    (out / "timing_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out / "timing_summary.md")


if __name__ == "__main__":
    main()
