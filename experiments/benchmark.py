"""Main benchmark: quantum versus classical kernels, unsupervised and supervised.

For every dataset and every seed:

* unsupervised detectors are fitted on the training split without labels:
  the Q-OCSVM with the plain ZZ map used in the project (no tuning), the
  Q-OCSVM with a tuned angle bandwidth, the RBF one-class SVM with a tuned
  width (same grid size), Isolation Forest, and the
  pseudo-label hybrid (tuned Q-OCSVM, then a random forest);
* supervised models get SMOTE-Tomek on the training split: QSVM and RBF SVM
  (same grid size), and a random forest.

Hyperparameters and thresholds are chosen on the validation split, metrics
are computed once on the test split. Results go to ``results/benchmark.csv``.

Usage: ``python experiments/benchmark.py [--seeds 5] [--datasets trades breast_cancer]``
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from qfraud.data import LOADERS
from qfraud.detectors import (IsolationForestDetector, KernelOCSVM, KernelSVC, PseudoLabelRF,
                              RandomForest)
from qfraud.evaluation import (best_f1_threshold, ranking_metrics, recall_at_budget, split_indices,
                               threshold_metrics)
from qfraud.kernels import QuantumKernel, RBFKernel, median_heuristic_gamma
from qfraud.preprocessing import Preprocessor

ROOT = Path(__file__).resolve().parents[1]
N_QUBITS = 6
NU = 0.05
BANDWIDTHS = [0.1, 0.2, 0.4, 0.7, 1.0]
REPS = [1]
GAMMA_FACTORS = np.geomspace(1 / 10, 10, 5)
SVC_BANDWIDTHS = [0.2, 0.5, 1.0]
SVC_GAMMA_FACTORS = [0.2, 1.0, 5.0]
CS = [1.0, 10.0]


def pick_best(candidates, fit_score, y_val):
    """Fit every candidate, keep the one with the best validation AP."""
    best, best_ap, best_sval = None, -1.0, None
    for cand in candidates:
        model, s_val = fit_score(cand)
        ap = average_precision_score(y_val, s_val)
        if ap > best_ap:
            best, best_ap, best_sval = model, ap, s_val
    return best, best_sval


def evaluate(name, model, s_val, s_test, y_val, y_test, budget, groups):
    thr = best_f1_threshold(y_val, s_val)
    row = {"model": name, "config": model.describe() if hasattr(model, "describe") else name}
    row.update(ranking_metrics(y_test, s_test))
    row.update(threshold_metrics(y_test, s_test, thr))
    row.update(recall_at_budget(y_test, s_test, budget, groups))
    return row


def run_seed(dataset: str, seed: int) -> list[dict]:
    ds = LOADERS[dataset](seed)
    sp = split_indices(ds.y, seed)
    X_tr, (X_va, X_te) = ds.features(sp.train, [sp.val, sp.test])
    y_tr, y_va, y_te = ds.y[sp.train], ds.y[sp.val], ds.y[sp.test]
    groups = None if ds.family is None else ds.family[sp.test]
    budget = float(y_tr.mean())
    rows = []

    # ---------------- unsupervised: no label touches the training step -------
    prep = Preprocessor(N_QUBITS, seed=seed).fit(X_tr)
    Z_tr, Z_va, Z_te = prep.transform(X_tr), prep.transform(X_va), prep.transform(X_te)

    def fit_score_unsup(model):
        model.fit(Z_tr)
        return model, model.score(Z_va)

    def add(name, model, s_val):
        rows.append(evaluate(name, model, s_val, model.score(Z_te), y_va, y_te, budget, groups))

    plain = KernelOCSVM(QuantumKernel(reps=1, bandwidth=1.0), nu=NU)
    add("Q-OCSVM, plain ZZ map", *fit_score_unsup(plain))

    q_cands = [KernelOCSVM(QuantumKernel(reps=r, bandwidth=c), nu=NU) for c in BANDWIDTHS for r in REPS]
    q_best, s = pick_best(q_cands, fit_score_unsup, y_va)
    add("Q-OCSVM, tuned bandwidth", q_best, s)

    g0 = median_heuristic_gamma(Z_tr)
    r_cands = [KernelOCSVM(RBFKernel(g0 * f), nu=NU) for f in GAMMA_FACTORS]
    r_best, s = pick_best(r_cands, fit_score_unsup, y_va)
    add("RBF OCSVM, tuned width", r_best, s)

    add("Isolation Forest", *fit_score_unsup(IsolationForestDetector(seed=seed)))

    hybrid = PseudoLabelRF(KernelOCSVM(q_best.kernel, nu=NU), flag_rate=0.05, seed=seed)
    add("Q-OCSVM pseudo-labels + RF", *fit_score_unsup(hybrid))

    # ---------------- supervised: SMOTE-Tomek on the training split only -----
    prep_s = Preprocessor(N_QUBITS, resample="smote_tomek", seed=seed)
    Zs_tr, ys_tr = prep_s.fit_resample(X_tr, y_tr)
    Zs_va, Zs_te = prep_s.transform(X_va), prep_s.transform(X_te)

    def fit_score_sup(model):
        model.fit(Zs_tr, ys_tr)
        return model, model.score(Zs_va)

    def add_s(name, model, s_val):
        rows.append(evaluate(name, model, s_val, model.score(Zs_te), y_va, y_te, budget, groups))

    qs = [KernelSVC(QuantumKernel(reps=1, bandwidth=c), C=C) for c in SVC_BANDWIDTHS for C in CS]
    add_s("QSVM (supervised)", *pick_best(qs, fit_score_sup, y_va))
    g0s = median_heuristic_gamma(Zs_tr)
    rs = [KernelSVC(RBFKernel(g0s * f), C=C) for f in SVC_GAMMA_FACTORS for C in CS]
    add_s("RBF SVM (supervised)", *pick_best(rs, fit_score_sup, y_va))
    add_s("Random forest (supervised)", *fit_score_sup(RandomForest(seed=seed)))

    for r in rows:
        r.update(dataset=dataset, seed=seed)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--datasets", nargs="+", default=["trades", "breast_cancer"])
    args = ap.parse_args()

    out = ROOT / "results" / "benchmark.csv"
    out.parent.mkdir(exist_ok=True)
    rows = []
    for dataset in args.datasets:
        for seed in range(args.seeds):
            t0 = time.perf_counter()
            rows += run_seed(dataset, seed)
            print(f"{dataset} seed {seed} done in {time.perf_counter() - t0:.1f}s", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
