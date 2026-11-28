"""Evaluation protocol.

The rules, applied to every model in this repo:

* data are split into train / validation / test (50 / 20 / 30, stratified),
  and the split is repeated with 5 different seeds;
* unsupervised detectors are trained on the training split **without
  labels**, contaminated with whatever anomalies it contains;
* the validation labels are used only to pick hyperparameters (same grid
  size for the quantum and the classical kernel) and the decision threshold;
* the test split is touched once, at the end. Reported numbers are means
  over seeds with a 95 % confidence interval.

Threshold-free metrics (average precision, ROC AUC) come first; F1 and MCC
are reported at the threshold chosen on validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def split_indices(y: np.ndarray, seed: int, val: float = 0.2, test: float = 0.3) -> Split:
    idx = np.arange(len(y))
    train_val, test_idx = train_test_split(idx, test_size=test, stratify=y, random_state=seed)
    train_idx, val_idx = train_test_split(train_val, test_size=val / (1 - test), stratify=y[train_val],
                                          random_state=seed)
    return Split(train_idx, val_idx, test_idx)


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold maximising F1 on (validation) scores."""
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[int(np.nanargmax(f1[:-1]))]) if len(t) else float(np.median(s))


def threshold_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    pred = (s >= thr).astype(int)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "flag_rate": float(pred.mean()),
    }


def ranking_metrics(y: np.ndarray, s: np.ndarray) -> dict:
    return {"ap": average_precision_score(y, s), "auroc": roc_auc_score(y, s)}


def recall_at_budget(y: np.ndarray, s: np.ndarray, budget: float, groups: np.ndarray | None = None) -> dict:
    """Flag the top ``budget`` fraction; recall overall and per group (anomaly family)."""
    k = max(1, int(round(budget * len(s))))
    flagged = np.zeros(len(s), dtype=bool)
    flagged[np.argsort(-s)[:k]] = True
    out = {"recall_at_budget": flagged[y == 1].mean() if y.sum() else np.nan}
    if groups is not None:
        for g in np.unique(groups[y == 1]):
            m = groups == g
            out[f"recall_{g}"] = flagged[m].mean()
    return out


def summarize(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    """Mean and 95 % confidence half-width (normal approximation) over seeds."""
    g = df.groupby(by)[metrics]
    mean, std, n = g.mean(), g.std(ddof=1), g.count()
    ci = 1.96 * std / np.sqrt(n)
    out = mean.copy()
    for m in metrics:
        out[m + "_ci"] = ci[m]
    return out.reset_index()


def fmt(mean: float, ci: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} ± {ci:.{digits}f}"
