"""Datasets used in the experiments.

* ``breast_cancer``: the Wisconsin diagnostic set (569 tumours) used for the
  four-model benchmark of the project. The anomaly class is **malignant**.
  Careful: scikit-learn encodes malignant as 0 and benign as 1.
* ``trades``: the synthetic trading desk of :mod:`qfraud.synthetic_trades`.

Each loader returns a :class:`Dataset` whose ``featurize`` method is fitted
on the training rows only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from .features import TradeFeaturizer
from .synthetic_trades import TradeConfig, generate_trades

@dataclass
class Dataset:
    name: str
    raw: object  # array or DataFrame
    y: np.ndarray
    family: np.ndarray | None = None
    featurize: Callable = field(default=None, repr=False)

    def features(self, train_idx: np.ndarray, other_idx: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
        """Fit the featurizer on ``train_idx`` and transform every index set."""
        if self.featurize is None:
            X = np.asarray(self.raw, dtype=float)
            return X[train_idx], [X[i] for i in other_idx]
        return self.featurize(self.raw, train_idx, other_idx)


def breast_cancer() -> Dataset:
    d = load_breast_cancer()
    y = (d.target == 0).astype(int)  # malignant = anomaly
    return Dataset("breast_cancer", d.data, y)


def _featurize_trades(raw: pd.DataFrame, train_idx, other_idx):
    feat = TradeFeaturizer().fit(raw.iloc[train_idx])
    return feat.transform(raw.iloc[train_idx]), [feat.transform(raw.iloc[i]) for i in other_idx]


def trades(n: int = 3000, anomaly_rate: float = 0.03, intensity: float = 1.0, seed: int = 0) -> Dataset:
    df = generate_trades(TradeConfig(n_trades=n, anomaly_rate=anomaly_rate, intensity=intensity, seed=seed))
    return Dataset("trades", df, df["is_anomaly"].to_numpy(), df["family"].to_numpy(), _featurize_trades)


LOADERS = {"breast_cancer": lambda seed: breast_cancer(),
           "trades": lambda seed: trades(seed=seed)}
