"""Preprocessing pipeline: imputation, scaling, rebalancing, PCA, RFE.

This is the order we argued for in the project report:

1. SMOTE then Tomek links (supervised only): SMOTE creates synthetic frauds
   between existing ones, Tomek links then clean the boundary SMOTE blurred.
2. PCA after rebalancing, so the principal axes are not dominated by the
   majority class.
3. RFE last, to pick the most useful components (it is the expensive step).

Quantum models need one feature per qubit and angles in a bounded range, so
the last step rescales every component to ``[0, pi]``.
"""

from __future__ import annotations

import numpy as np
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler


class Preprocessor:
    """Fit on training data, then map any data to ``n_components`` angles.

    Parameters
    ----------
    n_components:
        Output dimension (the number of qubits for the quantum models).
    resample:
        ``None``, ``"smote"`` or ``"smote_tomek"``. Only applied in
        :meth:`fit_resample` and only when labels are given.
    rfe:
        If true, PCA keeps ``2 * n_components`` axes and a random-forest RFE
        keeps the best ``n_components`` of them (needs labels).
    pca:
        If false, skip PCA (the input must already have ``n_components``
        columns, or RFE must be on).
    """

    def __init__(self, n_components: int = 6, resample: str | None = None, rfe: bool = False,
                 pca: bool = True, seed: int = 0):
        self.n_components = n_components
        self.resample = resample
        self.rfe = rfe
        self.pca = pca
        self.seed = seed

    def _resampler(self, y: np.ndarray):
        k = int(min(5, np.bincount(y.astype(int)).min() - 1))
        if k < 1:
            return None
        smote = SMOTE(k_neighbors=k, random_state=self.seed)
        if self.resample == "smote":
            return smote
        if self.resample == "smote_tomek":
            return SMOTETomek(smote=smote, random_state=self.seed)
        raise ValueError(self.resample)

    def fit_resample(self, X: np.ndarray, y: np.ndarray | None = None):
        """Fit every step on ``(X, y)`` and return the transformed training set.

        When resampling is on, the returned set contains the synthetic points
        and the cleaned labels; otherwise it is ``X`` transformed and ``y``.
        """
        self.imputer_ = SimpleImputer(strategy="median").fit(X)
        self.scaler_ = StandardScaler().fit(self.imputer_.transform(X))
        Z = self.scaler_.transform(self.imputer_.transform(X))

        if self.resample is not None and y is not None:
            sampler = self._resampler(np.asarray(y))
            if sampler is not None:
                Z, y = sampler.fit_resample(Z, y)

        if self.pca:
            n_pca = min(Z.shape[1], 2 * self.n_components if self.rfe else self.n_components)
            self.pca_ = PCA(n_components=n_pca, random_state=self.seed).fit(Z)
            Z = self.pca_.transform(Z)
        else:
            self.pca_ = None

        if self.rfe:
            if y is None:
                raise ValueError("RFE needs labels")
            rf = RandomForestClassifier(n_estimators=100, random_state=self.seed, n_jobs=-1)
            self.rfe_ = RFE(rf, n_features_to_select=self.n_components).fit(Z, y)
            Z = self.rfe_.transform(Z)
        else:
            self.rfe_ = None

        self.angles_ = MinMaxScaler(feature_range=(0.0, np.pi)).fit(Z)
        return self.angles_.transform(Z), (None if y is None else np.asarray(y))

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "Preprocessor":
        self.fit_resample(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(self.imputer_.transform(X))
        if self.pca_ is not None:
            Z = self.pca_.transform(Z)
        if self.rfe_ is not None:
            Z = self.rfe_.transform(Z)
        return self.angles_.transform(Z)
