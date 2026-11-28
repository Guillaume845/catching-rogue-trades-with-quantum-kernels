"""Anomaly detectors and classifiers with one common interface.

Every model exposes ``fit(X, y=None)`` and ``score(X)``, where a higher score
means "more suspicious". Unsupervised detectors ignore ``y`` in ``fit``.

The one-class SVM solves (Schoelkopf et al., 2001)

    min_{alpha}  1/2 sum_ij alpha_i alpha_j K(x_i, x_j)
    s.t.         0 <= alpha_i <= 1 / (nu N),   sum_i alpha_i = 1,

so it only sees the data through the Gram matrix K. Plugging in a quantum
kernel changes nothing in the optimisation: the quantum computer would only
be used to estimate similarities.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import SVC, OneClassSVM

from .kernels import QuantumKernel, RBFKernel


class KernelOCSVM:
    """One-class SVM on a precomputed (quantum or classical) kernel."""

    def __init__(self, kernel, nu: float = 0.05):
        self.kernel = kernel
        self.nu = nu

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "KernelOCSVM":
        self.X_train_ = np.asarray(X)
        self.model_ = OneClassSVM(kernel="precomputed", nu=self.nu)
        self.model_.fit(self.kernel(self.X_train_))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        K = self.kernel(np.asarray(X), self.X_train_)
        return -self.model_.decision_function(K)

    def describe(self) -> str:
        return f"OCSVM[{self.kernel.describe()}, nu={self.nu}]"


class KernelSVC:
    """Supervised SVM on a precomputed kernel (the QSVM when the kernel is quantum)."""

    def __init__(self, kernel, C: float = 1.0, class_weight: str | None = "balanced"):
        self.kernel = kernel
        self.C = C
        self.class_weight = class_weight

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KernelSVC":
        self.X_train_ = np.asarray(X)
        self.model_ = SVC(kernel="precomputed", C=self.C, class_weight=self.class_weight)
        self.model_.fit(self.kernel(self.X_train_), y)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.model_.decision_function(self.kernel(np.asarray(X), self.X_train_))

    def describe(self) -> str:
        return f"SVC[{self.kernel.describe()}, C={self.C}]"


class IsolationForestDetector:
    def __init__(self, n_estimators: int = 300, seed: int = 0):
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, X, y=None):
        self.model_ = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed).fit(X)
        return self

    def score(self, X):
        return -self.model_.score_samples(X)

    def describe(self) -> str:
        return "IsolationForest"


class KMeansDistance:
    """Distance to the nearest k-means centroid (the k-means baseline of the report)."""

    def __init__(self, n_clusters: int = 3, seed: int = 0):
        self.n_clusters = n_clusters
        self.seed = seed

    def fit(self, X, y=None):
        self.model_ = KMeans(self.n_clusters, n_init=10, random_state=self.seed).fit(X)
        return self

    def score(self, X):
        return self.model_.transform(X).min(axis=1)

    def describe(self) -> str:
        return f"kmeans(k={self.n_clusters})"


class RandomForest:
    def __init__(self, n_estimators: int = 300, seed: int = 0):
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, X, y):
        self.model_ = RandomForestClassifier(
            n_estimators=self.n_estimators, class_weight="balanced", random_state=self.seed, n_jobs=-1
        ).fit(X, y)
        return self

    def score(self, X):
        return self.model_.predict_proba(X)[:, 1]

    def describe(self) -> str:
        return "RandomForest"


class PseudoLabelRF:
    """Self-supervised hybrid: a one-class model labels, a random forest learns.

    The one-class detector is fitted without labels, the top ``flag_rate``
    fraction of the training set (by anomaly score) becomes the pseudo-fraud
    class, and a random forest is trained on these pseudo-labels. The idea in
    the project was to get a sharper decision function than the one-class
    boundary while still never touching a real label.
    """

    def __init__(self, detector, flag_rate: float = 0.05, seed: int = 0):
        self.detector = detector
        self.flag_rate = flag_rate
        self.seed = seed

    def fit(self, X, y=None):
        self.detector.fit(X)
        s = self.detector.score(X)
        pseudo = (s >= np.quantile(s, 1 - self.flag_rate)).astype(int)
        self.rf_ = RandomForest(seed=self.seed).fit(X, pseudo)
        return self

    def score(self, X):
        return self.rf_.score(X)

    def describe(self) -> str:
        return f"PseudoLabelRF[{self.detector.describe()}]"


def quantum_ocsvm(reps: int = 1, bandwidth: float = 1.0, nu: float = 0.05, shots: int | None = None,
                  seed: int = 0) -> KernelOCSVM:
    """Shortcut for the Q-OCSVM."""
    return KernelOCSVM(QuantumKernel(reps=reps, bandwidth=bandwidth, shots=shots, seed=seed), nu=nu)


def rbf_ocsvm(gamma: float, nu: float = 0.05) -> KernelOCSVM:
    return KernelOCSVM(RBFKernel(gamma=gamma), nu=nu)
