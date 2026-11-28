"""Variational quantum clustering, first version (Bermejo and Orus, 2023).

Ported from Stanislas Mischler's notebook (``notebooks/03_vqc_clustering_original.ipynb``,
reproduced with his permission). The algorithm and the choices below are his;
this module only rewrites the cost with NumPy and an analytic gradient so it
runs in seconds instead of minutes.

Each point i gets its own vector of angles theta_i (one per qubit) and the
state ``|psi_i> = R_Y(theta_i1) x ... x R_Y(theta_in) |0...0>``. The k cluster
anchors ``|phi_c>`` are random real unit vectors, frozen during training.
With F_ic = |<psi_i|phi_c>|^2 the cost is

    C(theta) = sum_c f_c^T D f_c + lambda sum_i (sum_c F_ic - 1)^2,

where D is the matrix of Euclidean distances between the original points.
The first term is a soft k-means: two far-apart points pay a lot if they are
both strongly attached to the same anchor. The penalty stops the trivial
solution F = 0.

Because the angles are free per point, this version is transductive: it
clusters the training points but cannot score a new point.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from ..qsim import basis_bits


def product_ry_states(theta: np.ndarray) -> np.ndarray:
    """Real amplitudes of ``R_Y(theta_1) x ... x R_Y(theta_n) |0>``, shape ``(N, 2**n)``."""
    theta = np.atleast_2d(theta)
    n = theta.shape[1]
    bits = basis_bits(n).astype(bool)
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    amp = np.ones((theta.shape[0], 2**n))
    for j in range(n):
        amp *= np.where(bits[None, :, j], s[:, j : j + 1], c[:, j : j + 1])
    return amp


def product_ry_jacobian(theta: np.ndarray) -> np.ndarray:
    """``d amp / d theta_ij``, shape ``(N, n, 2**n)``."""
    theta = np.atleast_2d(theta)
    N, n = theta.shape
    bits = basis_bits(n).astype(bool)
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    jac = np.empty((N, n, 2**n))
    for j in range(n):
        amp = np.ones((N, 2**n))
        for q in range(n):
            if q == j:
                factor = np.where(bits[None, :, q], 0.5 * c[:, q : q + 1], -0.5 * s[:, q : q + 1])
            else:
                factor = np.where(bits[None, :, q], s[:, q : q + 1], c[:, q : q + 1])
            amp *= factor
        jac[:, j, :] = amp
    return jac


class BermejoOrusClustering:
    """Transductive variational clustering with per-point angles."""

    def __init__(self, n_qubits: int = 2, n_clusters: int = 3, lam: float = 10.0, maxiter: int = 30,
                 seed: int = 42):
        self.n_qubits = n_qubits
        self.n_clusters = n_clusters
        self.lam = lam
        self.maxiter = maxiter
        self.seed = seed

    def _cost_grad(self, flat: np.ndarray):
        N, n = self.D_.shape[0], self.n_qubits
        theta = flat.reshape(N, n)
        amp = product_ry_states(theta)
        a = amp @ self.anchors_.T  # (N, k), real
        F = a**2
        DF = self.D_ @ F
        total = F.sum(axis=1) - 1.0
        cost = float(np.sum(F * DF) + self.lam * np.sum(total**2))
        dF = 2.0 * DF + 2.0 * self.lam * total[:, None]  # dC/dF_ic
        da = dF * 2.0 * a  # dC/da_ic
        jac = product_ry_jacobian(theta)  # (N, n, d)
        # dC/dtheta_ij = sum_c da_ic * <phi_c| d amp_i / d theta_ij>
        grad = np.einsum("ic,cd,ijd->ij", da, self.anchors_, jac)
        return cost, grad.ravel()

    def fit(self, X: np.ndarray, callback=None) -> "BermejoOrusClustering":
        """Cluster the rows of ``X``. ``callback(F, cost)`` is called after each iteration."""
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=float)
        self.D_ = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
        anchors = rng.standard_normal((self.n_clusters, 2**self.n_qubits))
        self.anchors_ = anchors / np.linalg.norm(anchors, axis=1, keepdims=True)
        theta0 = rng.uniform(0, 2 * np.pi, size=X.shape[0] * self.n_qubits)
        self.history_ = []

        def _cb(xk):
            F = self._fidelities(xk)
            c, _ = self._cost_grad(xk)
            self.history_.append(c)
            if callback is not None:
                callback(F, c)

        if callback is not None:
            callback(self._fidelities(theta0), self._cost_grad(theta0)[0])
        res = minimize(self._cost_grad, theta0, jac=True, method="L-BFGS-B",
                       options={"maxiter": self.maxiter}, callback=_cb)
        self.theta_ = res.x.reshape(X.shape[0], self.n_qubits)
        self.cost_ = float(res.fun)
        self.F_ = self._fidelities(res.x)
        return self

    def _fidelities(self, flat: np.ndarray) -> np.ndarray:
        amp = product_ry_states(flat.reshape(-1, self.n_qubits))
        return (amp @ self.anchors_.T) ** 2

    @property
    def labels_(self) -> np.ndarray:
        return self.F_.argmax(axis=1)

    @property
    def anomaly_score_(self) -> np.ndarray:
        """``1 - max_c F_ic``: a point that no anchor claims is suspicious."""
        return 1.0 - self.F_.max(axis=1)
