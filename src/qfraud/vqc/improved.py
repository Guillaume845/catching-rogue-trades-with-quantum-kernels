"""Improved variational quantum clustering (versions 2 and 3).

Re-implemented from the description in section 4.3 of the project report;
the design is Stanislas Mischler's, the original code of these two versions
was not kept. The report identifies three structural limits of version 1 and
fixes them:

1. no entanglement: the encoding is now ``R_Y(x)``, a ring of CZ gates, then
   ``R_Y(2x)``, which produces genuinely entangled states that depend
   non-linearly on the input;
2. real amplitudes only: a shared variational block of ``n_layers`` layers of
   ``R_Y R_Z R_Y`` on every qubit followed by a CZ ring adds complex phases,
   and the cluster states are free complex unit vectors;
3. an ill-posed penalty (sum_c F_ic = 1 only holds for a complete orthonormal
   basis): it is replaced by an orthonormality term on the cluster states.

The cost of version 2 is

    C = 1/N sum_i (1 - smax_tau(F_i.))^2  +  1/(2 k^2) || Phi Phi^dagger - I ||_F^2,

with ``smax_tau`` a smooth maximum (log-sum-exp at temperature tau). Version 3
adds two ingredients:

* a similarity term ``1/|E| sum_(i,j) in E (1 - |<psi_i|psi_j>|^2)^2`` over the
  edges of a 5-nearest-neighbour graph of the input points, so that close
  points stay close in Hilbert space;
* pruned training: the 5 % of points farthest from their k-means centroid
  are left out of the coverage and similarity terms, so likely frauds do not
  pull the anchors towards them. They are still scored at the end.

Because the angles of the variational block are shared, the model can score
points it has never seen. Gradients are exact: analytic for the cluster
states and an adjoint sweep for the circuit angles.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from ..qsim import apply_1q, cz_ring_phases, ry, rz, zero_state


def encode(X: np.ndarray) -> np.ndarray:
    """Entangling feature map ``R_Y(2x) . CZ ring . R_Y(x) |0>``, shape ``(N, 2**n)``."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    N, n = X.shape
    psi = zero_state(N, n)
    for q in range(n):
        psi = apply_1q(psi, ry(X[:, q]), q)
    psi = psi * cz_ring_phases(n)
    for q in range(n):
        psi = apply_1q(psi, ry(2.0 * X[:, q]), q)
    return psi


_PAULI_Y = np.array([[0, -1j], [1j, 0]])
_PAULI_Z = np.array([[1, 0], [0, -1]], dtype=complex)


def _full(gate: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    """Matrix of a one-qubit gate acting on ``qubit`` of an ``n``-qubit register."""
    return apply_1q(np.eye(2**n_qubits, dtype=complex), gate, qubit).T


def variational_ops(theta: np.ndarray, n_qubits: int):
    """The block as a list of ``(matrix, generator, parameter index)``, in time order.

    For a rotation ``exp(-i t G / 2)`` the generator is the full matrix of ``G``;
    the CZ rings have no parameter (``None``).
    """
    ring = np.diag(cz_ring_phases(n_qubits)).astype(complex)
    ops, p = [], 0
    for layer in theta:
        for q in range(n_qubits):
            for gate, pauli, angle in ((ry, _PAULI_Y, layer[q, 0]), (rz, _PAULI_Z, layer[q, 1]),
                                       (ry, _PAULI_Y, layer[q, 2])):
                ops.append((_full(gate(angle), q, n_qubits), _full(pauli, q, n_qubits), p))
                p += 1
        ops.append((ring, None, None))
    return ops


def variational_unitary(theta: np.ndarray, n_qubits: int) -> np.ndarray:
    """Matrix ``V`` of the variational block: ``n_layers`` layers of ``R_Y R_Z R_Y``
    on every qubit followed by a ring of CZ gates. ``theta`` has shape
    ``(n_layers, n_qubits, 3)``; the output state for input ``psi`` is ``V @ psi``.
    """
    V = np.eye(2**n_qubits, dtype=complex)
    for M, _, _ in variational_ops(theta, n_qubits):
        V = M @ V
    return V


def _adjoint_theta_grad(theta: np.ndarray, n_qubits: int, W: np.ndarray) -> np.ndarray:
    """Gradient of ``2 Re tr(V(theta) W)``-type costs with respect to every angle.

    If ``dC = 2 Re tr(dV W)``, then for the gate ``m`` with generator ``G``,
    ``dC/dt = Im tr(G A_m W B_m)`` where ``A_m`` is the product of the gates up
    to and including ``m`` and ``B_m`` the product of the gates after it. One
    forward and one backward sweep give every component exactly.
    """
    ops = variational_ops(theta, n_qubits)
    d = 2**n_qubits
    suffix = [np.eye(d, dtype=complex)]
    for M, _, _ in reversed(ops):
        suffix.append(suffix[-1] @ M)
    suffix = suffix[::-1]  # suffix[m] = O_M ... O_{m+1} (gates after position m-1)
    grad = np.zeros(theta.size)
    A = np.eye(d, dtype=complex)
    for m, (M, G, p) in enumerate(ops):
        A = M @ A
        if G is not None:
            grad[p] = np.imag(np.trace(G @ A @ W @ suffix[m + 1]))
    return grad


class VariationalClusterer:
    """Variational quantum clustering, version ``"v2"`` or ``"v3"``."""

    def __init__(self, n_qubits: int = 6, n_clusters: int = 3, n_layers: int = 2, version: str = "v3",
                 tau: float = 0.05, knn: int = 5, prune: float = 0.05, sim_weight: float = 1.0,
                 maxiter: int = 200, seed: int = 0):
        if version not in ("v2", "v3"):
            raise ValueError(version)
        self.n_qubits = n_qubits
        self.n_clusters = n_clusters
        self.n_layers = n_layers
        self.version = version
        self.tau = tau
        self.knn = knn
        self.prune = prune
        self.sim_weight = sim_weight
        self.maxiter = maxiter
        self.seed = seed

    # ----- parameter packing -------------------------------------------------
    def _n_theta(self) -> int:
        return self.n_layers * self.n_qubits * 3

    def _unpack(self, x: np.ndarray):
        p = self._n_theta()
        k, d = self.n_clusters, 2**self.n_qubits
        theta = x[:p].reshape(self.n_layers, self.n_qubits, 3)
        phi = x[p : p + k * d].reshape(k, d) + 1j * x[p + k * d :].reshape(k, d)
        return theta, phi

    # ----- cost and exact gradient ------------------------------------------
    def _cost_grad(self, x: np.ndarray):
        theta, phi = self._unpack(x)
        E = self.encoded_
        N = E.shape[0]
        k = self.n_clusters
        V = variational_unitary(theta, self.n_qubits)
        S = E @ V.T
        r = np.linalg.norm(phi, axis=1, keepdims=True)
        ph = phi / r

        A = S @ ph.conj().T  # a_ic = <phi_c|psi_i>
        F = np.abs(A) ** 2
        z = F / self.tau
        zmax = z.max(axis=1, keepdims=True)
        w = np.exp(z - zmax)
        lse = np.log(w.sum(axis=1, keepdims=True)) + zmax
        w = w / w.sum(axis=1, keepdims=True)
        smax = self.tau * lse[:, 0]

        keep = self.keep_
        n_keep = keep.sum()
        cov_res = (1.0 - smax) * keep
        cost = float(np.sum(cov_res**2) / n_keep)
        dF = (-2.0 * cov_res / n_keep)[:, None] * w  # dC/dF_ic

        M = ph.conj() @ ph.T  # M_ab = <phi_a|phi_b>
        R = M - np.eye(k)
        cost += float(np.sum(np.abs(R) ** 2) / (2 * k**2))

        G_S = (dF * A) @ ph  # dC/d conj(psi_i)
        G_ph = (dF * A.conj()).T @ S + (R.T @ ph) / k**2

        if self.version == "v3" and len(self.edges_):
            i, j = self.edges_[:, 0], self.edges_[:, 1]
            b = np.sum(S[i].conj() * S[j], axis=1)  # <psi_i|psi_j>
            Kij = np.abs(b) ** 2
            n_e = len(self.edges_)
            cost += float(self.sim_weight * np.sum((1.0 - Kij) ** 2) / n_e)
            dK = -2.0 * self.sim_weight * (1.0 - Kij) / n_e
            np.add.at(G_S, i, (dK * b.conj())[:, None] * S[j])
            np.add.at(G_S, j, (dK * b)[:, None] * S[i])

        # chain rule through the normalisation of the cluster states
        alpha = np.real(np.sum(ph.conj() * G_ph, axis=1, keepdims=True))
        G_phi = (G_ph - alpha * ph) / r

        # circuit angles: exact adjoint gradient, with dC = 2 Re tr(dV W)
        W = E.T @ G_S.conj()
        g_theta = _adjoint_theta_grad(theta, self.n_qubits, W)

        grad = np.concatenate([g_theta, 2.0 * G_phi.real.ravel(), 2.0 * G_phi.imag.ravel()])
        return cost, grad

    # ----- public API ----------------------------------------------------------
    def fit(self, X: np.ndarray, callback=None) -> "VariationalClusterer":
        """Train on the rows of ``X`` (angles, one column per qubit).

        ``callback(F, cost)`` receives the fidelity matrix of the training
        points after every optimiser iteration (used by the animation).
        """
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_qubits:
            raise ValueError("X must have one column per qubit")
        rng = np.random.default_rng(self.seed)
        N = X.shape[0]
        self.encoded_ = encode(X)

        self.keep_ = np.ones(N, dtype=bool)
        self.edges_ = np.zeros((0, 2), dtype=int)
        if self.version == "v3":
            km = KMeans(self.n_clusters, n_init=10, random_state=self.seed).fit(X)
            dist = km.transform(X).min(axis=1)
            n_drop = int(round(self.prune * N))
            if n_drop:
                self.keep_[np.argsort(dist)[-n_drop:]] = False
            nn = NearestNeighbors(n_neighbors=self.knn + 1).fit(X)
            _, idx = nn.kneighbors(X)
            edges = {(min(a, b), max(a, b)) for a in range(N) for b in idx[a, 1:]
                     if self.keep_[a] and self.keep_[b]}
            self.edges_ = np.array(sorted(edges), dtype=int).reshape(-1, 2)

        d = 2**self.n_qubits
        theta0 = rng.normal(0.0, 0.3, self._n_theta())
        phi0 = rng.standard_normal((self.n_clusters, d)) + 1j * rng.standard_normal((self.n_clusters, d))
        x0 = np.concatenate([theta0, phi0.real.ravel(), phi0.imag.ravel()])
        self.history_ = []

        def _cb(xk):
            c, _ = self._cost_grad(xk)
            self.history_.append(c)
            if callback is not None:
                self.x_ = xk
                callback(self.fidelities(X), c)

        if callback is not None:
            self.x_ = x0
            callback(self.fidelities(X), self._cost_grad(x0)[0])
        res = minimize(self._cost_grad, x0, jac=True, method="L-BFGS-B",
                       options={"maxiter": self.maxiter}, callback=_cb)
        self.x_ = res.x
        self.cost_ = float(res.fun)
        return self

    def fidelities(self, X: np.ndarray) -> np.ndarray:
        """``F_ic = |<phi_c|psi(x_i)>|^2`` for new or training points."""
        theta, phi = self._unpack(self.x_)
        S = encode(X) @ variational_unitary(theta, self.n_qubits).T
        ph = phi / np.linalg.norm(phi, axis=1, keepdims=True)
        return np.abs(S @ ph.conj().T) ** 2

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.fidelities(X).argmax(axis=1)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score ``1 - max_c F_ic``."""
        return 1.0 - self.fidelities(X).max(axis=1)
