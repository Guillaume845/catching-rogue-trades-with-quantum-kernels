"""Quantum and classical kernels.

The quantum kernel is the fidelity kernel of the ZZ feature map of Havlicek et
al. (2019), the same circuit as Qiskit's ``ZZFeatureMap``:

    K(x, x') = |<psi(x)|psi(x')>|^2,   |psi(x)> = U_ZZ(x) |0...0>.

On hardware, each entry would be estimated with the compute-uncompute circuit
``U(x')^dagger U(x)`` and the frequency of the all-zeros outcome. Here we
simulate the statevectors exactly (or add binomial shot noise on purpose).

All gates of one ZZ layer after the Hadamards are diagonal, so a layer is
just "Hadamard on every qubit, then multiply by a phase vector". That makes
the simulation fast enough to build Gram matrices of a few thousand points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances

from .qsim import apply_hadamard_all, basis_bits, zero_state


def entanglement_pairs(n_qubits: int, entanglement: str = "linear") -> list[tuple[int, int]]:
    """Pairs of qubits coupled by a ZZ term, following Qiskit's conventions."""
    if entanglement == "linear":
        return [(i, i + 1) for i in range(n_qubits - 1)]
    if entanglement == "circular":
        pairs = [(i, i + 1) for i in range(n_qubits - 1)]
        if n_qubits > 2:
            pairs = [(n_qubits - 1, 0)] + pairs
        return pairs
    if entanglement == "full":
        return [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
    raise ValueError(f"unknown entanglement {entanglement!r}")


def zz_phases(X: np.ndarray, entanglement: str = "linear") -> np.ndarray:
    """Phase applied to each basis state by one ZZ layer, shape ``(N, 2**n)``.

    Qiskit's layer is ``P(2 x_i)`` on every qubit, then for each coupled pair
    ``CX(i, j) P(2 (pi - x_i)(pi - x_j)) CX(i, j)``. On a basis state ``b`` the
    first part contributes ``2 x_i b_i`` and the second ``2 phi_ij (b_i xor b_j)``.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    n_qubits = X.shape[1]
    bits = basis_bits(n_qubits).astype(float)
    phase = 2.0 * X @ bits.T
    for i, j in entanglement_pairs(n_qubits, entanglement):
        phi = (np.pi - X[:, i]) * (np.pi - X[:, j])
        xor = np.abs(bits[:, i] - bits[:, j])
        phase += 2.0 * phi[:, None] * xor[None, :]
    return phase


def zz_states(X: np.ndarray, reps: int = 1, entanglement: str = "linear") -> np.ndarray:
    """Statevectors ``U_ZZ(x)|0>`` for every row of ``X``, shape ``(N, 2**n)``."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    n_samples, n_qubits = X.shape
    diag = np.exp(1j * zz_phases(X, entanglement))
    psi = zero_state(n_samples, n_qubits)
    for _ in range(reps):
        psi = apply_hadamard_all(psi, n_qubits)
        psi = psi * diag
    return psi


def fidelity_kernel_from_states(A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
    """``K_ij = |<a_i|b_j>|^2`` from two batches of statevectors."""
    B = A if B is None else B
    return np.abs(A.conj() @ B.T) ** 2


def sample_shots(K: np.ndarray, shots: int, rng: np.random.Generator, symmetric: bool) -> np.ndarray:
    """Replace each exact fidelity by a binomial estimate with ``shots`` shots.

    This is what a compute-uncompute circuit returns on an ideal (noise-free)
    device: the empirical frequency of the all-zeros string.
    """
    K = np.clip(K, 0.0, 1.0)
    if not symmetric:
        return rng.binomial(shots, K) / shots
    est = rng.binomial(shots, K) / shots
    upper = np.triu(est, 1)
    return upper + upper.T + np.diag(np.diag(est))


def depolarize(K: np.ndarray, p: float, n_qubits: int) -> np.ndarray:
    """Global depolarising noise on the kernel circuit: ``(1-p) K + p / 2**n``."""
    return (1.0 - p) * K + p / 2**n_qubits


@dataclass
class QuantumKernel:
    """Fidelity kernel of the ZZ feature map, with an angle bandwidth.

    The inputs are expected in ``[0, pi]`` (see :mod:`qfraud.preprocessing`).
    ``bandwidth`` multiplies the angles before encoding, as in Shaydulin and
    Wild (2022): ``bandwidth = 1`` is the plain ZZ map used in the original
    project, smaller values make the kernel wider and fight concentration.
    """

    reps: int = 1
    bandwidth: float = 1.0
    entanglement: str = "linear"
    shots: int | None = None
    seed: int = 0

    def states(self, X: np.ndarray) -> np.ndarray:
        return zz_states(self.bandwidth * np.asarray(X), self.reps, self.entanglement)

    def __call__(self, X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
        A = self.states(X)
        B = A if Y is None else self.states(Y)
        K = fidelity_kernel_from_states(A, B)
        if self.shots is not None:
            rng = np.random.default_rng(self.seed)
            K = sample_shots(K, self.shots, rng, symmetric=Y is None)
        return K

    def describe(self) -> str:
        return f"ZZ(reps={self.reps}, c={self.bandwidth:g})"


@dataclass
class RBFKernel:
    """Gaussian kernel ``exp(-gamma ||x - x'||^2)``."""

    gamma: float = 1.0

    def __call__(self, X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
        Y = X if Y is None else Y
        return np.exp(-self.gamma * euclidean_distances(X, Y, squared=True))

    def describe(self) -> str:
        return f"RBF(gamma={self.gamma:.3g})"


def median_heuristic_gamma(X: np.ndarray) -> float:
    """Label-free RBF width: ``1 / median(||x - x'||^2)``."""
    d2 = euclidean_distances(X, X, squared=True)
    med = np.median(d2[np.triu_indices_from(d2, 1)])
    return 1.0 / max(med, 1e-12)


def off_diagonal(K: np.ndarray) -> np.ndarray:
    """Off-diagonal entries of a square kernel matrix."""
    return K[~np.eye(K.shape[0], dtype=bool)]
