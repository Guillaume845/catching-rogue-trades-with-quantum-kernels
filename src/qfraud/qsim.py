"""A tiny batched statevector simulator.

Everything in this project runs on at most ~12 qubits, so the simplest and
fastest option is to keep a batch of statevectors in a NumPy array of shape
``(N, 2**n)`` and apply gates with reshapes and ``einsum``.

Convention: qubit ``q`` is bit ``q`` of the basis index (little-endian), the
same convention as Qiskit. This is checked against Qiskit in the tests.
"""

from __future__ import annotations

import numpy as np

H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)


def zero_state(n_samples: int, n_qubits: int) -> np.ndarray:
    """Return ``n_samples`` copies of ``|0...0>``."""
    psi = np.zeros((n_samples, 2**n_qubits), dtype=complex)
    psi[:, 0] = 1.0
    return psi


def basis_bits(n_qubits: int) -> np.ndarray:
    """Bits of every basis index, shape ``(2**n, n)``; column q is bit q."""
    idx = np.arange(2**n_qubits)
    return ((idx[:, None] >> np.arange(n_qubits)[None, :]) & 1).astype(np.int8)


def apply_1q(psi: np.ndarray, gate: np.ndarray, qubit: int) -> np.ndarray:
    """Apply a one-qubit gate to every state of the batch.

    ``gate`` is either a single ``(2, 2)`` matrix or one matrix per sample,
    with shape ``(N, 2, 2)``.
    """
    n_samples, dim = psi.shape
    low = 2**qubit
    high = dim // (2 * low)
    view = psi.reshape(n_samples, high, 2, low)
    if gate.ndim == 2:
        out = np.einsum("ab,nxby->nxay", gate, view)
    else:
        out = np.einsum("nab,nxby->nxay", gate, view)
    return out.reshape(n_samples, dim)


def apply_hadamard_all(psi: np.ndarray, n_qubits: int) -> np.ndarray:
    """Apply a Hadamard gate on every qubit."""
    for q in range(n_qubits):
        psi = apply_1q(psi, H, q)
    return psi


def ry(theta: np.ndarray | float) -> np.ndarray:
    """``R_Y(theta) = exp(-i theta Y / 2)``, vectorised over ``theta``."""
    theta = np.asarray(theta, dtype=float)
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    gate = np.empty(theta.shape + (2, 2), dtype=complex)
    gate[..., 0, 0], gate[..., 0, 1] = c, -s
    gate[..., 1, 0], gate[..., 1, 1] = s, c
    return gate


def rz(theta: np.ndarray | float) -> np.ndarray:
    """``R_Z(theta) = exp(-i theta Z / 2)``, vectorised over ``theta``."""
    theta = np.asarray(theta, dtype=float)
    gate = np.zeros(theta.shape + (2, 2), dtype=complex)
    gate[..., 0, 0] = np.exp(-0.5j * theta)
    gate[..., 1, 1] = np.exp(0.5j * theta)
    return gate


def cz_ring_phases(n_qubits: int) -> np.ndarray:
    """Diagonal of a ring of CZ gates (q, q+1 mod n), as a vector of +-1.

    For two qubits the ring is a single CZ; for one qubit it is the identity.
    """
    bits = basis_bits(n_qubits)
    if n_qubits < 2:
        return np.ones(2**n_qubits)
    pairs = [(q, (q + 1) % n_qubits) for q in range(n_qubits)]
    if n_qubits == 2:
        pairs = [(0, 1)]
    parity = np.zeros(2**n_qubits, dtype=int)
    for a, b in pairs:
        parity += bits[:, a] * bits[:, b]
    return np.where(parity % 2 == 0, 1.0, -1.0)
