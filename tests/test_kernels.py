import numpy as np
import pytest

from qfraud.kernels import QuantumKernel, RBFKernel, sample_shots, zz_states


@pytest.mark.parametrize("n_qubits", [2, 3, 5])
@pytest.mark.parametrize("reps", [1, 2])
@pytest.mark.parametrize("entanglement", ["linear", "full", "circular"])
def test_zz_states_match_qiskit(n_qubits, reps, entanglement):
    pytest.importorskip("qiskit")
    from qiskit.circuit.library import zz_feature_map
    from qiskit.quantum_info import Statevector

    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, size=(4, n_qubits))
    ours = zz_states(X, reps=reps, entanglement=entanglement)
    fmap = zz_feature_map(n_qubits, reps=reps, entanglement=entanglement)
    for x, psi in zip(X, ours):
        ref = Statevector(fmap.assign_parameters(x)).data
        # equal up to a global phase
        overlap = np.abs(np.vdot(ref, psi))
        assert overlap == pytest.approx(1.0, abs=1e-10)
        assert np.allclose(np.abs(ref), np.abs(psi), atol=1e-10)


def test_states_are_normalised():
    X = np.random.default_rng(1).uniform(0, np.pi, size=(10, 6))
    psi = zz_states(X, reps=2)
    assert np.allclose(np.linalg.norm(psi, axis=1), 1.0)


def test_quantum_kernel_is_a_valid_gram_matrix():
    X = np.random.default_rng(2).uniform(0, np.pi, size=(40, 4))
    K = QuantumKernel(reps=2)(X)
    assert np.allclose(K, K.T)
    assert np.allclose(np.diag(K), 1.0)
    assert np.all(K >= -1e-12) and np.all(K <= 1 + 1e-12)
    assert np.linalg.eigvalsh(K).min() > -1e-9


def test_rectangular_kernel_matches_square_block():
    X = np.random.default_rng(3).uniform(0, np.pi, size=(12, 3))
    k = QuantumKernel(reps=1, bandwidth=0.5)
    assert np.allclose(k(X[:5], X), k(X)[:5])


def test_bandwidth_zero_gives_constant_kernel():
    X = np.random.default_rng(4).uniform(0, np.pi, size=(6, 3))
    # angles all zero: every point maps to the same state, but the (pi - x)
    # products of the ZZ terms do not vanish, so the kernel is constant one
    assert np.allclose(QuantumKernel(bandwidth=0.0)(X), 1.0)


def test_shot_noise_is_unbiased():
    K = np.full((3, 3), 0.3)
    np.fill_diagonal(K, 1.0)
    rng = np.random.default_rng(0)
    est = np.mean([sample_shots(K, 200, rng, symmetric=True) for _ in range(400)], axis=0)
    assert np.allclose(est, K, atol=0.01)


def test_rbf_kernel():
    X = np.array([[0.0, 0.0], [1.0, 0.0]])
    K = RBFKernel(gamma=0.5)(X)
    assert K[0, 1] == pytest.approx(np.exp(-0.5))
