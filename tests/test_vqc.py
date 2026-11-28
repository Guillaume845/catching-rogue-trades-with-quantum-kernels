import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from qfraud.vqc import BermejoOrusClustering, VariationalClusterer, encode, variational_unitary
from qfraud.vqc.bermejo_orus import product_ry_states


def _numeric_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = eps
        g[i] = (f(x + e) - f(x - e)) / (2 * eps)
    return g


def test_product_states_match_qiskit():
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    theta = np.array([0.3, 1.2, 2.5])
    qc = QuantumCircuit(3)
    for j, t in enumerate(theta):
        qc.ry(t, j)
    assert np.allclose(Statevector(qc).data.real, product_ry_states(theta[None])[0])


def test_encode_and_unitary_match_qiskit():
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    n = 3
    rng = np.random.default_rng(0)
    x = rng.uniform(0, np.pi, n)
    theta = rng.normal(size=(2, n, 3))
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.ry(x[q], q)
    for q in range(n):
        qc.cz(q, (q + 1) % n)
    for q in range(n):
        qc.ry(2 * x[q], q)
    for layer in theta:
        for q in range(n):
            qc.ry(layer[q, 0], q)
            qc.rz(layer[q, 1], q)
            qc.ry(layer[q, 2], q)
        for q in range(n):
            qc.cz(q, (q + 1) % n)
    ours = variational_unitary(theta, n) @ encode(x[None])[0]
    ref = Statevector(qc).data
    assert np.abs(np.vdot(ref, ours)) == pytest.approx(1.0, abs=1e-10)


def test_variational_unitary_is_unitary():
    V = variational_unitary(np.random.default_rng(1).normal(size=(2, 3, 3)), 3)
    assert np.allclose(V.conj().T @ V, np.eye(8), atol=1e-12)


def test_bermejo_orus_gradient():
    X, _ = make_blobs(12, centers=3, n_features=3, random_state=0)
    m = BermejoOrusClustering(n_qubits=2)
    m.D_ = np.linalg.norm(X[:, None] - X[None], axis=-1)
    rng = np.random.default_rng(0)
    a = rng.standard_normal((3, 4))
    m.anchors_ = a / np.linalg.norm(a, axis=1, keepdims=True)
    x = rng.uniform(0, 2 * np.pi, 24)
    _, g = m._cost_grad(x)
    assert np.allclose(g, _numeric_grad(lambda z: m._cost_grad(z)[0], x), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("version", ["v2", "v3"])
def test_improved_vqc_gradient(version):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, size=(15, 3))
    m = VariationalClusterer(n_qubits=3, n_clusters=2, n_layers=1, version=version, knn=3, prune=0.1, maxiter=0)
    m.fit(X)
    x = m.x_ + rng.normal(0, 0.1, m.x_.shape)
    _, g = m._cost_grad(x)
    num = _numeric_grad(lambda z: m._cost_grad(z)[0], x)
    assert np.allclose(g, num, rtol=1e-4, atol=1e-6)


def test_bermejo_orus_clusters_blobs():
    X, y = make_blobs(60, centers=3, n_features=3, cluster_std=1.0, random_state=42)
    # the cost has many local minima: check the typical run, not a single one
    aris = [adjusted_rand_score(y, BermejoOrusClustering(n_qubits=2, maxiter=30, seed=s).fit(X).labels_)
            for s in range(5)]
    assert np.median(aris) > 0.7
