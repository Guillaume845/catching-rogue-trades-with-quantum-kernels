import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from qfraud.detectors import KernelOCSVM, PseudoLabelRF, quantum_ocsvm
from qfraud.evaluation import best_f1_threshold, recall_at_budget, split_indices
from qfraud.features import FEATURE_NAMES, TradeFeaturizer
from qfraud.kernels import RBFKernel
from qfraud.preprocessing import Preprocessor
from qfraud.synthetic_trades import FAMILIES, generate_trades


@pytest.fixture(scope="module")
def trades():
    return generate_trades(n_trades=3000, anomaly_rate=0.03, seed=0)


def test_generator_shape_and_labels(trades):
    assert len(trades) == 3000
    assert trades["is_anomaly"].sum() == 90
    counts = trades.loc[trades.is_anomaly == 1, "family"].value_counts()
    assert set(counts.index) == set(FAMILIES)
    assert counts.min() == counts.max() == 15


def test_generator_is_reproducible():
    a = generate_trades(n_trades=200, seed=3)
    b = generate_trades(n_trades=200, seed=3)
    assert a.equals(b)


def test_each_family_breaks_its_own_rule(trades):
    """Every planted anomaly is visible in the field it is supposed to touch."""
    f = trades.set_index("family")
    normal = f.loc["normal"]
    assert f.loc["night_booking", "local_input_hour"].max() < normal["local_input_hour"].min()
    assert f.loc["absurd_maturity", "maturity_days"].min() > normal["maturity_days"].max()
    assert f.loc["back_dated", "booking_delay_days"].min() > normal["booking_delay_days"].max()
    assert (f.loc["third_party_edit", "modified_by_other"] == 1).all()
    rare = f.loc["rare_cross_border"]
    assert (rare["trader_country"] != rare["portfolio_country"]).all()


def test_featurizer(trades):
    X = TradeFeaturizer().fit_transform(trades)
    assert X.shape == (3000, len(FEATURE_NAMES))
    assert np.isfinite(X).all()
    # the rare pairs must look rare
    rarity = X[:, FEATURE_NAMES.index("pair_rarity")]
    rare = (trades["family"] == "rare_cross_border").to_numpy()
    assert rarity[rare].mean() > rarity[~rare].mean() + 1


def test_preprocessor_maps_to_angles(trades):
    X = TradeFeaturizer().fit_transform(trades)
    Z, _ = Preprocessor(n_components=4).fit_resample(X)
    assert Z.shape == (3000, 4)
    assert Z.min() >= -1e-9 and Z.max() <= np.pi + 1e-9


def test_preprocessor_resampling_balances_classes(trades):
    X = TradeFeaturizer().fit_transform(trades)
    y = trades["is_anomaly"].to_numpy()
    Z, y_res = Preprocessor(n_components=4, resample="smote_tomek", rfe=True).fit_resample(X, y)
    assert Z.shape[1] == 4
    assert 0.4 < y_res.mean() <= 0.5


def test_qocsvm_beats_chance_on_trades(trades):
    X = TradeFeaturizer().fit_transform(trades)
    y = trades["is_anomaly"].to_numpy()
    Z, _ = Preprocessor(n_components=6).fit_resample(X)
    det = quantum_ocsvm(bandwidth=0.3).fit(Z[:2000])
    assert roc_auc_score(y[2000:], det.score(Z[2000:])) > 0.6


def test_pseudo_label_pipeline_runs(trades):
    X = TradeFeaturizer().fit_transform(trades)
    Z, _ = Preprocessor(n_components=4).fit_resample(X)
    model = PseudoLabelRF(KernelOCSVM(RBFKernel(1.0))).fit(Z[:1000])
    s = model.score(Z[1000:1500])
    assert s.shape == (500,) and (0 <= s).all() and (s <= 1).all()


def test_split_and_threshold_helpers():
    y = np.array([0] * 90 + [1] * 10)
    sp = split_indices(y, seed=0)
    assert len(set(sp.train) | set(sp.val) | set(sp.test)) == 100
    assert y[sp.test].sum() == 3
    s = np.r_[np.zeros(90), np.ones(10)]
    assert best_f1_threshold(y, s) == 1.0
    out = recall_at_budget(y, s, 0.1, groups=np.array(["n"] * 90 + ["a"] * 10))
    assert out["recall_at_budget"] == 1.0 and out["recall_a"] == 1.0
