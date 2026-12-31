# tests/test_gradcheck.py
import numpy as np
import pandas as pd
import pytest

from ML_objective import L2LogisticObjective
from ML_optimizer import run_optimizer
from ML_pulsar_final import fit_transform_fold


def finite_diff_grad(obj: L2LogisticObjective, theta: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """中心有限差分计算数值梯度。"""
    num_g = np.zeros_like(theta)
    for j in range(theta.size):
        step = np.zeros_like(theta)
        step[j] = eps
        num_g[j] = (obj.loss(theta + step) - obj.loss(theta - step)) / (2.0 * eps)
    return num_g


@pytest.mark.parametrize("l2", [0.0, 1e-2, 1e-1])
def test_logistic_gradcheck(l2: float):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(50, 8))
    y = rng.integers(0, 2, size=50).astype(np.float64)
    theta = rng.normal(scale=0.3, size=9)

    obj = L2LogisticObjective(X, y, l2=l2)
    g_ana = obj.grad(theta)
    g_num = finite_diff_grad(obj, theta)
    rel_err = np.linalg.norm(g_ana - g_num) / max(np.linalg.norm(g_ana) + np.linalg.norm(g_num), 1e-12)
    assert rel_err < 1e-7, f"gradcheck failed (l2={l2}): rel_err={rel_err:.2e}"


def test_bias_not_regularized():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(40, 5))
    y = rng.integers(0, 2, size=40).astype(np.float64)
    theta = rng.normal(scale=0.5, size=6)
    l2 = 10.0

    obj0 = L2LogisticObjective(X, y, l2=0.0)
    obj1 = L2LogisticObjective(X, y, l2=l2)
    expected_reg = 0.5 * l2 * float(theta[:-1] @ theta[:-1])

    assert np.isclose(obj1.loss(theta) - obj0.loss(theta), expected_reg, rtol=1e-12, atol=1e-12)
    assert np.isclose(obj1.grad(theta)[-1], obj0.grad(theta)[-1], atol=1e-12)
    assert np.allclose(obj1.grad(theta)[:-1] - obj0.grad(theta)[:-1], l2 * theta[:-1], rtol=1e-12, atol=1e-12)


def test_batch_gd_matches_reference():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.3, size=200) > 0).astype(np.float64)
    obj = L2LogisticObjective(X, y, l2=0.05)
    theta_star, j_star = obj.solve_reference()

    res = run_optimizer(
        obj,
        name="batch_gd",
        algo="sgd",
        batch_size=None,
        lr=0.5,
        max_epochs=2000,
        grad_tol=1e-6,
        record_history=False,
    )
    assert res.converged
    assert abs(res.final_loss - j_star) < 1e-8
    assert np.linalg.norm(res.theta - theta_star) < 1e-4


def test_adam_approaches_reference():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.3, size=200) > 0).astype(np.float64)
    obj = L2LogisticObjective(X, y, l2=0.05)
    _, j_star = obj.solve_reference()

    res = run_optimizer(
        obj,
        name="adam",
        algo="adam",
        batch_size=64,
        lr=0.05,
        lr_decay=0.05,
        max_epochs=120,
        seed=42,
        record_history=False,
    )
    assert res.final_loss - j_star < 1e-2


def test_fit_transform_fold_no_leakage():
    rng = np.random.default_rng(7)
    n_tr, n_va = 40, 15
    flux = rng.exponential(scale=1e-9, size=n_tr + n_va)
    norm = rng.normal(size=n_tr + n_va)
    df = pd.DataFrame({
        "const": np.ones(n_tr + n_va),
        "flux": flux,
        "flux_dup": flux * 2.0,
        "norm": norm,
    })
    df_tr = df.iloc[:n_tr].copy()
    df_va = df.iloc[n_tr:].copy()
    df_va_extreme = df_va.copy()
    df_va_extreme["norm"] = df_va_extreme["norm"] * 1000.0 + 1e6
    df_va_extreme["flux"] = df_va_extreme["flux"] * 1e5

    X_tr_1, _, info_1 = fit_transform_fold(df_tr, [df_va], use_log_scale=True, corr_cutoff=0.9)
    X_tr_2, _, info_2 = fit_transform_fold(df_tr, [df_va_extreme], use_log_scale=True, corr_cutoff=0.9)

    assert "const" in info_1["zero_var"]
    assert info_1["keep_cols"] == info_2["keep_cols"]
    assert info_1["log_cols"] == info_2["log_cols"]
    assert np.allclose(X_tr_1, X_tr_2, atol=1e-12)
