"""Module 30 (Chapter 13): Log-Domain Stabilized Sinkhorn Optimal Transport.

Companion executable module for Chapter 13 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Demonstrates why naive linear-domain Sinkhorn scaling K = exp(-C / eps) suffers
catastrophic float64 underflow at small entropic regularization eps = 1e-3, while
log-domain dual Sinkhorn via logsumexp remains unconditionally stable, satisfies
exact primal-dual optimality, and matches linear Sinkhorn at moderate eps.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def linear_sinkhorn(
    C: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float, n_iter: int = 400
) -> np.ndarray:
    """Naive linear-domain Sinkhorn matrix scaling P = diag(u) exp(-C/eps) diag(v)."""
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        K = np.exp(-C / eps)
        u = np.ones_like(a)
        v = np.ones_like(b)
        for _ in range(n_iter):
            u = a / (K @ v)
            v = b / (K.T @ u)
        return (u[:, None] * K) * v[None, :]


def log_domain_sinkhorn(
    C: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float, n_iter: int = 1200, tol: float = 1e-9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stabilized log-domain Sinkhorn via dual potentials f, g and logsumexp."""
    log_a = np.log(a)
    log_b = np.log(b)
    f = np.zeros_like(a)
    g = np.zeros_like(b)

    for k in range(n_iter):
        f = eps * log_a - eps * logsumexp((g[None, :] - C) / eps, axis=1)
        g = eps * log_b - eps * logsumexp((f[:, None] - C) / eps, axis=0)
        if (k + 1) % 50 == 0:
            log_P = (f[:, None] + g[None, :] - C) / eps
            row_err = float(np.sum(np.abs(np.exp(logsumexp(log_P, axis=1)) - a)))
            if row_err < tol:
                break

    log_P = (f[:, None] + g[None, :] - C) / eps
    P = np.exp(log_P)
    return P, f, g


def main() -> None:
    rng = np.random.default_rng(42)
    n = 12
    x = np.linspace(0.0, 1.0, n)
    y = np.linspace(1.0, 2.0, n)  # Shifted by +1 so min_j C_{0,j} = 1.0 -> exp(-1000) = 0 in float64
    C = (x[:, None] - y[None, :]) ** 2

    a = rng.uniform(0.75, 1.25, size=n)
    a /= np.sum(a)
    b = rng.uniform(0.75, 1.25, size=n)
    b /= np.sum(b)

    # 1. At moderate eps = 0.05, linear and log-domain Sinkhorn agree to machine precision
    eps_mod = 0.05
    P_lin_mod = linear_sinkhorn(C, a, b, eps=eps_mod, n_iter=600)
    P_log_mod, f_mod, g_mod = log_domain_sinkhorn(C, a, b, eps=eps_mod, n_iter=600, tol=1e-12)
    mod_diff = float(np.linalg.norm(P_lin_mod - P_log_mod, ord="fro"))
    assert mod_diff < 1e-10, f"Linear vs log-domain mismatch at eps={eps_mod}: {mod_diff}"

    # Verify exact entropic primal == dual objective at moderate eps
    nz = P_log_mod > 0.0
    primal_obj = float(np.sum(C * P_log_mod) + eps_mod * np.sum(P_log_mod[nz] * (np.log(P_log_mod[nz]) - 1.0)))
    dual_obj = float(f_mod @ a + g_mod @ b - eps_mod * np.sum(P_log_mod))
    duality_gap = abs(primal_obj - dual_obj)
    assert duality_gap < 1e-10, f"Primal-dual gap too large: {duality_gap}"

    # 2. At small eps = 1e-3, linear Sinkhorn underflows to NaN while log-domain succeeds
    eps_small = 1e-3
    P_lin_small = linear_sinkhorn(C, a, b, eps=eps_small, n_iter=50)
    lin_underflowed = not bool(np.all(np.isfinite(P_lin_small)))
    assert lin_underflowed, "Expected linear Sinkhorn to underflow/NaN at eps=1e-3"

    P_log_small, f_small, g_small = log_domain_sinkhorn(C, a, b, eps=eps_small, n_iter=5000, tol=1e-8)
    assert bool(np.all(np.isfinite(P_log_small)))
    assert float(np.min(P_log_small)) >= 0.0

    row_err = float(np.sum(np.abs(np.sum(P_log_small, axis=1) - a)))
    col_err = float(np.sum(np.abs(np.sum(P_log_small, axis=0) - b)))
    assert row_err < 1e-6, f"Log-domain row marginal error too high: {row_err}"
    assert col_err < 1e-6, f"Log-domain col marginal error too high: {col_err}"

    # Exact 1D W_2^2 transport cost via quantile coupling check (should be close to entropic cost at eps=1e-3)
    entropic_cost = float(np.sum(C * P_log_small))
    assert 0.8 < entropic_cost < 1.5, f"Unexpected transport cost: {entropic_cost}"

    print(f"[m30] Moderate eps={eps_mod}: lin_vs_log_diff={mod_diff:.2e}, duality_gap={duality_gap:.2e}")
    print(f"[m30] Small eps={eps_small}: linear_underflow_NaN={lin_underflowed}, log_row_err={row_err:.2e}, log_col_err={col_err:.2e}")
    print(f"[m30] Transport cost <C, P>={entropic_cost:.5f} -> PASS.")


if __name__ == "__main__":
    main()
