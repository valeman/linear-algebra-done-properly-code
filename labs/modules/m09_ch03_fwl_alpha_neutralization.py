"""Module 09: Frisch-Waugh-Lovell Alpha Neutralization via QR/SVD.

Companion executable laboratory for Chapter 3 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Verifies the Frisch-Waugh-Lovell (FWL) theorem using orthogonal projection
M_X = I - Q_X Q_X^T computed via thin QR: regressing residualized returns on
factor-neutralized alpha signals reproduces the exact multi-factor OLS
coefficients and residuals while eliminating factor-exposure bias.
"""
from __future__ import annotations

import numpy as np


def project_out_qr(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply orthogonal complement projector M_X = I - Q_X Q_X^T via thin QR."""
    Q_X, _ = np.linalg.qr(X, mode="reduced")
    return M - Q_X @ (Q_X.T @ M)


def main() -> None:
    rng = np.random.default_rng(42)
    n, p_factors, q_alphas = 250, 6, 3

    # Correlated risk factors X and alpha signals Z with nontrivial factor loading
    X = rng.standard_normal((n, p_factors))
    loading = rng.standard_normal((p_factors, q_alphas)) * 0.8
    Z = X @ loading + rng.standard_normal((n, q_alphas))

    beta_true = np.array([1.2, -0.8, 0.5, 0.9, -0.4, 0.7])
    gamma_true = np.array([0.35, -0.25, 0.50])
    noise = 0.2 * rng.standard_normal(n)
    y = X @ beta_true + Z @ gamma_true + noise

    # 1. Full joint multi-factor OLS on [X, Z] via SVD-backed lstsq
    XZ = np.hstack([X, Z])
    theta_full, _, _, _ = np.linalg.lstsq(XZ, y, rcond=None)
    gamma_full = theta_full[p_factors:]
    resid_full = y - XZ @ theta_full

    # 2. Two-sided FWL via QR orthogonalization
    Z_tilde = project_out_qr(X, Z)
    y_tilde = project_out_qr(X, y)
    gamma_fwl, _, _, _ = np.linalg.lstsq(Z_tilde, y_tilde, rcond=None)
    resid_fwl = y_tilde - Z_tilde @ gamma_fwl

    # 3. One-sided FWL (idempotence & symmetry M_X^T M_X = M_X)
    gamma_one_sided, _, _, _ = np.linalg.lstsq(Z_tilde, y, rcond=None)

    # 4. Naive un-neutralized regression suffers omitted-variable factor bias
    gamma_naive, _, _, _ = np.linalg.lstsq(Z, y, rcond=None)

    # Verify exact algebraic identities
    neutrality_err = float(np.linalg.norm(X.T @ Z_tilde, ord="fro"))
    coef_err_two = float(np.linalg.norm(gamma_fwl - gamma_full))
    coef_err_one = float(np.linalg.norm(gamma_one_sided - gamma_full))
    resid_err = float(np.linalg.norm(resid_fwl - resid_full))
    naive_bias = float(np.linalg.norm(gamma_naive - gamma_full))

    assert neutrality_err < 1e-12
    assert coef_err_two < 1e-12
    assert coef_err_one < 1e-12
    assert resid_err < 1e-12
    assert naive_bias > 0.2

    print(
        f"[m09] FWL neutrality ||X^T Z_tilde||_F={neutrality_err:.2e}, "
        f"coef_err(two-sided)={coef_err_two:.2e}, coef_err(one-sided)={coef_err_one:.2e}"
    )
    print(
        f"[m09] Residual identity err={resid_err:.2e} | "
        f"Naive omitted-factor bias ||gamma_naive - gamma_full||_2={naive_bias:.4f}"
    )


if __name__ == "__main__":
    main()
