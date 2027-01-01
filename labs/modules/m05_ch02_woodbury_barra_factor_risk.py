"""Module 05: Woodbury Identity for O(nk^2) Barra Factor Risk Inversion.

Companion executable laboratory for Chapter 2 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Verifies exact O(nk^2) inversion and log-determinant evaluation for a low-rank
plus diagonal factor covariance model Sigma = D + B F B^T using the
Sherman-Morrison-Woodbury identity and matrix determinant lemma.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def woodbury_factor_solve(
    d: np.ndarray, B: np.ndarray, F: np.ndarray, rhs: np.ndarray
) -> tuple[np.ndarray, float]:
    """Solve (diag(d) + B F B^T) x = rhs and return (x, logdet) in O(n k^2 + k^3)."""
    inv_d = 1.0 / d
    cF = cho_factor(F, lower=True)
    F_inv = cho_solve(cF, np.eye(F.shape[0]))

    # Capacitance matrix C = F^{-1} + B^T D^{-1} B (k x k SPD)
    Dinv_B = inv_d[:, None] * B
    C = F_inv + B.T @ Dinv_B
    C = 0.5 * (C + C.T)
    cC = cho_factor(C, lower=True)

    y = inv_d * rhs
    z = cho_solve(cC, B.T @ y)
    x = y - Dinv_B @ z

    # Matrix determinant lemma: log|D + B F B^T| = log|D| + log|F| + log|C|
    logdet_D = float(np.sum(np.log(d)))
    logdet_F = 2.0 * float(np.sum(np.log(np.diag(cF[0]))))
    logdet_C = 2.0 * float(np.sum(np.log(np.diag(cC[0]))))
    return x, logdet_D + logdet_F + logdet_C


def main() -> None:
    rng = np.random.default_rng(42)
    n, k = 400, 12

    # Idiosyncratic variances D, factor loadings B, SPD factor covariance F
    d = rng.uniform(0.05, 0.30, size=n)
    B = rng.standard_normal((n, k)) * 0.4
    A_f = rng.standard_normal((k, k))
    F = (A_f @ A_f.T) / k + 0.2 * np.eye(k)

    # Dense covariance for exact reference comparison
    Sigma = np.diag(d) + B @ F @ B.T
    ones = np.ones(n, dtype=float)
    alpha = rng.standard_normal(n)

    # 1. Exact linear solve equivalence
    x_wood, logdet_wood = woodbury_factor_solve(d, B, F, alpha)
    x_dense = cho_solve(cho_factor(Sigma, lower=True), alpha)
    solve_rel_err = float(
        np.linalg.norm(x_wood - x_dense) / np.linalg.norm(x_dense)
    )
    assert solve_rel_err < 1e-13

    # 2. Matrix determinant lemma check
    sign, logdet_dense = np.linalg.slogdet(Sigma)
    assert sign > 0
    logdet_err = abs(logdet_wood - float(logdet_dense))
    assert logdet_err < 1e-10

    # 3. Minimum-variance portfolio weights w* = Sigma^{-1} 1 / (1^T Sigma^{-1} 1)
    u_wood, _ = woodbury_factor_solve(d, B, F, ones)
    u_dense = cho_solve(cho_factor(Sigma, lower=True), ones)
    w_wood = u_wood / float(ones @ u_wood)
    w_dense = u_dense / float(ones @ u_dense)
    weight_err = float(np.linalg.norm(w_wood - w_dense))
    assert abs(float(np.sum(w_wood)) - 1.0) < 1e-14
    assert weight_err < 1e-13

    # 4. Theoretical Cholesky/Woodbury flop ratio: (n^3 / 3) vs (n k^2 + k^3 / 3)
    flop_ratio = (n**3 / 3.0) / (n * (k**2) + (k**3) / 3.0)
    assert flop_ratio > 300.0

    print(
        f"[m05] Barra n={n}, k={k}: solve_rel_err={solve_rel_err:.2e}, "
        f"logdet_err={logdet_err:.2e}, minvar_weight_err={weight_err:.2e}"
    )
    print(
        f"[m05] Theoretical dense/Woodbury flop ratio = {flop_ratio:.1f}x "
        f"(min-var portfolio variance = {float(w_wood @ Sigma @ w_wood):.6f})"
    )


if __name__ == "__main__":
    main()
