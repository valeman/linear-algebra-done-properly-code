"""Module 06: Normal Equations Failure vs. Householder QR on the Lauchli Matrix.

Companion executable laboratory for Chapter 3 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Demonstrates condition-number squaring kappa(A^T A) = kappa(A)^2 on the
(n+1) x n Lauchli matrix, showing catastrophic precision loss and eventual
singularity in the normal equations while Householder QR retains O(kappa(A) u)
accuracy.
"""
from __future__ import annotations

import numpy as np


def lauchli_matrix(n: int, eps: float) -> np.ndarray:
    """Construct the (n+1) x n Lauchli matrix with first row ones and eps * I below."""
    A = np.zeros((n + 1, n), dtype=float)
    A[0, :] = 1.0
    A[1:, :] = eps * np.eye(n, dtype=float)
    return A


def householder_qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute full QR factorization A = Q R via Householder reflectors."""
    m, n = A.shape
    R = A.astype(float, copy=True)
    Q = np.eye(m, dtype=float)
    for k in range(min(m, n)):
        x = R[k:, k]
        norm_x = float(np.linalg.norm(x))
        if norm_x == 0.0:
            continue
        sign = 1.0 if x[0] >= 0.0 else -1.0
        v = x.copy()
        v[0] += sign * norm_x
        v /= float(np.linalg.norm(v))
        R[k:, k:] -= 2.0 * np.outer(v, v @ R[k:, k:])
        Q[:, k:] -= 2.0 * np.outer(Q[:, k:] @ v, v)
    return Q, R


def solve_householder_ls(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve min ||A x - b||_2 using explicit Householder QR."""
    Q, R = householder_qr(A)
    n = A.shape[1]
    rhs = (Q.T @ b)[:n]
    x = np.linalg.solve(R[:n, :n], rhs)
    return x, Q, R


def main() -> None:
    n = 5
    x_true = np.arange(1, n + 1, dtype=float)

    # 1. Verify exact condition-number squaring at moderate eps = 1e-5
    A_mod = lauchli_matrix(n, 1e-5)
    kappa_A_mod = float(np.linalg.cond(A_mod))
    kappa_G_mod = float(np.linalg.cond(A_mod.T @ A_mod))
    assert np.isclose(kappa_G_mod, kappa_A_mod**2, rtol=1e-4)

    # 2. Catastrophic normal-equations accuracy loss at eps = 1e-7
    eps = 1e-7
    A = lauchli_matrix(n, eps)
    b = A @ x_true

    x_ne = np.linalg.solve(A.T @ A, A.T @ b)
    x_qr, Q, R = solve_householder_ls(A, b)

    # Verify Householder QR orthogonality and reconstruction
    assert np.linalg.norm(Q.T @ Q - np.eye(n + 1), ord="fro") < 1e-14
    assert np.linalg.norm(A - Q @ R, ord="fro") / np.linalg.norm(A, ord="fro") < 1e-14

    err_ne = float(np.linalg.norm(x_ne - x_true) / np.linalg.norm(x_true))
    err_qr = float(np.linalg.norm(x_qr - x_true) / np.linalg.norm(x_true))
    assert err_ne > 1e-4
    assert err_qr < 1e-7
    assert err_ne / max(err_qr, 1e-16) > 1e4

    # 3. Complete numerical rank collapse of A^T A at eps = 1e-8 (1 + eps^2 == 1 in float64)
    A_crit = lauchli_matrix(n, 1e-8)
    b_crit = A_crit @ x_true
    G_crit = A_crit.T @ A_crit
    rank_G_crit = int(np.linalg.matrix_rank(G_crit))
    x_qr_crit, _, _ = solve_householder_ls(A_crit, b_crit)
    err_qr_crit = float(np.linalg.norm(x_qr_crit - x_true) / np.linalg.norm(x_true))
    assert rank_G_crit == 1
    assert err_qr_crit < 1e-6

    print(
        f"[m06] Moderate eps=1e-5: kappa(A)={kappa_A_mod:.2e}, "
        f"kappa(A^T A)={kappa_G_mod:.2e} (ratio to kappa^2 = {kappa_G_mod / kappa_A_mod**2:.6f})"
    )
    print(
        f"[m06] eps=1e-7: normal_eq_err={err_ne:.2e} vs householder_qr_err={err_qr:.2e} "
        f"({err_ne / err_qr:.1e}x worse)"
    )
    print(
        f"[m06] eps=1e-8: rank(A^T A)={rank_G_crit} (collapsed), "
        f"householder_qr_err={err_qr_crit:.2e}"
    )


if __name__ == "__main__":
    main()
