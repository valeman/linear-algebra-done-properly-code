"""Module 03: Partial Pivoting, Backward Error & Wilkinson Growth Factor.

Companion executable laboratory for Chapter 2 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Contrasts unpivoted LU breakdown against partial pivoting backward stability,
and verifies both typical O(1) growth on random matrices and the exact 2^(n-1)
worst-case growth factor on the Wilkinson matrix.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import lu as scipy_lu


def lu_unpivoted(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Perform unpivoted LU factorization A = L U."""
    n = A.shape[0]
    L = np.eye(n, dtype=float)
    U = A.astype(float, copy=True)
    for k in range(n - 1):
        pivot = U[k, k]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / pivot
            U[i, k:] -= L[i, k] * U[k, k:]
    return L, U


def lu_partial_pivot(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform LU factorization with partial pivoting: P A = L U."""
    n = A.shape[0]
    U = A.astype(float, copy=True)
    L = np.eye(n, dtype=float)
    P = np.eye(n, dtype=float)
    for k in range(n - 1):
        # Strictly greater keeps the first maximum index (matching LAPACK convention)
        piv_rel = int(np.argmax(np.abs(U[k:, k])))
        piv = k + piv_rel
        if piv != k:
            U[[k, piv], :] = U[[piv, k], :]
            P[[k, piv], :] = P[[piv, k], :]
            if k > 0:
                L[[k, piv], :k] = L[[piv, k], :k]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
    return P, L, U


def triangular_solve_lu(
    P: np.ndarray, L: np.ndarray, U: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Solve P A x = P b via forward and backward substitution."""
    n = L.shape[0]
    pb = P @ b
    y = np.zeros(n, dtype=float)
    for i in range(n):
        y[i] = pb[i] - float(L[i, :i] @ y[:i])
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - float(U[i, i + 1 :] @ x[i + 1 :])) / U[i, i]
    return x


def wilkinson_matrix(n: int) -> np.ndarray:
    """Construct the n x n Wilkinson growth matrix with exact growth factor 2^(n-1)."""
    W = np.eye(n, dtype=float)
    W[np.tril_indices(n, k=-1)] = -1.0
    W[:, -1] = 1.0
    return W


def growth_factor(A: np.ndarray, U: np.ndarray) -> float:
    """Compute element growth factor rho = max|U_ij| / max|A_ij|."""
    return float(np.max(np.abs(U)) / np.max(np.abs(A)))


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Classic 2x2 small-pivot failure
    eps = 1e-15
    A_small = np.array([[eps, 1.0], [1.0, 1.0]], dtype=float)
    x_true = np.array([1.0, 1.0], dtype=float)
    b_small = A_small @ x_true

    L_u, U_u = lu_unpivoted(A_small)
    x_unpiv = triangular_solve_lu(np.eye(2), L_u, U_u, b_small)
    err_unpiv = float(np.linalg.norm(x_unpiv - x_true) / np.linalg.norm(x_true))

    P_p, L_p, U_p = lu_partial_pivot(A_small)
    x_piv = triangular_solve_lu(P_p, L_p, U_p, b_small)
    err_piv = float(np.linalg.norm(x_piv - x_true) / np.linalg.norm(x_true))

    assert err_unpiv > 1e-2
    assert err_piv < 1e-14

    # 2. Random 40x40 backward stability and modest growth
    n_rand = 40
    A_rand = rng.standard_normal((n_rand, n_rand))
    b_rand = rng.standard_normal(n_rand)
    P_s, L_s, U_s = scipy_lu(A_rand)
    # scipy_lu returns A = P_s @ L_s @ U_s
    fact_rel_err = float(
        np.linalg.norm(A_rand - P_s @ L_s @ U_s, ord="fro")
        / np.linalg.norm(A_rand, ord="fro")
    )
    x_rand = np.linalg.solve(A_rand, b_rand)
    backward_err = float(
        np.linalg.norm(A_rand @ x_rand - b_rand, ord=np.inf)
        / (np.linalg.norm(A_rand, ord=np.inf) * np.linalg.norm(x_rand, ord=np.inf))
    )
    rho_rand = growth_factor(A_rand, U_s)
    assert fact_rel_err < 1e-14
    assert backward_err < 1e-14
    assert rho_rand < 20.0

    # 3. Wilkinson worst-case growth matrix (n = 30 -> rho = 2^29)
    n_wilk = 30
    W = wilkinson_matrix(n_wilk)
    P_w, L_w, U_w = lu_partial_pivot(W)
    rho_wilk = growth_factor(W, U_w)
    expected_wilk = float(2 ** (n_wilk - 1))
    assert np.linalg.norm(P_w @ W - L_w @ U_w, ord="fro") < 1e-7 * expected_wilk
    assert np.isclose(rho_wilk, expected_wilk, rtol=1e-12)

    print(
        f"[m03] 2x2 small pivot (eps={eps:.0e}): unpivoted_err={err_unpiv:.2e} "
        f"vs pivoted_err={err_piv:.2e}"
    )
    print(
        f"[m03] Random 40x40: backward_err={backward_err:.2e}, growth={rho_rand:.2f} | "
        f"Wilkinson n={n_wilk}: growth={rho_wilk:.0f} (exact 2^{n_wilk-1}={expected_wilk:.0f})"
    )


if __name__ == "__main__":
    main()
