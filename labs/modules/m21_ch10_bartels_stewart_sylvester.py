"""Module 21 (Chapter 10): Bartels-Stewart Sylvester and Lyapunov Solver.

Companion executable module for Chapter 10 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Verifies the O(n^3) Schur-form Bartels-Stewart algorithm for A X + X B = C
and the continuous Lyapunov equation A P + P A^T + Q = 0 against the naive
O(n^6) Kronecker vectorization (I kron A + B^T kron I) vec(X) = vec(C).
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def bartels_stewart_sylvester(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Solve A X + X B = C in O(m^3 + n^3) via complex Schur reduction."""
    m, n = C.shape
    T_A, U = sla.schur(A, output="complex")
    T_B, V = sla.schur(B, output="complex")
    F = U.conj().T @ C @ V

    Y = np.zeros((m, n), dtype=np.complex128)
    eye_m = np.eye(m, dtype=np.complex128)
    for j in range(n):
        rhs = F[:, j].copy()
        if j > 0:
            rhs -= Y[:, :j] @ T_B[:j, j]
        Y[:, j] = sla.solve_triangular(T_A + T_B[j, j] * eye_m, rhs, lower=False)

    X = U @ Y @ V.conj().T
    if np.isrealobj(A) and np.isrealobj(B) and np.isrealobj(C):
        return X.real
    return X


def kronecker_sylvester(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Solve A X + X B = C via naive Kronecker system (I_n kron A + B^T kron I_m) vec(X) = vec(C)."""
    m, n = C.shape
    K = np.kron(np.eye(n), A) + np.kron(B.T, np.eye(m))
    vec_c = C.reshape(-1, order="F")
    vec_x = sla.solve(K, vec_c)
    return vec_x.reshape((m, n), order="F")


def relative_sylvester_residual(A: np.ndarray, B: np.ndarray, C: np.ndarray, X: np.ndarray) -> float:
    """Compute normalized backward residual ||AX + XB - C||_F / (||A||||X|| + ||X||||B|| + ||C||)."""
    num = float(np.linalg.norm(A @ X + X @ B - C, ord="fro"))
    den = (
        float(np.linalg.norm(A, ord="fro")) * float(np.linalg.norm(X, ord="fro"))
        + float(np.linalg.norm(X, ord="fro")) * float(np.linalg.norm(B, ord="fro"))
        + float(np.linalg.norm(C, ord="fro"))
    )
    return num / max(den, 1e-16)


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Non-square Sylvester verification against Kronecker and SciPy reference
    m, n = 8, 6
    A = rng.standard_normal((m, m)) - 3.0 * np.eye(m)
    B = rng.standard_normal((n, n)) - 2.5 * np.eye(n)
    C = rng.standard_normal((m, n))

    X_bs = bartels_stewart_sylvester(A, B, C)
    X_kron = kronecker_sylvester(A, B, C)
    X_ref = sla.solve_sylvester(A, B, C)

    res_bs = relative_sylvester_residual(A, B, C, X_bs)
    res_kron = relative_sylvester_residual(A, B, C, X_kron)
    diff_kron = float(np.linalg.norm(X_bs - X_kron, ord="fro"))
    diff_ref = float(np.linalg.norm(X_bs - X_ref, ord="fro"))

    assert res_bs < 1e-13, f"Bartels-Stewart residual too large: {res_bs}"
    assert res_kron < 1e-13, f"Kronecker residual too large: {res_kron}"
    assert diff_kron < 1e-12, f"Mismatch vs Kronecker: {diff_kron}"
    assert diff_ref < 1e-12, f"Mismatch vs SciPy reference: {diff_ref}"

    # 2. Larger dimension n = 36 where Kronecker matrix would be 1296 x 1296
    n_big = 36
    G = rng.standard_normal((n_big, n_big))
    S = 0.5 * (G - G.T)
    A_hurwitz = -1.5 * np.eye(n_big) - 0.1 * (G @ G.T) / n_big + 0.5 * S
    assert float(np.max(np.linalg.eigvals(A_hurwitz).real)) < 0.0

    L = rng.standard_normal((n_big, n_big))
    Q_spd = (L @ L.T) / n_big + 0.5 * np.eye(n_big)
    P_lyap = bartels_stewart_sylvester(A_hurwitz, A_hurwitz.T, -Q_spd)
    res_lyap = relative_sylvester_residual(A_hurwitz, A_hurwitz.T, -Q_spd, P_lyap)
    sym_err = float(np.linalg.norm(P_lyap - P_lyap.T, ord="fro"))
    lam_min = float(np.min(sla.eigvalsh(0.5 * (P_lyap + P_lyap.T))))

    assert res_lyap < 1e-13, f"Lyapunov residual too large: {res_lyap}"
    assert sym_err < 1e-12, f"Lyapunov solution not symmetric: {sym_err}"
    assert lam_min > 0.0, f"Lyapunov solution not SPD: lam_min={lam_min}"

    print(f"[m21] Sylvester ({m}x{n}): BS_res={res_bs:.2e}, Kron_diff={diff_kron:.2e}, Ref_diff={diff_ref:.2e}")
    print(f"[m21] Lyapunov ({n_big}x{n_big}): res={res_lyap:.2e}, sym_err={sym_err:.2e}, lam_min(P)={lam_min:.4f}")
    print("[m21] PASS: O(n^3) Bartels-Stewart verified against Kronecker & SPD Lyapunov invariants.")


if __name__ == "__main__":
    main()
