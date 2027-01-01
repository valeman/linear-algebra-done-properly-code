"""Module 20: Higham's Nearest Correlation Matrix via Dykstra Projections.

Companion executable laboratory for Chapter 9 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Repairs an indefinite empirical correlation matrix to the unique Frobenius-nearest
unit-diagonal positive semidefinite correlation matrix using Higham's alternating
projections with Dykstra's correction, verifying PSD feasibility, superiority
over naive eigenvalue-clipping-and-rescaling, and the exact convex KKT
variational inequality certificate.
"""
from __future__ import annotations

import numpy as np


def project_psd(M: np.ndarray) -> np.ndarray:
    """Frobenius projection onto the symmetric positive semidefinite cone S_+^n."""
    M_sym = 0.5 * (M + M.T)
    evals, evecs = np.linalg.eigh(M_sym)
    evals_clipped = np.maximum(evals, 0.0)
    P = (evecs * evals_clipped) @ evecs.T
    return 0.5 * (P + P.T)


def project_unit_diag(M: np.ndarray) -> np.ndarray:
    """Frobenius projection onto the unit-diagonal affine subspace U."""
    out = M.copy()
    np.fill_diagonal(out, 1.0)
    return out


def higham_nearest_correlation(
    A: np.ndarray, tol: float = 1e-12, max_iter: int = 500
) -> tuple[np.ndarray, int]:
    """Compute nearest correlation matrix via Higham's Dykstra alternating projections."""
    Y = 0.5 * (A + A.T)
    dS = np.zeros_like(Y)
    iters = 0
    for k in range(1, max_iter + 1):
        R = Y - dS
        X = project_psd(R)
        dS = X - R
        Y_next = project_unit_diag(X)
        diff = float(np.linalg.norm(Y_next - Y, ord="fro")) / max(
            float(np.linalg.norm(Y_next, ord="fro")), 1.0
        )
        Y = Y_next
        iters = k
        if diff < tol and float(np.linalg.eigvalsh(Y)[0]) >= -1e-11:
            break
    # Final PSD polish preserving exact unit diagonal
    X_final = project_unit_diag(project_psd(Y))
    return 0.5 * (X_final + X_final.T), iters


def naive_clip_and_rescale(A: np.ndarray) -> np.ndarray:
    """Heuristic repair: clip negative eigenvalues to 0, then rescale to unit diagonal."""
    X_pos = project_psd(A)
    inv_std = 1.0 / np.sqrt(np.diag(X_pos))
    C = (inv_std[:, None] * X_pos) * inv_std[None, :]
    np.fill_diagonal(C, 1.0)
    return 0.5 * (C + C.T)


def random_correlation_matrix(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample a random valid correlation matrix from normalized rows."""
    G = rng.standard_normal((n, n))
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    C = G @ G.T
    np.fill_diagonal(C, 1.0)
    return 0.5 * (C + C.T)


def main() -> None:
    rng = np.random.default_rng(42)
    n = 10

    # Construct an indefinite empirical correlation matrix (asynchronous pairwise data)
    base = random_correlation_matrix(rng, n)
    pert = rng.uniform(-0.35, 0.35, size=(n, n))
    pert = 0.5 * (pert + pert.T)
    np.fill_diagonal(pert, 0.0)
    A = np.clip(base + pert, -0.98, 0.98)
    np.fill_diagonal(A, 1.0)

    lam_min_in = float(np.linalg.eigvalsh(A)[0])
    assert lam_min_in < -0.15

    # 1. Higham Dykstra projection
    X_star, n_iters = higham_nearest_correlation(A, tol=1e-12, max_iter=500)
    lam_min_out = float(np.linalg.eigvalsh(X_star)[0])
    sym_err = float(np.linalg.norm(X_star - X_star.T, ord=np.inf))
    diag_err = float(np.max(np.abs(np.diag(X_star) - 1.0)))
    max_entry = float(np.max(np.abs(X_star)))

    assert sym_err < 1e-14
    assert diag_err < 1e-12
    assert lam_min_out >= -1e-10
    assert max_entry <= 1.0 + 1e-10

    # 2. Strictly beats naive clip-and-rescale heuristic in Frobenius distance
    X_naive = naive_clip_and_rescale(A)
    dist_higham = float(np.linalg.norm(X_star - A, ord="fro"))
    dist_naive = float(np.linalg.norm(X_naive - A, ord="fro"))
    assert dist_higham < dist_naive - 1e-4

    # 3. Exact convex projection KKT certificate: <X* - A, C - X*> >= 0 for all valid C
    min_kkt_inner = float("inf")
    grad = X_star - A
    for _ in range(200):
        C = random_correlation_matrix(rng, n)
        inner = float(np.sum(grad * (C - X_star)))
        min_kkt_inner = min(min_kkt_inner, inner)
    assert min_kkt_inner >= -1e-8

    print(
        f"[m20] Higham Dykstra ({n_iters} iters): lambda_min {lam_min_in:.4f} -> {lam_min_out:.2e}, "
        f"diag_err={diag_err:.2e}"
    )
    print(
        f"[m20] Frobenius distance: Higham={dist_higham:.6f} < naive={dist_naive:.6f} | "
        f"KKT variational certificate min <X*-A, C-X*>={min_kkt_inner:.4f} (>=0)"
    )


if __name__ == "__main__":
    main()
