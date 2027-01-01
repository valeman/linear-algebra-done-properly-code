"""Module 27 (Chapter 12): Regularized Fisher LDA & Canonical Correlation Analysis Pencils.

Companion executable module for Chapter 12 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Solves regularized multi-class Fisher Linear Discriminant Analysis via the
symmetric definite pencil S_B w = lambda S_{W,gamma} w and Canonical Correlation
Analysis via QR-SVD (equivalent to GSVD), verifying exact metric orthogonality,
Rayleigh optimality, and agreement with symmetric covariance pencils.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def run_regularized_fisher_lda(rng: np.random.Generator) -> dict[str, float]:
    """Solve S_B w = lambda (S_W + gamma I) w for 3 classes in R^12."""
    d, n_classes, n_per = 12, 3, 45
    means = np.zeros((n_classes, d))
    means[0, :3] = [3.0, 0.0, 0.0]
    means[1, :3] = [-1.5, 2.6, 0.0]
    means[2, :3] = [-1.5, -2.6, 1.5]

    blocks = [means[c] + rng.standard_normal((n_per, d)) * 0.9 for c in range(n_classes)]
    X_all = np.vstack(blocks)
    global_mean = np.mean(X_all, axis=0)

    S_W = np.zeros((d, d))
    S_B = np.zeros((d, d))
    for X_c in blocks:
        mu_c = np.mean(X_c, axis=0)
        Xc_centered = X_c - mu_c
        S_W += Xc_centered.T @ Xc_centered
        diff = (mu_c - global_mean).reshape(-1, 1)
        S_B += X_c.shape[0] * (diff @ diff.T)

    gamma = 1e-2
    S_W_reg = S_W + gamma * np.eye(d)

    # Symmetric definite generalized eigenproblem (Cholesky-based, guarantees real orthogonal basis)
    eigvals, W = sla.eigh(S_B, S_W_reg)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    W = W[:, idx]

    orth_err = float(np.linalg.norm(W.T @ S_W_reg @ W - np.eye(d), ord="fro"))
    diag_err = float(np.linalg.norm(W.T @ S_B @ W - np.diag(eigvals), ord="fro"))
    rank_SB = int(np.sum(eigvals > 1e-10))

    assert orth_err < 1e-11, f"LDA S_W-orthogonality failed: {orth_err}"
    assert diag_err < 1e-11, f"LDA S_B-diagonalization failed: {diag_err}"
    assert rank_SB == n_classes - 1, f"Expected rank(S_B)={n_classes - 1}, got {rank_SB}"
    assert eigvals[0] > 1.0 and eigvals[1] > 0.5

    # Verify Rayleigh quotient optimality of leading Fisher discriminant w_1
    w1 = W[:, 0]
    rayleigh_opt = float((w1 @ S_B @ w1) / (w1 @ S_W_reg @ w1))
    assert abs(rayleigh_opt - eigvals[0]) < 1e-12
    for _ in range(30):
        v = rng.standard_normal(d)
        rq = float((v @ S_B @ v) / (v @ S_W_reg @ v))
        assert rq <= rayleigh_opt + 1e-12

    return {
        "lda_lam1": float(eigvals[0]),
        "lda_lam2": float(eigvals[1]),
        "lda_orth_err": orth_err,
    }


def run_qr_svd_cca(rng: np.random.Generator) -> dict[str, float]:
    """Solve CCA via thin QR + SVD and verify equivalence with the symmetric covariance pencil."""
    N, p, q = 240, 6, 5
    # Two shared latent factors driving both views X and Y
    Z = rng.standard_normal((N, 2))
    Wx = rng.standard_normal((2, p))
    Wy = rng.standard_normal((2, q))
    X = Z @ Wx + 0.35 * rng.standard_normal((N, p))
    Y = Z @ Wy + 0.35 * rng.standard_normal((N, q))
    X -= np.mean(X, axis=0)
    Y -= np.mean(Y, axis=0)

    # Stable QR-SVD CCA (avoids forming ill-conditioned X^T X explicitly)
    Qx, Rx = np.linalg.qr(X, mode="reduced")
    Qy, Ry = np.linalg.qr(Y, mode="reduced")
    U, s, Vt = sla.svd(Qx.T @ Qy, full_matrices=False)
    r = min(p, q)
    rho_qr = s[:r]

    A = sla.solve_triangular(Rx, U[:, :r], lower=False)
    B = sla.solve_triangular(Ry, Vt[:r, :].T, lower=False)
    U_var = X @ A
    V_var = Y @ B

    # Cross-check against symmetric generalized eigenproblem S_xy S_yy^{-1} S_yx a = rho^2 S_xx a
    Sxx = X.T @ X
    Syy = Y.T @ Y
    Sxy = X.T @ Y
    M = Sxy @ sla.solve(Syy, Sxy.T, assume_a="pos")
    M = 0.5 * (M + M.T)
    lam_pencil = np.sort(sla.eigvalsh(M, Sxx))[::-1][:r]
    rho_pencil = np.sqrt(np.maximum(lam_pencil, 0.0))

    corr_diff = float(np.linalg.norm(rho_qr - rho_pencil))
    uu_err = float(np.linalg.norm(U_var.T @ U_var - np.eye(r), ord="fro"))
    vv_err = float(np.linalg.norm(V_var.T @ V_var - np.eye(r), ord="fro"))
    uv_err = float(np.linalg.norm(U_var.T @ V_var - np.diag(rho_qr), ord="fro"))

    assert np.all((rho_qr >= 0.0) & (rho_qr <= 1.0 + 1e-12))
    assert rho_qr[0] > 0.85 and rho_qr[1] > 0.75, f"Expected 2 strong canonical correlations, got {rho_qr}"
    assert corr_diff < 1e-11, f"QR-SVD vs pencil CCA mismatch: {corr_diff}"
    assert uu_err < 1e-12 and vv_err < 1e-12 and uv_err < 1e-12

    return {
        "cca_rho1": float(rho_qr[0]),
        "cca_rho2": float(rho_qr[1]),
        "cca_pencil_diff": corr_diff,
        "cca_uv_err": uv_err,
    }


def main() -> None:
    rng = np.random.default_rng(42)
    lda = run_regularized_fisher_lda(rng)
    cca = run_qr_svd_cca(rng)

    print(f"[m27] Regularized LDA: lam1={lda['lda_lam1']:.4f}, lam2={lda['lda_lam2']:.4f}, S_W_orth_err={lda['lda_orth_err']:.2e}")
    print(f"[m27] QR-SVD CCA: rho1={cca['cca_rho1']:.4f}, rho2={cca['cca_rho2']:.4f}, pencil_diff={cca['cca_pencil_diff']:.2e}, UV_err={cca['cca_uv_err']:.2e}")
    print("[m27] PASS: Regularized Fisher LDA and QR-SVD CCA symmetric pencils verified.")


if __name__ == "__main__":
    main()
