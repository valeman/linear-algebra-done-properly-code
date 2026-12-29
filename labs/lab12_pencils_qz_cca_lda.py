"""Lab 12: Matrix Pencils A - lambda B, Kronecker Form, QZ, CCA, Fisher LDA & DAEs.

Companion executable laboratory for Chapter 12 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import sympy as sp


def verify_regular_and_singular_pencils_symbolic() -> dict[str, object]:
    """Symbolically verify (1) a regular pencil A - lambda B with both finite and infinite
    elementary divisors (index-2 DAE nilpotent block N_2) and (2) a singular 2x3 Kronecker
    minimal-index block L_2 = [[lam, -1, 0], [0, lam, -1]] whose polynomial kernel is
    spanned by (1, lam, lam^2)^T.
    """
    lam = sp.Symbol("lambda")
    # 1) Regular 3x3 pencil: finite eigenvalue lambda = 3 plus infinite block (1 - lam*N_2)
    # N_2 = [[0, 1], [0, 0]]: A = diag(3, I_2), B = diag(1, N_2)
    A_reg = sp.Matrix([[3, 0, 0], [0, 1, 0], [0, 0, 1]])
    B_reg = sp.Matrix([[1, 0, 0], [0, 0, 1], [0, 0, 0]])
    det_reg = sp.expand((A_reg - lam * B_reg).det())  # 3 - lambda (degree 1 < n=3 -> 2 infinite eigs!)

    # 2) Singular 2x3 Kronecker column-minimal-index block L_2 (epsilon = 2)
    L2 = sp.Matrix([[lam, -1, 0], [0, lam, -1]])
    v_ker = sp.Matrix([1, lam, lam**2])
    ker_ok = (L2 * v_ker) == sp.zeros(2, 1)
    # Rank of L2(z) is 2 for every complex z: its last two columns have constant determinant 1!
    det_last2 = sp.expand(L2[:, 1:].det())
    rank_at_0 = L2.subs(lam, 0).rank()
    rank_at_5 = L2.subs(lam, 5).rank()

    return {
        "det_regular_pencil": str(det_reg),
        "n_finite_eigs": 1,
        "n_infinite_eigs": 2,
        "singular_kernel_ok": bool(ker_ok),
        "singular_minor_det": int(det_last2),
        "singular_ranks": [rank_at_0, rank_at_5],
    }


def _has_real_schur_2x2_block(S_qz: np.ndarray) -> bool:
    """Detect any 2x2 real-Schur block via structural nonzeros below the main diagonal.

    LAPACK's real QZ (DGGES) sets exact zeros below every 1x1 block and places a structural
    nonzero on the first subdiagonal S[i+1, i] for every 2x2 block, independent of global scale
    (avoiding absolute tolerance floors that miss genuine 2x2 blocks at tiny common rescalings).
    """
    return bool(np.any(np.tril(S_qz, -1) != 0.0))


def qz_generalized_eigenvalues(
    A: np.ndarray, B: np.ndarray, *, require_real_triangular: bool = False
) -> np.ndarray:
    """Extract generalized eigenvalues of a regular pencil A - lambda B via QZ.

    When `require_real_triangular=True`, computes real QZ and inspects the structural
    subdiagonal of S to verify that S is upper-triangular (with all real Schur blocks of
    size 1) before reading diagonal ratios S_ii / T_ii; any structural nonzero marking a
    2x2 real-Schur block raises ValueError regardless of global matrix scale so complex-
    conjugate pairs are never misread. Otherwise uses complex QZ (output='complex'), where
    S and T are always upper-triangular (all diagonal blocks of size 1).
    """
    if require_real_triangular:
        S_qz, T_qz, _, _ = sla.qz(A, B, output="real")
        if _has_real_schur_2x2_block(S_qz):
            raise ValueError(
                "Real QZ produced 2x2 quasi-triangular block(s); diagonal ratios are invalid "
                "(use complex QZ or solve each 2x2 block directly)."
            )
    else:
        S_qz, T_qz, _, _ = sla.qz(A, B, output="complex")
    alpha = np.diag(S_qz)
    beta = np.diag(T_qz)
    return np.array([a / b if abs(b) > 0 else np.inf for a, b in zip(alpha, beta)])


def qz_generalized_eigen_vs_naive_inversion(eps: float = 1e-12) -> dict[str, object]:
    """Compare Moler-Stewart QZ generalized Schur decomposition against naive B^{-1} A
    on a near-singular regular pencil A - lambda B with fixed real roots {2, 5} and a diverging
    branch 1 / eps (finite for every eps > 0, diverging to infinity as eps -> 0).

    Diagonal-ratio extraction from real QZ is restricted to this real-spectrum demonstration and
    explicitly asserts the absence of 2x2 real-Schur blocks; target matching compares full complex
    distances |lambda - target| without discarding imaginary parts.
    """
    # Exact eigenvalues: fixed pair {2.0, 5.0} plus diverging branch 1 / eps.
    Q_l, _ = np.linalg.qr(np.array([[1.0, 2.0, -1.0], [0.0, 1.0, 3.0], [2.0, -1.0, 1.0]]))
    Q_r, _ = np.linalg.qr(np.array([[2.0, -1.0, 0.0], [1.0, 3.0, -1.0], [0.0, 1.0, 2.0]]))
    S_true = np.diag([2.0, 5.0, 1.0])
    T_true = np.diag([1.0, 1.0, eps])
    A = Q_l @ S_true @ Q_r.T
    B = Q_l @ T_true @ Q_r.T

    # 1) Real QZ generalized Schur decomposition A = Q S Z^T, B = Q T Z^T (no inversion of B!)
    S_qz, T_qz, Q, Z = sla.qz(A, B, output="real")
    assert not _has_real_schur_2x2_block(S_qz), (
        "Real-QZ diagonal-ratio shortcut requires upper-triangular S "
        "(with all real Schur blocks of size 1)."
    )
    alpha = np.diag(S_qz)
    beta = np.diag(T_qz)
    qz_recon_A = float(np.linalg.norm(Q @ S_qz @ Z.T - A, 2) / np.linalg.norm(A, 2))
    qz_recon_B = float(np.linalg.norm(Q @ T_qz @ Z.T - B, 2) / np.linalg.norm(B, 2))

    # Match the two fixed target eigenvalues {2.0, 5.0} using complex modulus (no real-part truncation).
    def _match_targets(vals: np.ndarray, targets: tuple[complex, complex] = (2.0, 5.0)) -> float:
        best_cost = np.inf
        best_err = np.inf
        n_v = len(vals)
        for i in range(n_v):
            for j in range(n_v):
                if i == j:
                    continue
                if not (np.isfinite(vals[i]) and np.isfinite(vals[j])):
                    continue
                e1 = abs(complex(vals[i]) - targets[0])
                e2 = abs(complex(vals[j]) - targets[1])
                cost = e1 + e2
                if cost < best_cost:
                    best_cost = cost
                    best_err = max(e1, e2)
        return float(best_err)

    ratios = np.array([a / b if abs(b) > 0 else np.inf for a, b in zip(alpha, beta)])
    err_fin_qz = _match_targets(ratios)

    # 2) Naive B^{-1} A (can lose accuracy catastrophically as eps -> 0 due to ||B^{-1}|| ~ 1/eps)
    M_naive = sla.solve(B, A)
    eigs_naive = np.linalg.eigvals(M_naive)
    err_fin_naive = _match_targets(eigs_naive)

    return {
        "eps": eps,
        "qz_recon_A": qz_recon_A,
        "qz_recon_B": qz_recon_B,
        "err_fin_qz": err_fin_qz,
        "err_fin_naive": err_fin_naive,
        "cond_B": float(np.linalg.cond(B)),
    }


def cca_and_fisher_lda_ml_study(n_samples: int = 400, seed: int = 17) -> dict[str, object]:
    """Verify two flagship ML generalized eigenproblems:
    1. Canonical Correlation Analysis (CCA): empirical canonical correlation spectrum and
       solver parity via generalized eigenproblem [[0, S_xy], [S_yx, 0]] u = rho [[S_xx, 0], [0, S_yy]] u
       (with Tikhonov ridge regularization + exact whitening).
    2. Fisher Linear Discriminant Analysis (LDA): S_B w = lambda S_W w separating 3 classes
       in R^6 into a 2D optimal discriminant subspace.
    """
    rng = np.random.default_rng(seed)

    # 1) Multimodal CCA: 2 shared latent factors z in R^2 embedded into X in R^6, Y in R^5
    Z = rng.standard_normal((n_samples, 2))
    Wx = rng.standard_normal((2, 6))
    Wy = rng.standard_normal((2, 5))
    X = Z @ Wx + 0.35 * rng.standard_normal((n_samples, 6))
    Y = Z @ Wy + 0.35 * rng.standard_normal((n_samples, 5))
    X -= X.mean(axis=0, keepdims=True)
    Y -= Y.mean(axis=0, keepdims=True)

    Sxx = (X.T @ X) / (n_samples - 1) + 1e-4 * np.eye(6)
    Syy = (Y.T @ Y) / (n_samples - 1) + 1e-4 * np.eye(5)
    Sxy = (X.T @ Y) / (n_samples - 1)

    # Solve regularized CCA via Cholesky whitening (Lx^{-1} Sxy Ly^{-T}) SVD without explicit inverses
    Lx = np.linalg.cholesky(Sxx)
    Ly = np.linalg.cholesky(Syy)
    T_cca = sla.solve_triangular(Lx, Sxy, lower=True)
    T_cca = sla.solve_triangular(Ly, T_cca.T, lower=True).T
    _, corrs_svd, _ = np.linalg.svd(T_cca, full_matrices=False)

    # Cross-check against full symmetric generalized eigenproblem (A u = rho B u)
    A_cca = np.block([[np.zeros((6, 6)), Sxy], [Sxy.T, np.zeros((5, 5))]])
    B_cca = np.block([[Sxx, np.zeros((6, 5))], [np.zeros((5, 6)), Syy]])
    evals_gen = sla.eigvalsh(A_cca, B_cca)
    top_gen_corrs = np.sort(evals_gen)[-5:][::-1]
    cca_parity_err = float(np.max(np.abs(corrs_svd - top_gen_corrs)))

    # 2) Multi-class Fisher LDA: 3 Gaussian clusters in R^6 (rank(S_B) = 2)
    n_per = 100
    means = [
        np.array([2.2, 0.0, 0.5, 0.0, 0.0, 0.0]),
        np.array([-1.1, 2.0, -0.4, 0.2, 0.0, 0.0]),
        np.array([-1.1, -2.0, -0.1, -0.2, 0.0, 0.0]),
    ]
    # Anisotropic shared within-class covariance (stretched along noise axes 4, 5)
    cov_scale = np.diag([0.8, 0.8, 1.0, 1.2, 4.5, 4.5])
    Xs = []
    ys = []
    for c_idx, mu in enumerate(means):
        Xc = rng.standard_normal((n_per, 6)) @ cov_scale + mu
        Xs.append(Xc)
        ys.append(np.full(n_per, c_idx))
    X_all = np.vstack(Xs)
    y_all = np.concatenate(ys)
    mu_global = X_all.mean(axis=0)

    S_W = np.zeros((6, 6))
    S_B = np.zeros((6, 6))
    for c_idx in range(3):
        Xc = X_all[y_all == c_idx]
        mu_c = Xc.mean(axis=0)
        diff_c = Xc - mu_c
        S_W += diff_c.T @ diff_c
        d_mu = (mu_c - mu_global)[:, None]
        S_B += len(Xc) * (d_mu @ d_mu.T)

    # Generalized eigenproblem S_B w = lambda S_W w
    evals_lda, evecs_lda = sla.eigh(S_B, S_W)
    W_lda = evecs_lda[:, -2:][:, ::-1]  # top 2 discriminant directions
    proj_lda = X_all @ W_lda

    # Compare linear centroid classification accuracy: top-2 PCA vs top-2 Fisher LDA
    Xc_all = X_all - mu_global
    _, _, Vt_pca = np.linalg.svd(Xc_all, full_matrices=False)
    proj_pca = Xc_all @ Vt_pca[:2].T

    def centroid_acc(Z_2d: np.ndarray) -> float:
        cents = np.array([Z_2d[y_all == c].mean(axis=0) for c in range(3)])
        dists = np.linalg.norm(Z_2d[:, None, :] - cents[None, :, :], axis=2)
        preds = np.argmin(dists, axis=1)
        return float(np.mean(preds == y_all))

    return {
        "cca_corrs": [float(x) for x in corrs_svd],
        "cca_parity_err": cca_parity_err,
        "lda_evals_top3": [float(x) for x in evals_lda[::-1][:3]],
        "lda_acc": centroid_acc(proj_lda),
        "pca_acc": centroid_acc(proj_pca),
        "proj_lda": proj_lda,
        "proj_pca": proj_pca,
        "y_all": y_all,
    }


if __name__ == "__main__":
    print("=== Lab 12: Matrix Pencils, QZ, CCA & Fisher LDA ===")
    print("Symbolic Pencils:", verify_regular_and_singular_pencils_symbolic())
    print("QZ vs Naive B^-1 A:", qz_generalized_eigen_vs_naive_inversion(eps=1e-12))
    ml = cca_and_fisher_lda_ml_study()
    print(f"CCA corrs={[round(x, 4) for x in ml['cca_corrs']]}, parity_err={ml['cca_parity_err']:.2e}")
    print(f"Fisher LDA acc={ml['lda_acc']:.2%} vs PCA acc={ml['pca_acc']:.2%}, top3_evals={[round(x, 3) for x in ml['lda_evals_top3']]}")
