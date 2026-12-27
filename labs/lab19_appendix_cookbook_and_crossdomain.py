"""Lab 19 — Executable verification of Appendix A (Matrix Cookbook, Magnus-Neudecker
structural operators, Wirtinger gradients, Cholesky differential, and cross-domain
AI / Finance / Forecasting / Signal Processing algorithms).
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def commutation_matrix(m: int, n: int) -> np.ndarray:
    """Construct K_{m,n} such that K_{m,n} vec(A) = vec(A^T) for A in R^{m x n} (Fortran vec)."""
    K = np.zeros((m * n, m * n), dtype=float)
    for i in range(m):
        for j in range(n):
            # In column-major (Fortran) vec: A_{i,j} is at index j*m + i; (A^T)_{j,i} is at i*n + j
            K[i * n + j, j * m + i] = 1.0
    return K


def duplication_and_elimination_matrices(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct D_n (D_n vech(S) = vec(S)) and L_n (L_n vec(X) = vech(X)) in column-major order."""
    k = n * (n + 1) // 2
    D = np.zeros((n * n, k), dtype=float)
    L = np.zeros((k, n * n), dtype=float)
    idx = 0
    for j in range(n):
        for i in range(j, n):
            D[j * n + i, idx] = 1.0
            D[i * n + j, idx] = 1.0
            L[idx, j * n + i] = 1.0
            idx += 1
    return D, L


def vec(A: np.ndarray) -> np.ndarray:
    return A.reshape(-1, order="F")


def vech(S: np.ndarray) -> np.ndarray:
    n = S.shape[0]
    return np.array([S[i, j] for j in range(n) for i in range(j, n)], dtype=float)


def khatri_rao(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Column-wise Kronecker product A o_KR B."""
    assert A.shape[1] == B.shape[1]
    return np.column_stack([np.kron(A[:, j], B[:, j]) for j in range(A.shape[1])])


def verify_structural_operators(seed: int = 1901) -> dict[str, float]:
    """Verify K_{m,n}, D_n, L_n, Khatri-Rao, and Cholesky differential dL."""
    rng = np.random.default_rng(seed)
    m, n = 3, 4
    A = rng.standard_normal((m, n))
    B = rng.standard_normal((2, 3))
    K_mn = commutation_matrix(m, n)
    comm_err = float(np.linalg.norm(K_mn @ vec(A) - vec(A.T)))
    K_pm = commutation_matrix(2, m)
    K_nq = commutation_matrix(n, 3)
    kron_swap_err = float(np.linalg.norm(K_pm @ np.kron(A, B) @ K_nq - np.kron(B, A)))

    S = rng.standard_normal((n, n))
    S = 0.5 * (S + S.T)
    D_n, L_n = duplication_and_elimination_matrices(n)
    dup_err = float(np.linalg.norm(D_n @ vech(S) - vec(S)))
    elim_err = float(np.linalg.norm(L_n @ vec(S) - vech(S)))
    ld_err = float(np.linalg.norm(L_n @ D_n - np.eye(n * (n + 1) // 2)))

    U = rng.standard_normal((5, 3))
    V = rng.standard_normal((4, 3))
    KR = khatri_rao(U, V)
    kr_gram_err = float(np.linalg.norm(KR.T @ KR - (U.T @ U) * (V.T @ V)))

    # Cholesky differential dL = L * Phi(L^{-1} dA L^{-T}) vs central finite difference
    G = rng.standard_normal((n, n))
    A_spd = G @ G.T + 2.0 * np.eye(n)
    H = rng.standard_normal((n, n))
    H = 0.5 * (H + H.T)
    L0 = np.linalg.cholesky(A_spd)
    M = sla.solve_triangular(L0, sla.solve_triangular(L0, H, lower=True).T, lower=True).T
    Phi_M = np.tril(M, -1) + 0.5 * np.diag(np.diag(M))
    dL_analytic = L0 @ Phi_M
    eps = 1e-6
    dL_fd = (np.linalg.cholesky(A_spd + eps * H) - np.linalg.cholesky(A_spd - eps * H)) / (2 * eps)
    chol_diff_err = float(np.linalg.norm(dL_analytic - dL_fd))

    # Wirtinger gradient of real quadratic f(z) = z^H P z (P Hermitian) equals P z
    R_re = rng.standard_normal((4, 4))
    R_im = rng.standard_normal((4, 4))
    P = (R_re + 1j * R_im)
    P = 0.5 * (P + P.conj().T)
    z = rng.standard_normal(4) + 1j * rng.standard_normal(4)
    dz = rng.standard_normal(4) + 1j * rng.standard_normal(4)
    df_analytic = float(2.0 * np.real(np.vdot(P @ z, dz)))
    f_plus = float(np.real(np.vdot(z + eps * dz, P @ (z + eps * dz))))
    f_minus = float(np.real(np.vdot(z - eps * dz, P @ (z - eps * dz))))
    wirtinger_err = abs(df_analytic - (f_plus - f_minus) / (2 * eps))

    return {
        "comm_err": comm_err,
        "kron_swap_err": kron_swap_err,
        "dup_err": dup_err,
        "elim_err": elim_err,
        "ld_err": ld_err,
        "kr_gram_err": kr_gram_err,
        "chol_diff_err": chol_diff_err,
        "wirtinger_err": wirtinger_err,
    }


def verify_crossdomain_engines(seed: int = 1902) -> dict[str, float]:
    """Verify FWL, LOO Hat-Matrix Jackknife+, MinT Reconciliation, Barra Woodbury,
    Thomas O(n) Tridiagonal Sweep, Higham Nearest Correlation Matrix, and FastICA.
    """
    rng = np.random.default_rng(seed)

    # 1. Frisch-Waugh-Lovell Theorem
    n_obs, p1, p2 = 80, 4, 3
    X1 = rng.standard_normal((n_obs, p1))
    X2 = rng.standard_normal((n_obs, p2))
    y = rng.standard_normal(n_obs)
    X_full = np.hstack([X1, X2])
    beta_full = np.linalg.lstsq(X_full, y, rcond=None)[0]
    M1 = np.eye(n_obs) - X1 @ np.linalg.solve(X1.T @ X1, X1.T)
    beta2_fwl = np.linalg.solve(X2.T @ M1 @ X2, X2.T @ M1 @ y)
    fwl_err = float(np.linalg.norm(beta_full[p1:] - beta2_fwl))

    # 2. Exact Leave-One-Out Hat-Matrix Residual r_{(-i)} = r_i / (1 - h_ii)
    P_full = X_full @ np.linalg.solve(X_full.T @ X_full, X_full.T)
    res_in = y - X_full @ beta_full
    h_diag = np.diag(P_full)
    loo_fast = res_in / (1.0 - h_diag)
    loo_exact = np.zeros(n_obs)
    for i in range(n_obs):
        mask = np.arange(n_obs) != i
        b_i = np.linalg.lstsq(X_full[mask], y[mask], rcond=None)[0]
        loo_exact[i] = y[i] - X_full[i] @ b_i
    loo_err = float(np.max(np.abs(loo_fast - loo_exact)))

    # 3. MinT Hierarchical Forecast Reconciliation Projection
    S_agg = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    W_cov = np.diag([1.4, 1.1, 0.7, 0.8, 0.9])
    W_inv = np.linalg.inv(W_cov)
    P_mint = S_agg @ np.linalg.solve(S_agg.T @ W_inv @ S_agg, S_agg.T @ W_inv)
    y_hat = np.array([10.5, 6.2, 3.1, 2.9, 4.0])
    y_tilde = P_mint @ y_hat
    # Coherency check: top = sum(bottom 3), sub = bottom[0] + bottom[1]
    mint_coherency_err = max(abs(y_tilde[0] - np.sum(y_tilde[2:])), abs(y_tilde[1] - (y_tilde[2] + y_tilde[3])))
    mint_idem_err = float(np.linalg.norm(P_mint @ P_mint - P_mint))

    # 4. Barra Factor Covariance Sigma = B Omega B^T + D Woodbury Inversion
    n_assets, k_fac = 200, 10
    B_fac = rng.standard_normal((n_assets, k_fac)) * 0.2
    Omega = np.eye(k_fac) + 0.1 * rng.standard_normal((k_fac, k_fac))
    Omega = Omega @ Omega.T
    D_diag = rng.uniform(0.2, 1.0, size=n_assets)
    Sigma = B_fac @ Omega @ B_fac.T + np.diag(D_diag)
    v = rng.standard_normal(n_assets)
    x_dense = np.linalg.solve(Sigma, v)
    D_inv_v = v / D_diag
    D_inv_B = B_fac / D_diag[:, None]
    M_small = np.linalg.inv(Omega) + B_fac.T @ D_inv_B
    x_woodbury = D_inv_v - D_inv_B @ np.linalg.solve(M_small, B_fac.T @ D_inv_v)
    barra_woodbury_err = float(np.linalg.norm(x_dense - x_woodbury) / np.linalg.norm(x_dense))

    # 5. Thomas O(n) Tridiagonal Sweep on Diagonally Dominant Crank-Nicolson System
    n_tri = 120
    a_sub = np.full(n_tri - 1, -0.4)
    b_main = np.full(n_tri, 2.0)
    c_sup = np.full(n_tri - 1, -0.4)
    rhs = rng.standard_normal(n_tri)
    # Thomas forward elimination & back substitution
    cp = np.zeros(n_tri - 1)
    dp = np.zeros(n_tri)
    cp[0] = c_sup[0] / b_main[0]
    dp[0] = rhs[0] / b_main[0]
    for i in range(1, n_tri - 1):
        denom = b_main[i] - a_sub[i - 1] * cp[i - 1]
        cp[i] = c_sup[i] / denom
        dp[i] = (rhs[i] - a_sub[i - 1] * dp[i - 1]) / denom
    dp[-1] = (rhs[-1] - a_sub[-1] * dp[-2]) / (b_main[-1] - a_sub[-1] * cp[-2])
    x_thomas = np.zeros(n_tri)
    x_thomas[-1] = dp[-1]
    for i in range(n_tri - 2, -1, -1):
        x_thomas[i] = dp[i] - cp[i] * x_thomas[i + 1]
    T_dense = np.diag(b_main) + np.diag(a_sub, -1) + np.diag(c_sup, 1)
    thomas_err = float(np.linalg.norm(T_dense @ x_thomas - rhs))

    # 6. Higham Nearest Correlation Matrix (Alternating PSD + Unit-Diagonal Projection with Dykstra)
    A_bad = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.6], [0.9, -0.6, 1.0]])
    Y = A_bad.copy()
    dS = np.zeros_like(A_bad)
    for _ in range(100):
        R_mat = Y - dS
        vals, vecs = np.linalg.eigh(0.5 * (R_mat + R_mat.T))
        X_psd = vecs @ np.diag(np.maximum(vals, 0.0)) @ vecs.T
        dS = X_psd - R_mat
        Y = X_psd.copy()
        np.fill_diagonal(Y, 1.0)
    higham_min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (Y + Y.T))))
    higham_diag_err = float(np.max(np.abs(np.diag(Y) - 1.0)))

    # 7. FastICA (Whitening + Symmetric Orthogonal Unmixing via tanh contrast)
    t = np.linspace(0.0, 8.0, 2000)
    s1 = np.sin(2.0 * t)
    s2 = np.sign(np.sin(3.0 * t))
    S_true = np.vstack([s1, s2])
    S_true -= S_true.mean(axis=1, keepdims=True)
    S_true /= S_true.std(axis=1, keepdims=True)
    A_mix = np.array([[1.0, 0.6], [0.4, 1.0]])
    X_mix = A_mix @ S_true
    C_x = (X_mix @ X_mix.T) / X_mix.shape[1]
    ev, V = np.linalg.eigh(C_x)
    W_white = V @ np.diag(1.0 / np.sqrt(ev)) @ V.T
    Z = W_white @ X_mix
    W_orth = np.eye(2)
    for _ in range(50):
        WX = W_orth @ Z
        g = np.tanh(WX)
        gp = 1.0 - g**2
        W_new = (g @ Z.T) / Z.shape[1] - np.diag(gp.mean(axis=1)) @ W_orth
        u, _, vh = np.linalg.svd(W_new, full_matrices=False)
        W_orth = u @ vh
    S_hat = W_orth @ Z
    corr = np.abs(np.corrcoef(S_true, S_hat)[:2, 2:])
    fastica_recovery_corr = float(min(max(corr[0, 0], corr[0, 1]), max(corr[1, 0], corr[1, 1])))

    return {
        "fwl_err": fwl_err,
        "loo_err": loo_err,
        "mint_coherency_err": float(mint_coherency_err),
        "mint_idem_err": mint_idem_err,
        "barra_woodbury_err": barra_woodbury_err,
        "thomas_err": thomas_err,
        "higham_min_eig": higham_min_eig,
        "higham_diag_err": higham_diag_err,
        "fastica_recovery_corr": fastica_recovery_corr,
    }


def main() -> None:
    print("Structural Operators & Differentials:", verify_structural_operators())
    print("Cross-Domain Engines:", verify_crossdomain_engines())


if __name__ == "__main__":
    main()
