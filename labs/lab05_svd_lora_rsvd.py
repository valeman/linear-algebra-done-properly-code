"""Lab 05: SVD, Eckart-Young-Mirsky, Randomized SVD, Pseudoinverses & LoRA Compression.

Companion executable laboratory for Chapter 5 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import time
import numpy as np


def verify_eckart_young_and_penrose(m: int = 40, n: int = 30, k: int = 6, seed: int = 12) -> dict[str, float | bool]:
    """Verify Eckart-Young-Mirsky optimal rank-k error and all four Moore-Penrose axioms."""
    rng = np.random.default_rng(seed)
    U_raw, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V_raw, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sigmas = np.geomspace(20.0, 0.05, n)
    A = (U_raw * sigmas) @ V_raw.T

    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    A_k = (U[:, :k] * s[:k]) @ Vt[:k, :]

    err_spec = float(np.linalg.norm(A - A_k, 2))
    err_frob = float(np.linalg.norm(A - A_k, "fro"))
    theory_spec = float(s[k])
    theory_frob = float(np.sqrt(np.sum(s[k:] ** 2)))

    # Moore-Penrose pseudoinverse on rank-deficient matrix A_k
    s_pinv = np.where(s > 1e-12, 1.0 / s, 0.0)
    s_pinv[k:] = 0.0
    A_k_pinv = (Vt.T * s_pinv) @ U.T

    p1 = float(np.linalg.norm(A_k @ A_k_pinv @ A_k - A_k, 2))
    p2 = float(np.linalg.norm(A_k_pinv @ A_k @ A_k_pinv - A_k_pinv, 2))
    p3 = float(np.linalg.norm((A_k @ A_k_pinv).T - (A_k @ A_k_pinv), 2))
    p4 = float(np.linalg.norm((A_k_pinv @ A_k).T - (A_k_pinv @ A_k), 2))

    return {
        "spec_err_diff": abs(err_spec - theory_spec),
        "frob_err_diff": abs(err_frob - theory_frob),
        "penrose_max_err": max(p1, p2, p3, p4),
        "sigma_k_plus_1": theory_spec,
        "frob_tail": theory_frob,
    }


def randomized_svd(
    A: np.ndarray, k: int, oversample: int = 8, n_power: int = 2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halko-Martinsson-Tropp randomized SVD with subspace power iteration (real or complex A)."""
    rng = np.random.default_rng(seed)
    m, n = A.shape
    l_dim = min(k + oversample, min(m, n))
    if np.iscomplexobj(A):
        Omega = (rng.standard_normal((n, l_dim)) + 1j * rng.standard_normal((n, l_dim))) / np.sqrt(2.0)
    else:
        Omega = rng.standard_normal((n, l_dim))
    Y = A @ Omega
    Q, _ = np.linalg.qr(Y, mode="reduced")
    A_H = A.conj().T
    for _ in range(n_power):
        Z, _ = np.linalg.qr(A_H @ Q, mode="reduced")
        Q, _ = np.linalg.qr(A @ Z, mode="reduced")
    B = Q.conj().T @ A
    Ub, s, Vh = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    return U[:, :k], s[:k], Vh[:k, :]


def benchmark_rsvd_vs_exact(
    m: int = 500, n: int = 400, k: int = 16, n_repeats: int = 7, seed: int = 42
) -> list[dict[str, float]]:
    """Compare exact thin SVD (full_matrices=False, all min(m,n) singular values) vs randomized SVD."""
    rng = np.random.default_rng(seed)
    U_raw, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V_raw, _ = np.linalg.qr(rng.standard_normal((n, n)))
    idx = np.arange(1, n + 1, dtype=float)
    sigmas = 1.0 / (idx**1.25)
    A = (U_raw * sigmas) @ V_raw.T

    # Untimed BLAS/LAPACK warmup for both exact thin SVD (full_matrices=False) and randomized SVD
    for _ in range(2):
        np.linalg.svd(A, full_matrices=False)
        randomized_svd(A, k=k, oversample=8, n_power=2, seed=seed)

    exact_times: list[float] = []
    U_ex = s_ex = Vt_ex = None
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        # Exact thin SVD: computes m x min(m, n) left factor and all min(m, n) singular values
        U_ex, s_ex, Vt_ex = np.linalg.svd(A, full_matrices=False)
        exact_times.append((time.perf_counter() - t0) * 1e3)
    t_exact = float(np.median(exact_times))
    A_ex = (U_ex[:, :k] * s_ex[:k]) @ Vt_ex[:k, :]
    opt_spec = float(np.linalg.norm(A - A_ex, 2))
    opt_frob = float(np.linalg.norm(A - A_ex, "fro"))

    rows: list[dict[str, float]] = []
    for q in [0, 1, 2]:
        rsvd_times: list[float] = []
        U_r = s_r = Vt_r = None
        for _ in range(n_repeats):
            t1 = time.perf_counter()
            # Pair the exact same random Gaussian sketch across q = 0, 1, 2
            U_r, s_r, Vt_r = randomized_svd(A, k=k, oversample=8, n_power=q, seed=seed)
            rsvd_times.append((time.perf_counter() - t1) * 1e3)
        t_rsvd = float(np.median(rsvd_times))
        A_r = (U_r * s_r) @ Vt_r
        err_spec = float(np.linalg.norm(A - A_r, 2))
        err_frob = float(np.linalg.norm(A - A_r, "fro"))
        rows.append(
            {
                "q": float(q),
                "n_repeats": float(n_repeats),
                "opt_spec": opt_spec,
                "rsvd_spec": err_spec,
                "spec_ratio": err_spec / opt_spec,
                "frob_ratio": err_frob / opt_frob,
                "t_exact_ms": t_exact,
                "t_rsvd_ms": t_rsvd,
                "speedup": t_exact / max(t_rsvd, 1e-12),
            }
        )
    return rows


def lora_compression_and_spectral_bounds(
    d: int = 256, decay_alpha: float = 1.5, seed: int = 7
) -> list[dict[str, float]]:
    """Quantify LoRA rank-r parameter compression vs. captured energy and spectral error."""
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((d, d)))
    V, _ = np.linalg.qr(rng.standard_normal((d, d)))
    sigmas = 1.0 / (np.arange(1, d + 1, dtype=float) ** decay_alpha)
    dW = (U * sigmas) @ V.T
    total_energy = float(np.sum(sigmas**2))

    rows: list[dict[str, float]] = []
    for r in [1, 2, 4, 8, 16, 32, 64]:
        # LoRA factorizes dW ~ B A where B in R^{d x r}, A in R^{r x d}
        B = U[:, :r] * np.sqrt(sigmas[:r])
        A_fac = (np.sqrt(sigmas[:r])[:, None]) * V[:, :r].T
        approx = B @ A_fac
        rel_spec_err = float(np.linalg.norm(dW - approx, 2) / sigmas[0])
        energy_retained = float(np.sum(sigmas[:r] ** 2) / total_energy)
        param_ratio = float((2 * d * r) / (d * d))
        rows.append(
            {
                "rank": float(r),
                "param_pct": 100.0 * param_ratio,
                "energy_pct": 100.0 * energy_retained,
                "rel_spec_err": rel_spec_err,
            }
        )
    return rows


def lora_gradient_and_svt_completion_demo(
    d: int = 32, rank_true: int = 3, rank_lora: int = 4, seed: int = 11
) -> dict[str, object]:
    """Finite-step demonstration of (1) LoRA rank-r gradient descent (B_0 = 0, A_0 ~ N)
    and (2) dual Singular Value Thresholding (SVT) for constrained nuclear-norm matrix completion
    (min tau ||X||_* + 0.5 ||X||_F^2 s.t. P_Omega(X) = P_Omega(M), distinct from primal
    proximal-gradient updates on penalized completion) with entries observed independently at
    probability 0.55.

    Logging convention: lora_errs[t] and svt_errs[t] record the relative Frobenius error after
    t updates (t = 0..249), so lora_final_err / svt_final_err report the step-249 observation
    (matching Figure 5.1); post-250th-update errors are also returned separately.
    """
    if not (1 <= rank_true <= d):
        raise ValueError(f"Expected 1 <= rank_true <= d ({d}), got rank_true={rank_true}.")
    if not (1 <= rank_lora <= d):
        raise ValueError(f"Expected 1 <= rank_lora <= d ({d}), got rank_lora={rank_lora}.")
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((d, d)))
    V, _ = np.linalg.qr(rng.standard_normal((d, d)))
    sigmas = 1.0 / (np.arange(1, d + 1, dtype=float) ** 1.5)
    dW = (U * sigmas) @ V.T
    dW_norm = float(np.linalg.norm(dW, "fro"))

    # 1) LoRA gradient flow on 0.5 ||(alpha/r) B A - dW||_F^2 with B_0 = 0, A_0 ~ N(0, 1/d)
    alpha = float(rank_lora)
    scale = alpha / rank_lora
    A_fac = rng.standard_normal((rank_lora, d)) / np.sqrt(d)
    B_fac = np.zeros((d, rank_lora), dtype=float)
    lr = 0.35
    lora_errs: list[float] = []
    ey_opt = float(
        np.linalg.norm(
            dW - (U[:, :rank_lora] * sigmas[:rank_lora]) @ V[:, :rank_lora].T, "fro"
        )
        / dW_norm
    )
    for _ in range(250):
        res = scale * (B_fac @ A_fac) - dW
        lora_errs.append(float(np.linalg.norm(res, "fro") / dW_norm))
        gB = scale * (res @ A_fac.T)
        gA = scale * (B_fac.T @ res)
        B_fac -= lr * gB
        A_fac -= lr * gA
    lora_post_250_err = float(np.linalg.norm(scale * (B_fac @ A_fac) - dW, "fro") / dW_norm)

    # 2) Dual SVT completion on a rank-rank_true matrix with entries observed independently at p = 0.55
    U3, _ = np.linalg.qr(rng.standard_normal((d, rank_true)))
    V3, _ = np.linalg.qr(rng.standard_normal((d, rank_true)))
    if rank_true == 3:
        true_sigmas = np.array([15.0, 10.0, 6.0])
    elif rank_true == 1:
        true_sigmas = np.array([15.0])
    else:
        true_sigmas = np.geomspace(15.0, 6.0, rank_true)
    M_true = (U3 * true_sigmas) @ V3.T
    M_true_norm = float(np.linalg.norm(M_true, "fro"))
    mask = rng.random((d, d)) < 0.55
    M_obs = M_true * mask

    Y = np.zeros_like(M_true)
    tau = 12.0
    delta = 1.4
    svt_errs: list[float] = []
    for _ in range(250):
        u_y, s_y, vt_y = np.linalg.svd(Y, full_matrices=False)
        X_cur = (u_y * np.maximum(s_y - tau, 0.0)) @ vt_y
        svt_errs.append(float(np.linalg.norm(X_cur - M_true, "fro") / M_true_norm))
        Y = Y + delta * ((M_obs - X_cur * mask))
    u_y, s_y, vt_y = np.linalg.svd(Y, full_matrices=False)
    X_post_250 = (u_y * np.maximum(s_y - tau, 0.0)) @ vt_y
    svt_post_250_err = float(np.linalg.norm(X_post_250 - M_true, "fro") / M_true_norm)

    return {
        "ey_opt_rel_frob": ey_opt,
        "lora_rel_errs": lora_errs,
        "lora_final_err": lora_errs[-1],
        "lora_err_after_249_updates": lora_errs[-1],
        "lora_err_after_250_updates": lora_post_250_err,
        "svt_rel_errs": svt_errs,
        "svt_final_err": svt_errs[-1],
        "svt_err_after_249_updates": svt_errs[-1],
        "svt_err_after_250_updates": svt_post_250_err,
        "mask_prob": 0.55,
        "mask_observed_count": int(np.sum(mask)),
        "mask_observed_fraction": float(np.mean(mask)),
    }


def golub_kahan_bidiagonalization_and_tikhonov_ivanov(
    m: int = 12, n: int = 8, seed: int = 17
) -> dict[str, float]:
    """Pedagogical dense Golub-Kahan Householder bidiagonalization U^T A V = B (m >= n >= 1)
    and Tikhonov (1963) <-> Ivanov (1962) Lagrange duality check.

    Note: Packed Householder reflectors reduce A to B in 4 m n^2 - (4/3) n^3 flops; this
    pedagogical routine explicitly accumulates full dense orthogonal factors U (O(m^2 n)
    extra flops) and V (O(n^3) extra flops).
    """
    if n < 1 or m < n:
        raise ValueError(f"Expected m >= n >= 1 for Golub-Kahan bidiagonalization, got m={m}, n={n}.")
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, n))
    B = A.copy()
    U = np.eye(m)
    V = np.eye(n)

    def householder_vec(x: np.ndarray) -> np.ndarray:
        nx = float(np.linalg.norm(x))
        if nx == 0.0:
            return np.zeros_like(x)
        v = x.copy()
        v[0] += (1.0 if x[0] >= 0.0 else -1.0) * nx
        nv = float(np.linalg.norm(v))
        return v / nv if nv > 0.0 else np.zeros_like(x)

    for k in range(n):
        u = householder_vec(B[k:, k])
        B[k:, k:] -= 2.0 * np.outer(u, u @ B[k:, k:])
        U[:, k:] -= 2.0 * np.outer(U[:, k:] @ u, u)
        if k < n - 2:
            v = householder_vec(B[k, k + 1 :])
            B[k:, k + 1 :] -= 2.0 * np.outer(B[k:, k + 1 :] @ v, v)
            V[:, k + 1 :] -= 2.0 * np.outer(V[:, k + 1 :] @ v, v)

    # Zero numerical dust outside bidiagonal band to confirm exact band structure
    off_band_mask = np.ones((m, n), dtype=bool)
    for k in range(n):
        off_band_mask[k, k] = False
        if k + 1 < n:
            off_band_mask[k, k + 1] = False
    off_band_vals = B[off_band_mask]
    off_band_err = float(np.max(np.abs(off_band_vals))) if off_band_vals.size > 0 else 0.0
    recon_err = float(np.linalg.norm(U.T @ A @ V - B, 2))
    sv_err = float(np.max(np.abs(np.linalg.svd(B, compute_uv=False) - np.linalg.svd(A, compute_uv=False))))

    # Tikhonov <-> Ivanov KKT duality: x_lam = argmin ||A x - b||_2^2 + lam ||x||_2^2
    # is the exact Ivanov quasi-solution for radius R = ||x_lam||_2: A^T(A x_lam - b) + lam x_lam = 0.
    b = rng.standard_normal(m)
    lam = 0.5
    u_a, s_a, vt_a = np.linalg.svd(A, full_matrices=False)
    x_tikh = (vt_a.T * (s_a / (s_a**2 + lam))) @ (u_a.T @ b)
    kkt_res = float(np.linalg.norm(A.T @ (A @ x_tikh - b) + lam * x_tikh, 2))
    x_ols = (vt_a.T * (1.0 / s_a)) @ (u_a.T @ b)
    radius_R = float(np.linalg.norm(x_tikh, 2))
    ols_norm = float(np.linalg.norm(x_ols, 2))

    return {
        "gk_off_band_err": off_band_err,
        "gk_recon_err": recon_err,
        "gk_sv_err": sv_err,
        "tikhonov_ivanov_kkt_err": kkt_res,
        "ivanov_radius_R": radius_R,
        "ols_norm": ols_norm,
    }


def verify_maxvol_skeleton_and_cs_angles() -> dict[str, float]:
    """Verify Tyrtyshnikov MaxVol skeleton approximation (CUR) & CS principal angles."""
    rng = np.random.default_rng(505)
    m, n, r = 40, 40, 5
    # Exact rank-r matrix + small smooth perturbation (Cauchy-like kernel)
    xs = np.linspace(0.5, 4.5, m)
    ys = np.linspace(0.5, 4.5, n)
    A_smooth = 1.0 / (xs[:, None] + ys[None, :])
    U, s, Vt = np.linalg.svd(A_smooth, full_matrices=False)
    A_exact = (U[:, :r] * s[:r]) @ Vt[:r, :]

    def maxvol_rows(Q: np.ndarray, tol: float = 1.01, max_iter: int = 200) -> np.ndarray:
        """Goreinov-Tyrtyshnikov-Zamarashkin MaxVol greedy row-volume maximizer."""
        _, k = Q.shape
        from scipy.linalg import lu

        P, _, _ = lu(Q)
        idx = np.argmax(P, axis=0)[:k].copy()
        B = Q @ np.linalg.inv(Q[idx, :])
        for _ in range(max_iter):
            i_max, j_max = np.unravel_index(np.argmax(np.abs(B)), B.shape)
            val = abs(B[i_max, j_max])
            if val <= tol:
                break
            idx[j_max] = i_max
            col = B[:, j_max].copy()
            row = B[i_max, :].copy()
            row[j_max] -= 1.0
            B -= np.outer(col, row) / B[i_max, j_max]
        return idx

    # Exact rank-r skeleton reconstruction A = C A_hat^{-1} R
    row_idx = maxvol_rows(U[:, :r])
    col_idx = maxvol_rows(Vt[:r, :].T)
    C_ex = A_exact[:, col_idx]
    R_ex = A_exact[row_idx, :]
    Ahat_ex = A_exact[np.ix_(row_idx, col_idx)]
    skel_exact_err = float(np.linalg.norm(A_exact - C_ex @ np.linalg.inv(Ahat_ex) @ R_ex))

    # Smooth Cauchy kernel MaxVol vs Eckart-Young Chebyshev bound (r+1)*sigma_{r+1}
    C_sm = A_smooth[:, col_idx]
    R_sm = A_smooth[row_idx, :]
    Ahat_sm = A_smooth[np.ix_(row_idx, col_idx)]
    A_cur = C_sm @ np.linalg.inv(Ahat_sm) @ R_sm
    cur_cheb_err = float(np.max(np.abs(A_smooth - A_cur)))
    sigma_rp1 = float(s[r])
    gtz_bound = (r + 1) * sigma_rp1

    # CS Decomposition & Principal Angles between two k=4 subspaces in R^12
    Q1, _ = np.linalg.qr(rng.normal(size=(12, 4)))
    Q2, _ = np.linalg.qr(Q1 + 0.25 * rng.normal(size=(12, 4)))
    cos_sv = np.clip(np.linalg.svd(Q1.T @ Q2, compute_uv=False), 0.0, 1.0)
    sin_sv = np.linalg.svd((np.eye(12) - Q1 @ Q1.T) @ Q2, compute_uv=False)
    # Match sin_sv ascending with cos_sv descending: cos^2 + sin^2 = 1
    pythag_err = float(np.max(np.abs(cos_sv**2 + sin_sv[::-1] ** 2 - 1.0)))
    max_angle_deg = float(np.degrees(np.arccos(cos_sv[-1])))
    return {
        "skel_exact_err": skel_exact_err,
        "cur_cheb_err": cur_cheb_err,
        "sigma_rp1": sigma_rp1,
        "gtz_bound": gtz_bound,
        "cs_pythag_err": pythag_err,
        "max_principal_angle_deg": max_angle_deg,
    }


if __name__ == "__main__":
    print("=== Lab 05: SVD, Randomized SVD & LoRA ===")
    print("Eckart-Young & Penrose:", verify_eckart_young_and_penrose())
    print("Golub-Kahan & Tikhonov-Ivanov:", golub_kahan_bidiagonalization_and_tikhonov_ivanov())
    print("MaxVol Skeleton & CS Angles:", verify_maxvol_skeleton_and_cs_angles())
    for row in benchmark_rsvd_vs_exact():
        print(
            f"q={int(row['q'])} | spec_ratio={row['spec_ratio']:.4f} | "
            f"frob_ratio={row['frob_ratio']:.4f} | speedup={row['speedup']:.1f}x"
        )
    for row in lora_compression_and_spectral_bounds():
        print(
            f"r={int(row['rank']):2d} | params={row['param_pct']:5.1f}% | "
            f"energy={row['energy_pct']:6.2f}% | rel_spec_err={row['rel_spec_err']:.4f}"
        )
    demo = lora_gradient_and_svt_completion_demo()
    print(f"LoRA GD final={demo['lora_final_err']:.4f} (EY={demo['ey_opt_rel_frob']:.4f}) | SVT final={demo['svt_final_err']:.4f}")
