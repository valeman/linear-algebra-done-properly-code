"""Lab 03: Inner Products, Householder QR Stability, RoPE Givens Rotations & Double Descent.

Companion executable laboratory for Chapter 3 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import math

import numpy as np
import sympy as sp


def classical_gram_schmidt(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classical Gram-Schmidt (CGS) QR factorization (numerically unstable)."""
    m, n = A.shape
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    for j in range(n):
        v = A[:, j].astype(float).copy()
        if j > 0:
            R[:j, j] = Q[:, :j].T @ A[:, j]
            v = v - Q[:, :j] @ R[:j, j]
        R[j, j] = float(np.linalg.norm(v))
        Q[:, j] = v / R[j, j]
    return Q, R


def modified_gram_schmidt(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Modified Gram-Schmidt (MGS) QR factorization (improved orthogonality)."""
    m, n = A.shape
    V = A.astype(float).copy()
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    for j in range(n):
        R[j, j] = float(np.linalg.norm(V[:, j]))
        Q[:, j] = V[:, j] / R[j, j]
        for k in range(j + 1, n):
            R[j, k] = float(Q[:, j] @ V[:, k])
            V[:, k] -= R[j, k] * Q[:, j]
    return Q, R


def householder_qr(A: np.ndarray, positive_diag: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Scale-safe Householder reflection reduced QR factorization (backward stable in float64).

    Uses an overflow-safe hypot reduction for each active column norm, assigns the reflected
    active diagonal directly, and updates trailing columns strictly on supp(v) (rows where
    v_i != 0) with selective power-of-two scaling near float64 overflow/underflow limits so
    untouched components (v_i == 0) and small entries are never shifted down into subnormal
    underflow. When positive_diag=True (default), enforces R[k, k] >= 0 via diagonal sign flip
    (Mezzadri normalization), yielding the unique reduced QR factorization when A has full
    column rank (for m > n, full m x m orthogonal completions Q remain non-unique on the
    orthogonal complement of col(A)).
    """
    m, n = A.shape
    R = A.astype(float).copy()
    Q = np.eye(m, dtype=float)
    fmax = float(np.finfo(float).max)
    fmin = float(np.finfo(float).tiny)
    shift = max(8, int(math.ceil(math.log2(max(4.0 * m, 4.0)))) + 2)
    hi_guard = fmax / float(1 << shift)
    lo_guard = fmin * float(1 << shift)
    for k in range(min(m, n)):
        x = R[k:, k]
        if not np.any(x[1:]):
            continue
        active_norm = math.hypot(*x)
        scale = float(np.max(np.abs(x)))
        x_scaled = x / scale
        norm_x = math.hypot(*x_scaled)
        sign = 1.0 if x_scaled[0] >= 0.0 else -1.0
        v = x_scaled.copy()
        v[0] += sign * norm_x
        v /= math.hypot(*v)
        R[k, k] = -sign * active_norm
        R[k + 1 :, k] = 0.0
        nz = v != 0.0
        vs = v[nz]
        for j in range(k + 1, n):
            col = R[k:, j]
            cs = col[nz]
            cmax = float(np.max(np.abs(cs)))
            if cmax == 0.0:
                continue
            if cmax > hi_guard:
                ds = 2.0 * vs * float(vs @ np.ldexp(cs, -shift))
                big = (np.abs(cs) > hi_guard) | (np.abs(ds) > np.ldexp(fmax, -shift - 1))
                out = cs.copy()
                if np.any(big):
                    rs = np.ldexp(cs[big], -shift) - ds[big]
                    if math.isfinite(math.hypot(*cs)):
                        lim = np.ldexp(fmax, -shift)
                        rs = np.clip(rs, -lim, lim)
                    out[big] = np.ldexp(rs, shift)
                if np.any(~big):
                    out[~big] = cs[~big] - np.ldexp(ds[~big], shift)
                col[nz] = out
            elif cmax < lo_guard:
                cs_s = np.ldexp(cs, shift)
                col[nz] = np.ldexp(cs_s - 2.0 * vs * float(vs @ cs_s), -shift)
            else:
                col[nz] = cs - 2.0 * vs * float(vs @ cs)
        Q[:, k:] -= 2.0 * np.outer(Q[:, k:] @ v, v)
    Q_red, R_red = Q[:, :n], R[:n, :n]
    if positive_diag:
        signs = np.where(np.diag(R_red) < 0.0, -1.0, 1.0)
        Q_red = Q_red * signs[None, :]
        R_red = signs[:, None] * R_red
    return Q_red, R_red


def lauchli_matrix(n: int, eps: float) -> np.ndarray:
    """Construct the (n+1) x n Lauchli matrix with condition number ~ sqrt(n)/eps."""
    A = np.zeros((n + 1, n), dtype=float)
    A[0, :] = 1.0
    for j in range(n):
        A[j + 1, j] = eps
    return A


def qr_orthogonality_benchmark(n: int = 8) -> list[dict[str, float]]:
    """Compare orthogonality loss ||Q^T Q - I||_2 of CGS, MGS, and Householder QR on Lauchli matrices."""
    eps_list = [1e-2, 1e-4, 1e-6, 1e-7, 1e-8]
    rows: list[dict[str, float]] = []
    for eps in eps_list:
        A = lauchli_matrix(n, eps)
        cond_A = float(np.linalg.cond(A))
        I_n = np.eye(n)
        Q_cgs, R_cgs = classical_gram_schmidt(A)
        Q_mgs, R_mgs = modified_gram_schmidt(A)
        Q_hh, R_hh = householder_qr(A)
        rows.append(
            {
                "eps": eps,
                "cond": cond_A,
                "orth_cgs": float(np.linalg.norm(Q_cgs.T @ Q_cgs - I_n, 2)),
                "orth_mgs": float(np.linalg.norm(Q_mgs.T @ Q_mgs - I_n, 2)),
                "orth_hh": float(np.linalg.norm(Q_hh.T @ Q_hh - I_n, 2)),
                "res_hh": float(np.linalg.norm(A - Q_hh @ R_hh, 2) / np.linalg.norm(A, 2)),
            }
        )
    return rows


def normal_equations_vs_qr_least_squares(eps: float = 1e-8) -> dict[str, float]:
    """Show normal equations A^T A x = A^T b collapsing on Lauchli while Householder QR succeeds."""
    A = lauchli_matrix(4, eps)
    # Construct right-hand side b = A x_true + r where r is orthogonal to col(A)
    x_true = np.array([1.0, 2.0, -1.0, 3.0])
    b = A @ x_true

    # Householder QR solve
    Q, R = householder_qr(A)
    x_qr = np.linalg.solve(R, Q.T @ b)

    # Normal equations solve (squares condition number to ~1/eps^2 = 1e16!)
    AtA = A.T @ A
    Atb = A.T @ b
    try:
        x_ne = np.linalg.solve(AtA, Atb)
        err_ne = float(np.linalg.norm(x_ne - x_true, 2) / np.linalg.norm(x_true, 2))
    except np.linalg.LinAlgError:
        err_ne = float("inf")

    err_qr = float(np.linalg.norm(x_qr - x_true, 2) / np.linalg.norm(x_true, 2))
    return {
        "eps": eps,
        "cond_A": float(np.linalg.cond(A)),
        "cond_AtA": float(np.linalg.cond(AtA)),
        "err_normal_eq": err_ne,
        "err_householder_qr": err_qr,
    }


def rope_rotation_matrix(pos: int, d: int, base: float = 10000.0) -> np.ndarray:
    """Build block-diagonal 2x2 orthogonal Givens rotation matrix R_{Theta, pos} for RoPE."""
    assert d % 2 == 0, "RoPE dimension d must be even."
    R = np.zeros((d, d), dtype=float)
    for i in range(d // 2):
        theta = pos * (base ** (-2.0 * i / d))
        c, s = np.cos(theta), np.sin(theta)
        R[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = [[c, -s], [s, c]]
    return R


def verify_rope_symbolic_and_numeric(d: int = 16, m: int = 7, n: int = 19, seed: int = 3) -> dict[str, object]:
    """Verify RoPE orthogonality, norm preservation, and relative-position inner product identity.

    Identity: (R_{Theta, m} q)^T (R_{Theta, n} k) = q^T R_{Theta, n - m} k.
    """
    # Exact symbolic 2D proof in SymPy
    th, mm, nn = sp.symbols("theta m n", real=True)
    R_m_sym = sp.Matrix([[sp.cos(mm * th), -sp.sin(mm * th)], [sp.sin(mm * th), sp.cos(mm * th)]])
    R_n_sym = sp.Matrix([[sp.cos(nn * th), -sp.sin(nn * th)], [sp.sin(nn * th), sp.cos(nn * th)]])
    R_diff_sym = sp.Matrix(
        [[sp.cos((nn - mm) * th), -sp.sin((nn - mm) * th)], [sp.sin((nn - mm) * th), sp.cos((nn - mm) * th)]]
    )
    sym_rel_ok = sp.simplify(R_m_sym.T * R_n_sym - R_diff_sym) == sp.zeros(2)
    sym_orth_ok = sp.simplify(R_m_sym.T * R_m_sym - sp.eye(2)) == sp.zeros(2)

    # Numeric d-dimensional check
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(d)
    k = rng.standard_normal(d)
    R_m = rope_rotation_matrix(m, d)
    R_n = rope_rotation_matrix(n, d)
    R_nm = rope_rotation_matrix(n - m, d)

    orth_err = float(np.linalg.norm(R_m.T @ R_m - np.eye(d), 2))
    norm_err = float(abs(np.linalg.norm(R_m @ q) - np.linalg.norm(q)))
    lhs_dot = float((R_m @ q) @ (R_n @ k))
    rhs_dot = float(q @ (R_nm @ k))
    rel_pos_err = float(abs(lhs_dot - rhs_dot))

    return {
        "sym_orth_ok": bool(sym_orth_ok),
        "sym_relative_pos_ok": bool(sym_rel_ok),
        "orth_err": orth_err,
        "norm_err": norm_err,
        "rel_pos_err": rel_pos_err,
    }


def double_descent_minimum_norm_study(
    n_train: int = 40,
    n_test: int = 300,
    noise_std: float = 0.5,
    n_trials: int = 25,
    p_values: list[int] | None = None,
    seed: int = 21,
) -> list[dict[str, float]]:
    """Measure average test MSE and smallest singular value across the p = n interpolation threshold."""
    if p_values is None:
        p_values = [6, 12, 20, 30, 36, 39, 40, 41, 45, 55, 80, 120, 160]
    rng = np.random.default_rng(seed)
    p_max = max(p_values)
    w_star = np.zeros(p_max)
    w_star[:6] = np.array([1.2, -0.9, 0.7, -0.5, 0.4, -0.3])

    vals_pinv: dict[int, list[float]] = {p: [] for p in p_values}
    acc_ridge = {p: 0.0 for p in p_values}
    acc_smin = {p: 0.0 for p in p_values}
    acc_cond = {p: 0.0 for p in p_values}

    for _ in range(n_trials):
        X_tr_full = rng.standard_normal((n_train, p_max))
        X_te_full = rng.standard_normal((n_test, p_max))
        y_tr = X_tr_full @ w_star + noise_std * rng.standard_normal(n_train)
        y_te_clean = X_te_full @ w_star

        for p in p_values:
            X_tr = X_tr_full[:, :p]
            X_te = X_te_full[:, :p]
            w_pinv = np.linalg.pinv(X_tr) @ y_tr
            lam = 2.0
            # Augmented SVD/QR-safe ridge solve (avoids p x p normal equations when p > n)
            U_s, s_s, Vt_s = np.linalg.svd(X_tr, full_matrices=False)
            w_ridge = Vt_s.T @ ((s_s / (s_s**2 + lam)) * (U_s.T @ y_tr))

            vals_pinv[p].append(float(np.mean((X_te @ w_pinv - y_te_clean) ** 2)))
            acc_ridge[p] += float(np.mean((X_te @ w_ridge - y_te_clean) ** 2))
            s = np.linalg.svd(X_tr, compute_uv=False)
            s_min = float(s[-1])
            acc_smin[p] += s_min
            acc_cond[p] += float(s[0] / max(s_min, 1e-15))

    rows: list[dict[str, float]] = []
    for p in p_values:
        rows.append(
            {
                "p": float(p),
                "mse_pinv": float(np.mean(vals_pinv[p])),
                "mse_pinv_median": float(np.median(vals_pinv[p])),
                "mse_ridge": acc_ridge[p] / n_trials,
                "sigma_min": acc_smin[p] / n_trials,
                "cond": acc_cond[p] / n_trials,
            }
        )
    return rows


def orthogonal_init_depth_stability(
    d: int = 32, depth: int = 64, seed: int = 13
) -> dict[str, list[float] | float]:
    """Compare activation norm propagation through a deep linear network under
    Haar-orthogonal initialization (exact dynamical isometry) vs. i.i.d. Gaussian
    initialization at +/-6% standard-deviation scales (0.94x and 1.06x, i.e.,
    -11.64% and +12.36% in entry variance).
    """
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal(d)
    x0 /= np.linalg.norm(x0)

    x_orth = x0.copy()
    x_gauss_sub = x0.copy()
    x_gauss_sup = x0.copy()
    norms_orth = [1.0]
    norms_sub = [1.0]
    norms_sup = [1.0]

    for _ in range(depth):
        G = rng.standard_normal((d, d))
        Q, R = np.linalg.qr(G)
        # Mezzadri sign normalization for exact Haar measure on O(d)
        Q = Q * np.where(np.diag(R) < 0.0, -1.0, 1.0)[None, :]
        x_orth = Q @ x_orth
        x_gauss_sub = (0.94 * G / np.sqrt(d)) @ x_gauss_sub
        x_gauss_sup = (1.06 * G / np.sqrt(d)) @ x_gauss_sup
        norms_orth.append(float(np.linalg.norm(x_orth)))
        norms_sub.append(float(np.linalg.norm(x_gauss_sub)))
        norms_sup.append(float(np.linalg.norm(x_gauss_sup)))

    return {
        "depth": float(depth),
        "norms_orth": norms_orth,
        "norms_gauss_sub": norms_sub,
        "norms_gauss_sup": norms_sup,
        "orth_final_err": abs(norms_orth[-1] - 1.0),
        "gauss_sub_final": norms_sub[-1],
        "gauss_sup_final": norms_sup[-1],
    }


if __name__ == "__main__":
    print("=== Lab 03: Householder QR, RoPE & Double Descent ===")
    for r in qr_orthogonality_benchmark():
        print(
            f"eps={r['eps']:.0e} cond={r['cond']:.1e} | CGS={r['orth_cgs']:.2e} | "
            f"MGS={r['orth_mgs']:.2e} | HH={r['orth_hh']:.2e}"
        )
    print("Normal Eq vs QR:", normal_equations_vs_qr_least_squares())
    print("RoPE verification:", verify_rope_symbolic_and_numeric())
    dd = double_descent_minimum_norm_study()
    for r in dd:
        if int(r["p"]) in {12, 30, 40, 80, 160}:
            print(
                f"p={int(r['p']):3d} | sigma_min={r['sigma_min']:.3f} | "
                f"MSE(pinv)={r['mse_pinv']:.3f} | MSE(ridge)={r['mse_ridge']:.3f}"
            )
