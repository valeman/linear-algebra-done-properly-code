"""Lab 16: Conditioning, Mixed-Precision Stability, CG/GMRES & Stochastic Lanczos Quadrature.

Companion executable laboratory for Chapter 16 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import math
import numpy as np
import scipy.linalg as sla
import sympy as sp


def verify_cg_finite_termination_symbolic() -> dict[str, object]:
    """Symbolically verify Conjugate Gradient exact 3-step termination and A-conjugacy
    of search directions on an exact 3x3 SPD integer matrix.
    """
    A = sp.Matrix([[4, 1, 0], [1, 3, 1], [0, 1, 2]])
    b = sp.Matrix([1, 2, 3])
    x = sp.zeros(3, 1)
    r = b - A * x
    p = r.copy()
    ps = [p.copy()]
    rs = [r.copy()]
    for _ in range(3):
        Ap = A * p
        alpha = (r.T * r)[0] / (p.T * Ap)[0]
        x = x + alpha * p
        r_new = r - alpha * Ap
        if r_new == sp.zeros(3, 1):
            break
        beta = (r_new.T * r_new)[0] / (r.T * r)[0]
        p = r_new + beta * p
        r = r_new
        ps.append(p.copy())
        rs.append(r.copy())

    exact_sol = A.LUsolve(b)
    # Check pairwise A-conjugacy p_i^T A p_j = 0 for i != j
    a_conj_ok = all((ps[i].T * A * ps[j])[0] == 0 for i in range(len(ps)) for j in range(i + 1, len(ps)))
    r_orth_ok = all((rs[i].T * rs[j])[0] == 0 for i in range(len(rs)) for j in range(i + 1, len(rs)))
    return {
        "n_steps": len(ps),
        "x_cg": [str(x[i]) for i in range(3)],
        "exact_match": bool(x == exact_sol),
        "a_conjugate_ok": bool(a_conj_ok),
        "r_orthogonal_ok": bool(r_orth_ok),
    }


def _frexp_exp(val: float) -> int:
    """Return integer exponent e from math.frexp(val) so 0.5 <= ldexp(val, -e) < 1.0."""
    _, exp = math.frexp(val)
    return int(exp)


def _ldexp_safe(arr: np.ndarray, exp: int) -> np.ndarray:
    """Exact power-of-two scaling arr * 2**exp via integer exponent shifts only."""
    out = np.asarray(arr, dtype=float).copy()
    if exp == 0 or out.size == 0:
        return out
    rem = int(exp)
    with np.errstate(over="ignore", under="ignore"):
        while rem != 0:
            step = max(-1022, min(1022, rem))
            out = np.ldexp(out, step)
            rem -= step
    return out


def _scaled_norm_exp(v: np.ndarray) -> tuple[float, int]:
    """Return (norm_unit, exp) such that ||v||_2 = norm_unit * 2**exp without overflow/underflow."""
    arr = np.asarray(v, dtype=float)
    if arr.size == 0:
        return 0.0, 0
    if not np.all(np.isfinite(arr)):
        return float(np.linalg.norm(arr)), 0
    m = float(np.max(np.abs(arr)))
    if m == 0.0:
        return 0.0, 0
    exp = _frexp_exp(m)
    scaled = _ldexp_safe(arr, -exp)
    return float(np.sqrt(np.dot(scaled, scaled))), exp


def _scaled_norm(v: np.ndarray) -> float:
    """Overflow/underflow-safe Euclidean norm via integer-exponent scaling."""
    norm_u, exp = _scaled_norm_exp(v)
    if norm_u == 0.0 or not math.isfinite(norm_u):
        return norm_u
    return float(_ldexp_safe(np.array([norm_u], dtype=float), exp)[0])


def _true_rel_residual(
    A_n: np.ndarray,
    e_A: int,
    x: np.ndarray,
    b_n: np.ndarray,
    e_b: int,
    b_n_norm: float,
    tol: float = 1e-14,
) -> float:
    """Overflow/underflow-safe true relative residual ||b - A x||_2 / ||b||_2 on final finite x.

    Uses exact power-of-two exponent shifts (zero mantissa rounding) and checks compensated
    FMA/fsum dot products near tolerance to prevent catastrophic cancellation from masking
    residuals above tol.
    """
    if not np.all(np.isfinite(x)):
        return math.inf
    x_max = float(np.max(np.abs(x))) if x.size else 0.0
    if x_max == 0.0:
        return 1.0
    e_x = _frexp_exp(x_max)
    x_u = _ldexp_safe(x, -e_x)
    e_ax = e_A + e_x
    e_ref = max(e_b, e_ax)

    ax_u = A_n @ x_u
    res_u = _ldexp_safe(b_n, e_b - e_ref) - _ldexp_safe(ax_u, e_ax - e_ref)
    res_norm_u, e_res_u = _scaled_norm_exp(res_u)
    rel_fp64 = float(_ldexp_safe(np.array([res_norm_u / b_n_norm], dtype=float), (e_ref - e_b) + e_res_u)[0])

    # When A*x and b are at comparable scale and fp64 residual is near/below tol, verify
    # with error-free TwoProd (math.fma) + math.fsum so cancellation cannot hide error > tol.
    n = b_n.shape[0]
    if abs(e_b - e_ax) <= 60 and n <= 256 and rel_fp64 <= max(100.0 * tol, 1e-10):
        b_at_ax = _ldexp_safe(b_n, e_b - e_ax)
        r_comp = np.empty(n, dtype=float)
        has_fma = hasattr(math, "fma")
        for i in range(n):
            terms = [-float(b_at_ax[i])]
            row = A_n[i]
            for j in range(n):
                aij = float(row[j])
                xj = float(x_u[j])
                p = aij * xj
                if has_fma:
                    err = math.fma(aij, xj, -p)
                else:
                    c = 134217729.0 * aij
                    a_hi = c - (c - aij)
                    a_lo = aij - a_hi
                    c = 134217729.0 * xj
                    x_hi = c - (c - xj)
                    x_lo = xj - x_hi
                    err = ((a_hi * x_hi - p) + a_hi * x_lo + a_lo * x_hi) + a_lo * x_lo
                terms.append(p)
                terms.append(err)
            r_comp[i] = math.fsum(terms)
        c_norm_u, e_c = _scaled_norm_exp(r_comp)
        rel_comp = float(_ldexp_safe(np.array([c_norm_u / b_n_norm], dtype=float), (e_ax - e_b) + e_c)[0])
        return max(rel_fp64, rel_comp)
    return rel_fp64


def conjugate_gradient(
    A: np.ndarray,
    b: np.ndarray,
    M_inv: np.ndarray | None = None,
    max_iter: int = 80,
    x_true: np.ndarray | None = None,
    tol: float = 1e-14,
    return_status: bool = False,
) -> tuple[np.ndarray, list[float], list[float]] | tuple[np.ndarray, list[float], list[float], str]:
    """Run (Preconditioned) Conjugate Gradient on SPD A x = b with componentwise zero check,
    integer-exponent power-of-two scaling, true relative residual verification on the final
    finite iterate, and explicit exit status ('converged', 'stagnated', 'overflow',
    'breakdown', 'nonfinite', or 'max_iter' when return_status=True).
    """
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    n = b_arr.shape[0]
    x = np.zeros(n, dtype=float)

    def _pack(
        x_out: np.ndarray, res_hist: list[float], a_hist: list[float], status: str
    ) -> tuple[np.ndarray, list[float], list[float]] | tuple[np.ndarray, list[float], list[float], str]:
        return (x_out, res_hist, a_hist, status) if return_status else (x_out, res_hist, a_hist)

    if not (np.all(np.isfinite(A_arr)) and np.all(np.isfinite(b_arr))):
        return _pack(x, [math.nan], ([math.nan] if x_true is not None else []), "nonfinite")

    if np.all(b_arr == 0.0):
        return _pack(x, [0.0], ([0.0] if x_true is not None else []), "converged")

    if max_iter <= 0:
        return _pack(x, [1.0], ([1.0] if x_true is not None else []), "max_iter")

    b_max = float(np.max(np.abs(b_arr)))
    e_b = _frexp_exp(b_max)
    b_n = _ldexp_safe(b_arr, -e_b)
    b_n_norm = float(np.sqrt(np.dot(b_n, b_n)))

    a_max = float(np.max(np.abs(A_arr))) if A_arr.size else 0.0
    if a_max == 0.0:
        return _pack(x, [1.0], ([1.0] if x_true is not None else []), "breakdown")
    e_A = _frexp_exp(a_max)
    A_n = _ldexp_safe(A_arr, -e_A)

    if M_inv is not None:
        M_arr = np.asarray(M_inv, dtype=float)
        if not np.all(np.isfinite(M_arr)):
            return _pack(x, [math.nan], ([math.nan] if x_true is not None else []), "nonfinite")
        m_max = float(np.max(np.abs(M_arr))) if M_arr.size else 0.0
        if m_max == 0.0:
            return _pack(x, [1.0], ([1.0] if x_true is not None else []), "breakdown")
        e_M = _frexp_exp(m_max)
        M_inv_n: np.ndarray | None = _ldexp_safe(M_arr, -e_M)
    else:
        M_inv_n = None

    x_n = np.zeros(n, dtype=float)
    r = b_n.copy()
    z = r if M_inv_n is None else (M_inv_n @ r)
    p = z.copy()
    rz = float(np.dot(r, z))
    rel_res = [1.0]

    if x_true is not None:
        x_true_arr = np.asarray(x_true, dtype=float)
        xt_max = float(np.max(np.abs(x_true_arr))) if x_true_arr.size else 0.0
        if xt_max > 0.0 and np.all(np.isfinite(x_true_arr)):
            e_xt = _frexp_exp(xt_max)
            xt_u = _ldexp_safe(x_true_arr, -e_xt)
            e0_sq = float(xt_u @ (A_n @ xt_u))
            e0_a = float(np.sqrt(e0_sq)) if e0_sq > 0.0 else 0.0
            a_errs = [1.0 if e0_a > 0.0 else 0.0]
        else:
            e_xt = 0
            e0_a = 0.0
            a_errs = [0.0]
    else:
        x_true_arr = None
        e_xt = 0
        e0_a = 1.0
        a_errs = []

    if rz <= 0.0 or not np.isfinite(rz):
        return _pack(x, rel_res, a_errs, "breakdown")

    delta_exp = e_b - e_A
    best_x = np.zeros(n, dtype=float)
    best_true_rel = 1.0
    prev_refresh_rel = math.inf
    status = "max_iter"

    for _ in range(max_iter):
        Ap = A_n @ p
        pAp = float(np.dot(p, Ap))
        if pAp <= 0.0 or not np.isfinite(pAp):
            status = "breakdown"
            break
        alpha = rz / pAp
        x_n_new = x_n + alpha * p
        if np.array_equal(x_n_new, x_n):
            x_cand = _ldexp_safe(x_n, delta_exp)
            if not np.all(np.isfinite(x_cand)):
                rel_res[-1] = math.inf
                return _pack(x_cand, rel_res, a_errs, "overflow")
            true_rel = _true_rel_residual(A_n, e_A, x_cand, b_n, e_b, b_n_norm, tol=tol)
            if true_rel < best_true_rel:
                best_x = x_cand.copy()
                best_true_rel = true_rel
            rel_res[-1] = best_true_rel
            status = "converged" if best_true_rel <= tol else "stagnated"
            return _pack(best_x, rel_res, a_errs, status)

        x_n = x_n_new
        r = r - alpha * Ap
        r_rel = _scaled_norm(r) / b_n_norm
        rel_res.append(r_rel)

        if x_true_arr is not None:
            if e0_a > 0.0:
                x_cur = _ldexp_safe(x_n, delta_exp)
                e_u = _ldexp_safe(x_cur - x_true_arr, -e_xt)
                a_errs.append(max(float(np.sqrt(max(float(e_u @ (A_n @ e_u)), 0.0))) / e0_a, 1e-16))
            else:
                a_errs.append(0.0)

        if r_rel <= tol:
            x_cand = _ldexp_safe(x_n, delta_exp)
            if not np.all(np.isfinite(x_cand)):
                rel_res[-1] = math.inf
                return _pack(x_cand, rel_res, a_errs, "overflow")
            true_rel = _true_rel_residual(A_n, e_A, x_cand, b_n, e_b, b_n_norm, tol=tol)
            if true_rel < best_true_rel:
                best_x = x_cand.copy()
                best_true_rel = true_rel
            if true_rel <= tol:
                rel_res[-1] = true_rel
                return _pack(x_cand, rel_res, a_errs, "converged")
            # Recursive residual hit tol while true residual still exceeds tol:
            # refresh residual once (or while making >=2x progress); otherwise stagnated.
            if true_rel < 0.5 * prev_refresh_rel:
                prev_refresh_rel = true_rel
                r = b_n - A_n @ x_n
                z = r if M_inv_n is None else (M_inv_n @ r)
                rz_new = float(np.dot(r, z))
                if rz_new <= 0.0 or not np.isfinite(rz_new):
                    rel_res[-1] = best_true_rel
                    return _pack(best_x, rel_res, a_errs, "stagnated")
                p = z.copy()
                rz = rz_new
                continue
            rel_res[-1] = best_true_rel
            return _pack(best_x, rel_res, a_errs, "stagnated")

        z = r if M_inv_n is None else (M_inv_n @ r)
        rz_new = float(np.dot(r, z))
        if rz_new <= 0.0 or not np.isfinite(rz_new):
            if rz_new == 0.0 and M_inv_n is None:
                x_cand = _ldexp_safe(x_n, delta_exp)
                if not np.all(np.isfinite(x_cand)):
                    rel_res[-1] = math.inf
                    return _pack(x_cand, rel_res, a_errs, "overflow")
                true_rel = _true_rel_residual(A_n, e_A, x_cand, b_n, e_b, b_n_norm, tol=tol)
                if true_rel < best_true_rel:
                    best_x = x_cand.copy()
                    best_true_rel = true_rel
                rel_res[-1] = best_true_rel
                status = "converged" if best_true_rel <= tol else "stagnated"
                return _pack(best_x, rel_res, a_errs, status)
            status = "breakdown"
            break
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new

    if status == "breakdown":
        return _pack(x if len(rel_res) == 1 else best_x, rel_res, a_errs, "breakdown")

    # Iteration budget exhausted: rescale once via integer exponent shift and verify true residual
    x_final = _ldexp_safe(x_n, delta_exp)
    if not np.all(np.isfinite(x_final)):
        rel_res[-1] = math.inf
        return _pack(x_final, rel_res, a_errs, "overflow")
    true_rel = _true_rel_residual(A_n, e_A, x_final, b_n, e_b, b_n_norm, tol=tol)
    if true_rel <= best_true_rel:
        best_x = x_final
        best_true_rel = true_rel
    rel_res[-1] = best_true_rel
    if best_true_rel <= tol:
        status = "converged"
    return _pack(best_x, rel_res, a_errs, status)


def gmres_arnoldi(
    A: np.ndarray,
    b: np.ndarray,
    max_iter: int = 40,
    tol: float = 1e-14,
    return_status: bool = False,
) -> tuple[np.ndarray, list[float]] | tuple[np.ndarray, list[float], str]:
    """Full GMRES via Modified Gram-Schmidt Arnoldi factorization A Q_k = Q_{k+1} H_{k+1,k}
    using integer-exponent power-of-two scaling, true-residual verification on the final finite
    iterate, and explicit exit status ('converged', 'stagnated', 'overflow', 'breakdown',
    'nonfinite', or 'max_iter' when return_status=True).
    """
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    n = b_arr.shape[0]
    x = np.zeros(n, dtype=float)

    def _pack(
        x_out: np.ndarray, res_hist: list[float], status: str
    ) -> tuple[np.ndarray, list[float]] | tuple[np.ndarray, list[float], str]:
        return (x_out, res_hist, status) if return_status else (x_out, res_hist)

    if not (np.all(np.isfinite(A_arr)) and np.all(np.isfinite(b_arr))):
        return _pack(x, [math.nan], "nonfinite")

    if np.all(b_arr == 0.0):
        return _pack(x, [0.0], "converged")

    if max_iter <= 0:
        return _pack(x, [1.0], "max_iter")

    b_max = float(np.max(np.abs(b_arr)))
    e_b = _frexp_exp(b_max)
    b_n = _ldexp_safe(b_arr, -e_b)
    b_n_norm = float(np.sqrt(np.dot(b_n, b_n)))

    a_max = float(np.max(np.abs(A_arr))) if A_arr.size else 0.0
    if a_max == 0.0:
        return _pack(x, [1.0], "breakdown")
    e_A = _frexp_exp(a_max)
    A_n = _ldexp_safe(A_arr, -e_A)

    delta_exp = e_b - e_A
    m_cap = min(max_iter, n)
    Q = np.zeros((n, m_cap + 1), dtype=float)
    H = np.zeros((m_cap + 1, m_cap), dtype=float)
    Q[:, 0] = b_n / b_n_norm
    rel_res = [1.0]
    status = "max_iter"
    best_x = np.zeros(n, dtype=float)
    best_r = 1.0

    for k in range(m_cap):
        v = A_n @ Q[:, k]
        v_raw_norm = _scaled_norm(v)
        for j in range(k + 1):
            H[j, k] = float(np.dot(Q[:, j], v))
            v = v - H[j, k] * Q[:, j]
        h_next = _scaled_norm(v)
        H[k + 1, k] = h_next
        breakdown = (v_raw_norm == 0.0) or (h_next <= 1e-14 * v_raw_norm)
        if not breakdown:
            Q[:, k + 1] = v / h_next

        e1 = np.zeros(k + 2, dtype=float)
        e1[0] = b_n_norm
        if breakdown:
            H_sub = H[: k + 1, : k + 1]
            y_n, *_ = np.linalg.lstsq(H_sub, e1[: k + 1], rcond=None)
        else:
            y_n, *_ = np.linalg.lstsq(H[: k + 2, : k + 1], e1, rcond=None)
        x_n = Q[:, : k + 1] @ y_n
        x_cand = _ldexp_safe(x_n, delta_exp)
        if not np.all(np.isfinite(x_cand)):
            rel_res.append(math.inf)
            return _pack(x_cand, rel_res, "overflow")
        r_norm = _true_rel_residual(A_n, e_A, x_cand, b_n, e_b, b_n_norm, tol=tol)
        rel_res.append(r_norm)
        if r_norm <= best_r:
            best_x = x_cand
            best_r = r_norm
        if r_norm <= tol:
            return _pack(x_cand, rel_res, "converged")
        if breakdown:
            if v_raw_norm == 0.0:
                return _pack(best_x, rel_res, "breakdown")
            # Happy Krylov breakdown on full-rank H_sub whose binary64 residual still exceeds tol
            svals = np.linalg.svd(H[: k + 1, : k + 1], compute_uv=False)
            if svals.size == 0 or svals[-1] <= 1e-14 * max(svals[0], 1.0):
                return _pack(best_x, rel_res, "breakdown")
            rel_res[-1] = best_r
            return _pack(best_x, rel_res, "stagnated")
    if m_cap == n and max_iter > n:
        status = "stagnated"
    rel_res[-1] = best_r
    return _pack(best_x, rel_res, status)


def cg_preconditioning_and_gmres_study(n: int = 80, seed: int = 17) -> dict[str, object]:
    """Benchmark unpreconditioned CG vs Jacobi-preconditioned CG vs Chebyshev error bound
    on an ill-conditioned SPD matrix (kappa ~ 2500), plus GMRES on a non-symmetric matrix.
    """
    rng = np.random.default_rng(seed)
    # 1) SPD diagonally scaled system: D^{-1/2} A D^{-1/2} has much tighter spectrum than A
    d_scale = np.geomspace(1.0, 50.0, n)
    # Well-conditioned tridiagonal core B (kappa ~ 5) conjugated by D -> kappa(A) ~ 12,000
    B = np.diag(np.full(n, 2.5)) - 0.5 * np.diag(np.ones(n - 1), 1) - 0.5 * np.diag(np.ones(n - 1), -1)
    A = (d_scale[:, None] * B) * d_scale[None, :]
    b = rng.standard_normal(n)

    kappa_A = float(np.linalg.cond(A, 2))
    M_inv = np.diag(1.0 / np.diag(A))
    A_pre = np.diag(1.0 / np.sqrt(np.diag(A))) @ A @ np.diag(1.0 / np.sqrt(np.diag(A)))
    kappa_pre = float(np.linalg.cond(A_pre, 2))

    x_true = sla.solve(A, b, assume_a="pos")
    x_cg, res_cg, aerr_cg = conjugate_gradient(A, b, M_inv=None, max_iter=70, x_true=x_true)
    x_pcg, res_pcg, aerr_pcg = conjugate_gradient(A, b, M_inv=M_inv, max_iter=70, x_true=x_true)

    # Chebyshev bound factor ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^k
    q_cheb = (np.sqrt(kappa_A) - 1.0) / (np.sqrt(kappa_A) + 1.0)

    # 2) Non-symmetric matrix for GMRES: I + skew + mild coupling
    G = rng.standard_normal((n, n)) / np.sqrt(n)
    A_ns = 2.2 * np.eye(n) + 0.6 * (G - G.T) + 0.25 * G
    b_ns = rng.standard_normal(n)
    x_gm, res_gm = gmres_arnoldi(A_ns, b_ns, max_iter=40)
    gm_true_err = float(np.linalg.norm(x_gm - sla.solve(A_ns, b_ns)) / np.linalg.norm(sla.solve(A_ns, b_ns)))

    return {
        "kappa_A": kappa_A,
        "kappa_pre": kappa_pre,
        "res_cg": res_cg,
        "res_pcg": res_pcg,
        "aerr_cg": aerr_cg,
        "aerr_pcg": aerr_pcg,
        "q_cheb": float(q_cheb),
        "cg_steps": len(res_cg) - 1,
        "pcg_steps": len(res_pcg) - 1,
        "pcg_sol_err": float(np.linalg.norm(x_pcg - x_true) / np.linalg.norm(x_true)),
        "pcg_final_res": res_pcg[-1],
        "res_gmres": res_gm,
        "gmres_steps": len(res_gm) - 1,
        "gmres_sol_err": gm_true_err,
        "gmres_final_res": res_gm[-1],
    }


def lanczos_tridiag(
    mat: np.ndarray,
    v0: np.ndarray,
    m: int,
    return_status: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, str]:
    """Run up to m steps of symmetric Lanczos tridiagonalization starting from vector v0
    using integer-exponent scaling, finite-input validation, explicit step-budget handling,
    and scale-invariant breakdown detection ('completed', 'invariant_subspace', 'empty_run',
    'zero_start', 'nonfinite', or 'overflow' when return_status=True).
    """
    A_arr = np.asarray(mat, dtype=float)
    v0_arr = np.asarray(v0, dtype=float)

    def _pack(
        al: np.ndarray, be: np.ndarray, status: str
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, str]:
        return (al, be, status) if return_status else (al, be)

    if not (np.all(np.isfinite(A_arr)) and np.all(np.isfinite(v0_arr))):
        return _pack(np.zeros(0, dtype=float), np.zeros(0, dtype=float), "nonfinite")

    if m < 0:
        raise ValueError("Lanczos step count m must be nonnegative.")
    if m == 0:
        return _pack(np.zeros(0, dtype=float), np.zeros(0, dtype=float), "empty_run")

    if np.all(v0_arr == 0.0):
        return _pack(np.zeros(0, dtype=float), np.zeros(0, dtype=float), "zero_start")

    v0_max = float(np.max(np.abs(v0_arr)))
    e_v = _frexp_exp(v0_max)
    v0_u = _ldexp_safe(v0_arr, -e_v)
    q = v0_u / float(np.sqrt(np.dot(v0_u, v0_u)))

    a_max = float(np.max(np.abs(A_arr))) if A_arr.size else 0.0
    if a_max == 0.0:
        return _pack(np.zeros(1, dtype=float), np.zeros(0, dtype=float), "invariant_subspace")
    e_A = _frexp_exp(a_max)
    A_n = _ldexp_safe(A_arr, -e_A)

    alphas = np.zeros(m, dtype=float)
    betas = np.zeros(m - 1, dtype=float)
    q_prev = np.zeros_like(q, dtype=float)
    for j in range(m):
        w = A_n @ q
        w_raw_norm = _scaled_norm(w)
        if j > 0:
            w = w - betas[j - 1] * q_prev
        alphas[j] = float(np.dot(q, w))
        w = w - alphas[j] * q
        if j < m - 1:
            b_val = _scaled_norm(w)
            scale = max(w_raw_norm, abs(alphas[j]), betas[j - 1] if j > 0 else 0.0)
            if b_val == 0.0 or (scale > 0.0 and b_val <= 1e-14 * scale):
                al_out = _ldexp_safe(alphas[: j + 1], e_A)
                be_out = _ldexp_safe(betas[:j], e_A)
                st = "invariant_subspace" if (np.all(np.isfinite(al_out)) and np.all(np.isfinite(be_out))) else "overflow"
                return _pack(al_out, be_out, st)
            betas[j] = b_val
            q_prev = q
            q = w / b_val
    al_out = _ldexp_safe(alphas, e_A)
    be_out = _ldexp_safe(betas, e_A)
    st = "completed" if (np.all(np.isfinite(al_out)) and np.all(np.isfinite(be_out))) else "overflow"
    return _pack(al_out, be_out, st)


def stochastic_lanczos_quadrature_study(
    n: int = 200, m_lanczos: int = 18, n_probes: int = 32, seed: int = 23
) -> dict[str, object]:
    """Estimate log det(H) and spectral density of a synthetic neural Hessian H (200x200)
    using Stochastic Lanczos Quadrature (SLQ) with Rademacher probes (Golub-Welsch rule).
    """
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    # Realistic regularized neural Hessian spectrum (H + I): bulk in [1.2, 3.0] + 8 outlier spikes up to 16.0
    bulk = np.linspace(1.2, 3.0, n - 8)
    spikes = np.linspace(5.0, 16.0, 8)
    eigs_true = np.concatenate([bulk, spikes])
    H = Q @ np.diag(eigs_true) @ Q.T

    exact_logdet = float(np.sum(np.log(eigs_true)))

    est_probes: list[float] = []
    all_nodes: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    for _ in range(n_probes):
        v = rng.choice([-1.0, 1.0], size=n)
        al, be = lanczos_tridiag(H, v, m_lanczos)
        theta, S = sla.eigh_tridiagonal(al, be)
        weights = S[0, :] ** 2
        if np.any(theta <= 0.0):
            raise ValueError("Nonpositive Lanczos Ritz value encountered for SPD log-det.")
        est_probes.append(float(n * np.sum(weights * np.log(theta))))
        all_nodes.append(theta)
        all_weights.append(weights)

    slq_logdet = float(np.mean(est_probes))
    slq_rel_err = abs(slq_logdet - exact_logdet) / abs(exact_logdet)

    # Smooth Gaussian-kernel spectral density comparison (exact vs SLQ) covering all 8 spikes up to 16.0
    grid = np.linspace(0.0, 17.5, 350)
    sigma = 0.28
    dens_exact = np.mean(np.exp(-0.5 * ((grid[:, None] - eigs_true[None, :]) / sigma) ** 2), axis=1) / (
        sigma * np.sqrt(2.0 * np.pi)
    )
    dens_slq = np.zeros_like(grid)
    for nodes, wts in zip(all_nodes, all_weights):
        dens_slq += np.sum(
            wts[None, :] * np.exp(-0.5 * ((grid[:, None] - nodes[None, :]) / sigma) ** 2), axis=1
        ) / (sigma * np.sqrt(2.0 * np.pi))
    dens_slq /= n_probes

    return {
        "n": n,
        "m_lanczos": m_lanczos,
        "n_probes": n_probes,
        "exact_logdet": exact_logdet,
        "slq_logdet": slq_logdet,
        "slq_rel_err": slq_rel_err,
        "grid": grid,
        "dens_exact": dens_exact,
        "dens_slq": dens_slq,
    }


def kahan_sum_fp32(vals: np.ndarray) -> float:
    """Kahan compensated summation in FP32 eliminating O(n u) drift."""
    total = np.float32(0.0)
    comp = np.float32(0.0)
    for v in vals.astype(np.float32):
        y = np.float32(v - comp)
        t = np.float32(total + y)
        comp = np.float32(np.float32(t - total) - y)
        total = t
    return float(total)


def mixed_precision_dot_and_kahan_study(seed: int = 31) -> dict[str, object]:
    """Compare FP16, BF16-simulated, FP32, Kahan-compensated FP32, and mixed-precision
    (FP16 inputs + FP32 accumulation) relative dot-product error across N in [64, 16384].
    """
    rng = np.random.default_rng(seed)

    def to_bf16(arr: np.ndarray) -> np.ndarray:
        # Round IEEE 754 float32 mantissa to 7 bits (BF16: 1 sign + 8 exp + 7 mantissa)
        f32 = arr.astype(np.float32)
        u32 = f32.view(np.uint32)
        u32_r = (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
        return u32_r.view(np.float32)

    ns = [64, 256, 1024, 4096, 16384]
    err_fp16: list[float] = []
    err_bf16: list[float] = []
    err_mixed: list[float] = []
    err_fp32: list[float] = []
    err_kahan: list[float] = []
    for n_len in ns:
        x = rng.standard_normal(n_len) * 0.4 + 0.55
        y = rng.standard_normal(n_len) * 0.4 + 0.55
        exact = float(np.dot(x, y))

        # Naive sequential FP16 accumulation (exposes catastrophic FP16 swamping at large N)
        x16 = x.astype(np.float16)
        y16 = y.astype(np.float16)
        prod16 = (x16 * y16).astype(np.float16)
        s16 = np.float16(0.0)
        for chunk in np.array_split(prod16, max(1, n_len // 4)):
            s16 = np.float16(s16 + np.sum(chunk, dtype=np.float16))
        err_fp16.append(abs(float(s16) - exact) / abs(exact))

        # BF16 sequential accumulation (simulated via block-wise BF16 rounding)
        xb = to_bf16(x)
        yb = to_bf16(y)
        sb = np.float32(0.0)
        for chunk in np.array_split(to_bf16(xb * yb), max(1, n_len // 4)):
            sb = to_bf16(np.array([sb + np.sum(chunk, dtype=np.float32)], dtype=np.float32))[0]
        err_bf16.append(abs(float(sb) - exact) / abs(exact))

        # Mixed precision: FP16 storage, FP32 accumulation (Tensor Core standard)
        s_mix = float(np.sum(x16.astype(np.float32) * y16.astype(np.float32), dtype=np.float32))
        err_mixed.append(abs(s_mix - exact) / abs(exact))

        # Pure FP32 and Kahan-compensated FP32
        p32 = x.astype(np.float32) * y.astype(np.float32)
        s32 = float(np.dot(x.astype(np.float32), y.astype(np.float32)))
        err_fp32.append(max(abs(s32 - exact) / abs(exact), 1e-10))
        s_kahan = kahan_sum_fp32(p32)
        err_kahan.append(max(abs(s_kahan - exact) / abs(exact), 1e-10))

    return {
        "ns": ns,
        "err_fp16": err_fp16,
        "err_bf16": err_bf16,
        "err_mixed": err_mixed,
        "err_fp32": err_fp32,
        "err_kahan": err_kahan,
    }


def main() -> None:
    sym = verify_cg_finite_termination_symbolic()
    print("Symbolic CG:", sym)
    cg = cg_preconditioning_and_gmres_study()
    print(
        f"CG: kappa={cg['kappa_A']:.1f} -> PCG kappa={cg['kappa_pre']:.2f}; "
        f"steps CG={cg['cg_steps']} vs PCG={cg['pcg_steps']} (sol_err={cg['pcg_sol_err']:.2e}); "
        f"GMRES steps={cg['gmres_steps']} (sol_err={cg['gmres_sol_err']:.2e})"
    )
    slq = stochastic_lanczos_quadrature_study()
    print(
        f"SLQ: exact_logdet={slq['exact_logdet']:.4f}, slq={slq['slq_logdet']:.4f}, "
        f"rel_err={slq['slq_rel_err']:.4f}"
    )
    mp = mixed_precision_dot_and_kahan_study()
    print(
        f"Mixed-precision at N=16384: fp16={mp['err_fp16'][-1]:.3e}, bf16={mp['err_bf16'][-1]:.3e}, "
        f"mixed_fp16_fp32={mp['err_mixed'][-1]:.3e}, fp32={mp['err_fp32'][-1]:.3e}"
    )


if __name__ == "__main__":
    main()
