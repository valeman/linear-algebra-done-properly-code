"""Lab 16: Conditioning, Mixed-Precision Stability, CG/GMRES & Stochastic Lanczos Quadrature.

Companion executable laboratory for Chapter 16 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

from fractions import Fraction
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


def _vec_split_exp(v: np.ndarray) -> tuple[np.ndarray, int]:
    """Return (v_u, exp) such that v == v_u * 2**exp with max|v_u| in [0.5, 1) (or zeros, 0)."""
    arr = np.asarray(v, dtype=float)
    if arr.size == 0:
        return arr.copy(), 0
    m = float(np.max(np.abs(arr)))
    if m == 0.0 or not math.isfinite(m):
        return arr.copy(), 0
    exp = _frexp_exp(m)
    return _ldexp_safe(arr, -exp), exp


def _scaled_dot_exp(u: np.ndarray, v: np.ndarray) -> tuple[float, int]:
    """Return (mantissa, exp) such that u @ v == mantissa * 2**exp with 0.5 <= |mantissa| < 1.0
    (or (0.0, 0) when identically zero), immune to intermediate overflow/underflow.
    """
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    if u_arr.size == 0:
        return 0.0, 0
    if not (np.all(np.isfinite(u_arr)) and np.all(np.isfinite(v_arr))):
        return math.nan, 0
    u_max = float(np.max(np.abs(u_arr)))
    v_max = float(np.max(np.abs(v_arr)))
    if u_max == 0.0 or v_max == 0.0:
        return 0.0, 0
    e_u = _frexp_exp(u_max)
    e_v = _frexp_exp(v_max)
    dot_s = float(np.dot(_ldexp_safe(u_arr, -e_u), _ldexp_safe(v_arr, -e_v)))
    if math.isfinite(dot_s) and abs(dot_s) >= 2.0**-500:
        m, e = math.frexp(dot_s)
        return m, e_u + e_v + e
    # Fallback for wide complementary dynamic ranges where scaled products may underflow
    nz = (u_arr != 0.0) & (v_arr != 0.0)
    if not np.any(nz):
        return 0.0, 0
    mu, eu = np.frexp(u_arr[nz])
    mv, ev = np.frexp(v_arr[nz])
    p_m = mu * mv
    p_e = eu + ev
    e_max = int(np.max(p_e))
    shifts = p_e - e_max
    keep = shifts >= -1074
    s = math.fsum(np.ldexp(p_m[keep], shifts[keep]).tolist())
    if s == 0.0:
        return 0.0, 0
    m, e = math.frexp(s)
    return m, e_max + e


def _exact_int_dot_minus_b(a_vals: np.ndarray, x_vals: np.ndarray, b_val: float) -> tuple[float, int]:
    """Exact dyadic-integer evaluation of (sum_j a_vals[j] * x_vals[j]) - b_val.

    Returns (mantissa, exp) representing mantissa * 2**exp with 0.5 <= |mantissa| < 1.0
    (or (0.0, 0) when identically zero), immune to overflow/underflow for all finite floats.
    """
    terms: list[tuple[int, int]] = []
    for a_v, x_v in zip(a_vals, x_vals):
        af = float(a_v)
        xf = float(x_v)
        if af == 0.0 or xf == 0.0:
            continue
        ma, ea = math.frexp(af)
        mx, ex = math.frexp(xf)
        terms.append((int(math.ldexp(ma, 53)) * int(math.ldexp(mx, 53)), ea + ex - 106))
    if b_val != 0.0:
        mb, eb = math.frexp(float(b_val))
        terms.append((-int(math.ldexp(mb, 53)), eb - 53))
    if not terms:
        return 0.0, 0
    min_exp = min(e for _, e in terms)
    total = 0
    for val, e in terms:
        total += val << (e - min_exp)
    if total == 0:
        return 0.0, 0
    sign = -1.0 if total < 0 else 1.0
    mag = abs(total)
    bl = mag.bit_length()
    if bl > 53:
        shift = bl - 53
        q, rem = divmod(mag, 1 << shift)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
        mant = math.ldexp(float(q), -53)
        exp = min_exp + bl
        if mant >= 1.0:
            mant *= 0.5
            exp += 1
        return sign * mant, exp
    return sign * math.ldexp(float(mag), -bl), min_exp + bl


def _exact_rel_residual(
    A_arr: np.ndarray,
    x: np.ndarray,
    b_arr: np.ndarray,
    b_n_norm: float,
    e_b: int,
) -> float:
    """Exact (cancellation- and range-safe) relative residual ||A x - b||_2 / ||b||_2.

    Applies vectorized error-free TwoProd + math.fsum across all dimensions and exponent
    differences (with dyadic-integer fallback for extreme single-row spans > 2**900).
    """
    n = b_arr.shape[0]
    nz_x = np.flatnonzero(x != 0.0)
    if nz_x.size == 0:
        return 1.0

    A_sub = A_arr[:, nz_x]
    x_sub = x[nz_x]
    ma, ea = np.frexp(A_sub)
    mx, ex = np.frexp(x_sub)
    # Vectorized Dekker TwoProd on normalized mantissas (0.5 <= |m| < 1 -> exact, no overflow/underflow)
    p = ma * mx
    c_a = 134217729.0 * ma
    a_hi = c_a - (c_a - ma)
    a_lo = ma - a_hi
    c_x = 134217729.0 * mx
    x_hi = c_x - (c_x - mx)
    x_lo = mx - x_hi
    err = ((a_hi * x_hi - p) + a_hi * x_lo + a_lo * x_hi) + a_lo * x_lo
    e_prod = ea + ex[None, :]
    nz_mask = ma != 0.0

    mb, eb = np.frexp(b_arr)
    r_mants = np.zeros(n, dtype=float)
    r_exps = np.zeros(n, dtype=int)
    any_nz = False

    for i in range(n):
        mask_i = nz_mask[i]
        bi = float(b_arr[i])
        has_b = bi != 0.0
        if not np.any(mask_i):
            if has_b:
                r_mants[i] = -float(mb[i])
                r_exps[i] = int(eb[i])
                any_nz = True
            continue
        e_i = e_prod[i, mask_i]
        e_max = int(np.max(e_i))
        e_min = int(np.min(e_i))
        if has_b:
            eb_i = int(eb[i])
            if eb_i > e_max:
                e_max = eb_i
            if eb_i < e_min:
                e_min = eb_i
        if e_max - e_min <= 900:
            shifts = e_i - e_max
            terms = np.ldexp(p[i, mask_i], shifts).tolist()
            terms.extend(np.ldexp(err[i, mask_i], shifts).tolist())
            if has_b:
                terms.append(-math.ldexp(float(mb[i]), int(eb[i]) - e_max))
            s = math.fsum(terms)
            if s != 0.0:
                ms, es = math.frexp(s)
                r_mants[i] = ms
                r_exps[i] = e_max + es
                any_nz = True
        else:
            ms, es = _exact_int_dot_minus_b(A_sub[i, mask_i], x_sub[mask_i], bi)
            if ms != 0.0:
                r_mants[i] = ms
                r_exps[i] = es
                any_nz = True

    if not any_nz:
        return 0.0

    nz_r = np.flatnonzero(r_mants != 0.0)
    e_r_max = int(np.max(r_exps[nz_r]))
    shifts_r = r_exps[nz_r] - e_r_max
    r_vec = np.where(shifts_r >= -1074, np.ldexp(r_mants[nz_r], np.maximum(shifts_r, -1074)), 0.0)
    r_norm_u = float(np.sqrt(np.dot(r_vec, r_vec)))
    rel_val = float(_ldexp_safe(np.array([r_norm_u / b_n_norm], dtype=float), e_r_max - e_b)[0])
    if rel_val == 0.0:
        return float(np.nextafter(0.0, 1.0))
    return rel_val


def _true_rel_residual(
    A_arr: np.ndarray,
    A_n: np.ndarray | None,
    e_A: int,
    x: np.ndarray,
    b_arr: np.ndarray,
    b_n: np.ndarray,
    e_b: int,
    b_n_norm: float,
    tol: float = 1e-14,
) -> float:
    """Overflow/underflow-safe true relative residual ||b - A x||_2 / ||b||_2 on final finite x.

    Uses exact power-of-two exponent shifts (preserving wide entry dynamic ranges in A and x)
    and verifies every candidate near or below tolerance with error-free TwoProd + math.fsum
    (or exact dyadic-integer fallback), with no dimension cap and no global exponent-gap cap.
    """
    if not np.all(np.isfinite(x)):
        return math.inf
    b_abs = np.abs(b_arr)
    e_b_min = _frexp_exp(float(np.min(b_abs[b_abs > 0.0]))) if np.any(b_abs > 0.0) else e_b
    if (e_b - e_b_min) > 500:
        return _exact_rel_residual(A_arr, x, b_arr, b_n_norm, e_b)
    x_abs = np.abs(x)
    x_max = float(np.max(x_abs)) if x.size else 0.0
    if x_max == 0.0:
        return 1.0
    e_x = _frexp_exp(x_max)
    e_x_min = _frexp_exp(float(np.min(x_abs[x_abs > 0.0])))

    if A_n is not None and (e_x - e_x_min) <= 450:
        x_u = _ldexp_safe(x, -e_x)
        ax_u = A_n @ x_u
        e_ax = e_A + e_x
    else:
        ax_u, e_ax = _safe_matvec_exp(A_arr, x)

    if not np.any(ax_u != 0.0):
        e_ref = e_b
        res_u = b_n.copy()
    else:
        e_ref = max(e_b, e_ax)
        res_u = _ldexp_safe(b_n, e_b - e_ref) - _ldexp_safe(ax_u, e_ax - e_ref)
    res_norm_u, e_res_u = _scaled_norm_exp(res_u)
    rel_fp64 = float(_ldexp_safe(np.array([res_norm_u / b_n_norm], dtype=float), (e_ref - e_b) + e_res_u)[0])

    if rel_fp64 <= max(100.0 * tol, 1e-10):
        return _exact_rel_residual(A_arr, x, b_arr, b_n_norm, e_b)
    return rel_fp64


def _matvec_scaled_exp(
    M_raw: np.ndarray,
    M_scaled: np.ndarray | None,
    e_scale: int,
    v_u: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Evaluate (2**-e_scale * M_raw) @ v_u as (w_u, e_w) without global-scaling erasure."""
    if M_scaled is not None:
        return _safe_matvec_exp(M_scaled, v_u)
    w_u, e_raw = _safe_matvec_exp(M_raw, v_u)
    if not np.any(w_u != 0.0):
        return w_u, 0
    return w_u, e_raw - e_scale


def _to_vecexp(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split finite float vector v into exact per-coordinate (mantissas, int64 exponents)."""
    m, e = np.frexp(np.asarray(v, dtype=float))
    return m, e.astype(np.int64)


def _vecexp_to_float(m: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Convert per-coordinate (m, e) representing m * 2**e back to binary64 safely."""
    out = np.zeros(m.shape, dtype=float)
    for i in range(m.size):
        mi = float(m[i])
        if mi == 0.0:
            continue
        ei = int(e[i])
        if ei > 1024:
            out[i] = math.copysign(math.inf, mi)
        elif ei < -1075:
            out[i] = 0.0
        else:
            try:
                out[i] = math.ldexp(mi, ei)
            except OverflowError:
                out[i] = math.copysign(math.inf, mi)
    return out


def _vecexp_dot(
    m1: np.ndarray, e1: np.ndarray, m2: np.ndarray, e2: np.ndarray
) -> tuple[float, int]:
    """Compute sum_i (m1[i] * 2**e1[i]) * (m2[i] * 2**e2[i]) as (mant, exp) using exact
    arbitrary-precision dyadic integer arithmetic, immune to catastrophic cancellation
    and underflow/overflow across arbitrary binary exponent spans.
    """
    terms: list[tuple[int, int]] = []
    for a_v, ea_v, b_v, eb_v in zip(m1, e1, m2, e2):
        af = float(a_v)
        bf = float(b_v)
        if af == 0.0 or bf == 0.0:
            continue
        if not (math.isfinite(af) and math.isfinite(bf)):
            return math.nan, 0
        ma, da = math.frexp(af)
        mb, db = math.frexp(bf)
        prod = int(math.ldexp(ma, 53)) * int(math.ldexp(mb, 53))
        terms.append((prod, int(ea_v) + da + int(eb_v) + db - 106))
    if not terms:
        return 0.0, 0
    min_exp = min(e for _, e in terms)
    total = 0
    for val, e in terms:
        total += val << (e - min_exp)
    if total == 0:
        return 0.0, 0
    sign = -1.0 if total < 0 else 1.0
    mag = abs(total)
    bl = mag.bit_length()
    if bl > 53:
        shift = bl - 53
        q = mag >> shift
        rem = mag & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
        mant = math.ldexp(float(q), -53)
        exp = min_exp + bl
        if mant >= 1.0:
            mant *= 0.5
            exp += 1
        return sign * mant, exp
    return sign * math.ldexp(float(mag), -bl), min_exp + bl


def _vecexp_matvec(
    M_arr: np.ndarray, vm: np.ndarray, ve: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute M_arr @ (vm * 2**ve) as per-coordinate (wm, we) without single-exponent erasure."""
    n = M_arr.shape[0]
    wm = np.zeros(n, dtype=float)
    we = np.zeros(n, dtype=np.int64)
    nz_v = np.flatnonzero(vm != 0.0)
    if nz_v.size == 0:
        return wm, we
    M_act = M_arr[:, nz_v]
    vm_act = vm[nz_v]
    ve_act = ve[nz_v]
    mm_act, me_act = np.frexp(M_act)
    me_act = me_act.astype(np.int64)
    for i in range(n):
        m_i, e_i = _vecexp_dot(mm_act[i], me_act[i], vm_act, ve_act)
        wm[i] = m_i
        we[i] = e_i
    return wm, we


def _vecexp_scale(
    m: np.ndarray, e: np.ndarray, alpha_m: float, alpha_e: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-coordinate (out_m, out_e) for (alpha_m * 2**alpha_e) * (m * 2**e)."""
    n = m.size
    out_m = np.zeros(n, dtype=float)
    out_e = np.zeros(n, dtype=np.int64)
    if alpha_m == 0.0:
        return out_m, out_e
    for i in range(n):
        mi = float(m[i])
        if mi == 0.0:
            continue
        pm, de = math.frexp(alpha_m * mi)
        out_m[i] = pm
        out_e[i] = int(e[i]) + alpha_e + de
    return out_m, out_e


def _vecexp_axpy(
    m_y: np.ndarray,
    e_y: np.ndarray,
    alpha_m: float,
    alpha_e: int,
    m_x: np.ndarray,
    e_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-coordinate (out_m, out_e) for y + (alpha_m * 2**alpha_e) * x."""
    n = m_y.size
    out_m = np.zeros(n, dtype=float)
    out_e = np.zeros(n, dtype=np.int64)
    for i in range(n):
        ma = float(m_y[i])
        ea = int(e_y[i])
        mx = float(m_x[i])
        if alpha_m == 0.0 or mx == 0.0:
            out_m[i] = ma
            out_e[i] = ea
            continue
        mb, db = math.frexp(alpha_m * mx)
        eb = int(e_x[i]) + alpha_e + db
        if ma == 0.0:
            out_m[i] = mb
            out_e[i] = eb
            continue
        diff = ea - eb
        if diff > 60:
            out_m[i] = ma
            out_e[i] = ea
        elif diff < -60:
            out_m[i] = mb
            out_e[i] = eb
        else:
            em = ea if ea >= eb else eb
            s = math.ldexp(ma, ea - em) + math.ldexp(mb, eb - em)
            if s != 0.0:
                ms, ds = math.frexp(s)
                out_m[i] = ms
                out_e[i] = em + ds
    return out_m, out_e


def _vecexp_norm_exp(m: np.ndarray, e: np.ndarray) -> tuple[float, int]:
    """Return (norm_mant, norm_exp) such that ||m * 2**e||_2 == norm_mant * 2**norm_exp."""
    nz = m != 0.0
    if not np.any(nz):
        return 0.0, 0
    em = int(np.max(e[nz]))
    shifts = e[nz] - em
    keep = shifts >= -1074
    vals = np.ldexp(m[nz][keep], shifts[keep])
    norm_u = float(np.sqrt(np.dot(vals, vals)))
    if norm_u == 0.0:
        return 0.0, 0
    nm, de = math.frexp(norm_u)
    return nm, em + de


def _quad_form_exp(
    A_arr: np.ndarray,
    A_n: np.ndarray | None,
    e_A: int,
    v: np.ndarray,
) -> tuple[float, int]:
    """Return (mant, exp) such that v^T A v == mant * 2**exp without intermediate underflow/overflow."""
    v_arr = np.asarray(v, dtype=float)
    if v_arr.size == 0:
        return 0.0, 0
    if not np.all(np.isfinite(v_arr)):
        return math.nan, 0
    v_abs = np.abs(v_arr)
    v_max = float(np.max(v_abs))
    if v_max == 0.0:
        return 0.0, 0
    e_v = _frexp_exp(v_max)
    e_v_min = _frexp_exp(float(np.min(v_abs[v_abs > 0.0])))
    if A_n is not None and (e_v - e_v_min) <= 450:
        v_u = _ldexp_safe(v_arr, -e_v)
        Av_u = A_n @ v_u
        m, e = _scaled_dot_exp(v_u, Av_u)
        return (m, 2 * e_v + e_A + e) if m != 0.0 else (0.0, 0)
    vm, ve = _to_vecexp(v_arr)
    wm, we = _vecexp_matvec(A_arr, vm, ve)
    return _vecexp_dot(vm, ve, wm, we)


def _energy_ratio(ee_m: float, ee_e: int, e0_m: float, e0_e: int) -> float:
    """Compute sqrt((ee_m * 2**ee_e) / (e0_m * 2**e0_e)) preserving exponent differences."""
    if e0_m <= 0.0 or not math.isfinite(e0_m):
        return 0.0
    if not math.isfinite(ee_m):
        return math.nan
    if ee_m <= 0.0:
        return 0.0
    q, r = divmod(ee_e - e0_e, 2)
    ratio_s = math.sqrt(math.ldexp(ee_m / e0_m, r))
    return float(_ldexp_safe(np.array([ratio_s], dtype=float), q)[0])


def conjugate_gradient(
    A: np.ndarray,
    b: np.ndarray,
    M_inv: np.ndarray | None = None,
    max_iter: int = 80,
    x_true: np.ndarray | None = None,
    tol: float = 1e-14,
    return_status: bool = False,
    return_selected_iter: bool = False,
) -> (
    tuple[np.ndarray, list[float], list[float]]
    | tuple[np.ndarray, list[float], list[float], str]
    | tuple[np.ndarray, list[float], list[float], int]
    | tuple[np.ndarray, list[float], list[float], str, int]
):
    """Run (Preconditioned) Conjugate Gradient on SPD A x = b with componentwise zero check,
    integer-exponent power-of-two scaling, exact true-residual verification on candidate
    successes, consistent iterate/history reporting on budget exhaustion (returning the final
    CG iterate x_k that minimizes the A-norm error over K_k), and explicit exit status
    ('converged', 'stagnated', 'overflow', 'breakdown', 'nonfinite', or 'max_iter' when
    return_status=True; optionally appending the selected iteration index when
    return_selected_iter=True).
    """
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    n = b_arr.shape[0]
    x = np.zeros(n, dtype=float)

    def _pack(
        x_out: np.ndarray,
        res_hist: list[float],
        a_hist: list[float],
        status: str,
        selected_iter: int,
    ):
        if return_status and return_selected_iter:
            return (x_out, res_hist, a_hist, status, selected_iter)
        if return_status:
            return (x_out, res_hist, a_hist, status)
        if return_selected_iter:
            return (x_out, res_hist, a_hist, selected_iter)
        return (x_out, res_hist, a_hist)

    if not (np.all(np.isfinite(A_arr)) and np.all(np.isfinite(b_arr))):
        return _pack(x, [math.nan], ([math.nan] if x_true is not None else []), "nonfinite", 0)

    if np.all(b_arr == 0.0):
        return _pack(x, [0.0], ([0.0] if x_true is not None else []), "converged", 0)

    if max_iter <= 0:
        return _pack(x, [1.0], ([1.0] if x_true is not None else []), "max_iter", 0)

    b_abs = np.abs(b_arr)
    b_max = float(np.max(b_abs))
    e_b = _frexp_exp(b_max)
    e_b_min = _frexp_exp(float(np.min(b_abs[b_abs > 0.0])))
    b_n = _ldexp_safe(b_arr, -e_b)
    b_n_norm = float(np.sqrt(np.dot(b_n, b_n)))

    a_abs = np.abs(A_arr)
    a_max = float(np.max(a_abs)) if A_arr.size else 0.0
    if a_max == 0.0:
        return _pack(x, [1.0], ([1.0] if x_true is not None else []), "breakdown", 0)
    e_A = _frexp_exp(a_max)
    e_A_min = _frexp_exp(float(np.min(a_abs[a_abs > 0.0])))
    A_n: np.ndarray | None = _ldexp_safe(A_arr, -e_A) if (e_A - e_A_min) <= 500 else None

    if M_inv is not None:
        M_arr: np.ndarray | None = np.asarray(M_inv, dtype=float)
        if not np.all(np.isfinite(M_arr)):
            return _pack(x, [math.nan], ([math.nan] if x_true is not None else []), "nonfinite", 0)
        m_abs = np.abs(M_arr)
        m_max = float(np.max(m_abs)) if M_arr.size else 0.0
        if m_max == 0.0:
            return _pack(x, [1.0], ([1.0] if x_true is not None else []), "breakdown", 0)
        e_M = _frexp_exp(m_max)
        e_M_min = _frexp_exp(float(np.min(m_abs[m_abs > 0.0])))
        M_inv_n: np.ndarray | None = _ldexp_safe(M_arr, -e_M) if (e_M - e_M_min) <= 500 else None
    else:
        M_arr = None
        e_M = 0
        M_inv_n = None

    x = np.zeros(n, dtype=float)
    rel_res = [1.0]

    if x_true is not None:
        x_true_arr = np.asarray(x_true, dtype=float)
        e0_m, e0_e = _quad_form_exp(A_arr, A_n, e_A, x_true_arr)
        has_e0 = bool(e0_m > 0.0 and math.isfinite(e0_m))
        a_errs = [1.0 if has_e0 else 0.0]
    else:
        x_true_arr = None
        e0_m, e0_e = 0.0, 0
        has_e0 = False
        a_errs = []

    best_x = np.zeros(n, dtype=float)
    best_true_rel = 1.0
    best_a_err = a_errs[0] if a_errs else 0.0
    best_iter = 0
    prev_refresh_rel = math.inf
    status = "max_iter"
    completed_steps = 0

    wide_range = (
        (A_n is None)
        or (M_arr is not None and M_inv_n is None)
        or ((e_b - e_b_min) > 500)
    )

    if wide_range:
        # Per-coordinate (mantissa, exponent) PCG path: preserves every active coordinate
        # across wide entry spans without single-exponent vector erasure.
        b_m, b_e = _to_vecexp(b_arr)
        b_norm_m, b_norm_e = _vecexp_norm_exp(b_m, b_e)
        r_m, r_e = b_m.copy(), b_e.copy()
        if M_arr is None:
            z_m, z_e = r_m.copy(), r_e.copy()
        else:
            z_m, z_e = _vecexp_matvec(M_arr, r_m, r_e)
        p_m, p_e = z_m.copy(), z_e.copy()
        rz_m, rz_e = _vecexp_dot(r_m, r_e, z_m, z_e)
        if rz_m <= 0.0 or not math.isfinite(rz_m):
            return _pack(x, rel_res, a_errs, "breakdown", 0)

        for step in range(1, max_iter + 1):
            Ap_m, Ap_e = _vecexp_matvec(A_arr, p_m, p_e)
            pAp_m, pAp_e = _vecexp_dot(p_m, p_e, Ap_m, Ap_e)
            if pAp_m <= 0.0 or not math.isfinite(pAp_m):
                status = "breakdown"
                break
            alpha_m, alpha_de = math.frexp(rz_m / pAp_m)
            alpha_e = rz_e - pAp_e + alpha_de
            dx_m, dx_e = _vecexp_scale(p_m, p_e, alpha_m, alpha_e)
            dx = _vecexp_to_float(dx_m, dx_e)
            if not np.all(np.isfinite(dx)):
                rel_res[-1] = math.inf
                return _pack(dx, rel_res, a_errs, "overflow", completed_steps)
            with np.errstate(over="ignore", under="ignore"):
                x_new = x + dx
            if not np.all(np.isfinite(x_new)):
                rel_res[-1] = math.inf
                return _pack(x_new, rel_res, a_errs, "overflow", completed_steps)
            if np.array_equal(x_new, x):
                true_rel = _true_rel_residual(A_arr, A_n, e_A, x, b_arr, b_n, e_b, b_n_norm, tol=tol)
                if true_rel <= best_true_rel:
                    best_x = x.copy()
                    best_true_rel = true_rel
                    if a_errs:
                        best_a_err = a_errs[-1]
                    best_iter = completed_steps
                rel_res[-1] = best_true_rel
                if a_errs:
                    a_errs[-1] = best_a_err
                status = "converged" if best_true_rel <= tol else "stagnated"
                return _pack(best_x, rel_res, a_errs, status, best_iter)

            x = x_new
            completed_steps = step
            r_m, r_e = _vecexp_axpy(r_m, r_e, -alpha_m, alpha_e, Ap_m, Ap_e)
            rn_m, rn_e = _vecexp_norm_exp(r_m, r_e)
            r_rel = (
                float(_ldexp_safe(np.array([rn_m / b_norm_m], dtype=float), rn_e - b_norm_e)[0])
                if rn_m > 0.0
                else 0.0
            )
            rel_res.append(r_rel)

            if x_true_arr is not None:
                if has_e0:
                    ee_m, ee_e = _quad_form_exp(A_arr, A_n, e_A, x - x_true_arr)
                    a_errs.append(_energy_ratio(ee_m, ee_e, e0_m, e0_e))
                else:
                    a_errs.append(0.0)

            if r_rel <= tol:
                true_rel = _true_rel_residual(A_arr, A_n, e_A, x, b_arr, b_n, e_b, b_n_norm, tol=tol)
                if true_rel <= best_true_rel:
                    best_x = x.copy()
                    best_true_rel = true_rel
                    if a_errs:
                        best_a_err = a_errs[-1]
                    best_iter = step
                if true_rel <= tol:
                    rel_res[-1] = true_rel
                    return _pack(x, rel_res, a_errs, "converged", step)
                if true_rel < 0.5 * prev_refresh_rel:
                    prev_refresh_rel = true_rel
                    r_m = np.zeros(n, dtype=float)
                    r_e = np.zeros(n, dtype=np.int64)
                    for i in range(n):
                        ms, es = _exact_int_dot_minus_b(A_arr[i], x, float(b_arr[i]))
                        r_m[i] = -ms
                        r_e[i] = es
                    if M_arr is None:
                        z_m, z_e = r_m.copy(), r_e.copy()
                    else:
                        z_m, z_e = _vecexp_matvec(M_arr, r_m, r_e)
                    rz_new_m, rz_new_e = _vecexp_dot(r_m, r_e, z_m, z_e)
                    if rz_new_m <= 0.0 or not math.isfinite(rz_new_m):
                        rel_res[-1] = best_true_rel
                        if a_errs:
                            a_errs[-1] = best_a_err
                        return _pack(best_x, rel_res, a_errs, "stagnated", best_iter)
                    p_m, p_e = z_m.copy(), z_e.copy()
                    rz_m, rz_e = rz_new_m, rz_new_e
                    continue
                rel_res[-1] = best_true_rel
                if a_errs:
                    a_errs[-1] = best_a_err
                return _pack(best_x, rel_res, a_errs, "stagnated", best_iter)

            if M_arr is None:
                z_m, z_e = r_m.copy(), r_e.copy()
            else:
                z_m, z_e = _vecexp_matvec(M_arr, r_m, r_e)
            rz_new_m, rz_new_e = _vecexp_dot(r_m, r_e, z_m, z_e)
            if rz_new_m <= 0.0 or not math.isfinite(rz_new_m):
                if rz_new_m == 0.0 and M_arr is None:
                    true_rel = _true_rel_residual(A_arr, A_n, e_A, x, b_arr, b_n, e_b, b_n_norm, tol=tol)
                    if true_rel <= best_true_rel:
                        best_x = x.copy()
                        best_true_rel = true_rel
                        if a_errs:
                            best_a_err = a_errs[-1]
                        best_iter = step
                    rel_res[-1] = best_true_rel
                    if a_errs:
                        a_errs[-1] = best_a_err
                    status = "converged" if best_true_rel <= tol else "stagnated"
                    return _pack(best_x, rel_res, a_errs, status, best_iter)
                status = "breakdown"
                break
            beta_m, beta_de = math.frexp(rz_new_m / rz_m)
            beta_e = rz_new_e - rz_e + beta_de
            p_m, p_e = _vecexp_axpy(z_m, z_e, beta_m, beta_e, p_m, p_e)
            rz_m, rz_e = rz_new_m, rz_new_e
    else:
        r = b_n.copy()
        r_u, e_r = _vec_split_exp(r)
        if M_arr is None:
            z_u, e_z = r_u.copy(), e_r
        else:
            z_u, e_z_rel = _matvec_scaled_exp(M_arr, M_inv_n, e_M, r_u)
            e_z = e_r + e_z_rel
        p_u, e_p = z_u.copy(), e_z
        rz_m, rz_e_rel = _scaled_dot_exp(r_u, z_u)
        rz_e = e_r + e_z + rz_e_rel
        if rz_m <= 0.0 or not math.isfinite(rz_m):
            return _pack(x, rel_res, a_errs, "breakdown", 0)

        delta_exp = e_b - e_A
        for step in range(1, max_iter + 1):
            Ap_u, e_Ap_rel = _matvec_scaled_exp(A_arr, A_n, e_A, p_u)
            e_Ap = e_p + e_Ap_rel
            pAp_m, pAp_e_rel = _scaled_dot_exp(p_u, Ap_u)
            pAp_e = e_p + e_Ap + pAp_e_rel
            if pAp_m <= 0.0 or not math.isfinite(pAp_m):
                status = "breakdown"
                break
            alpha_m, alpha_de = math.frexp(rz_m / pAp_m)
            alpha_e = rz_e - pAp_e + alpha_de
            dx = _ldexp_safe(alpha_m * p_u, alpha_e + e_p + delta_exp)
            if not np.all(np.isfinite(dx)):
                rel_res[-1] = math.inf
                return _pack(dx, rel_res, a_errs, "overflow", completed_steps)
            with np.errstate(over="ignore", under="ignore"):
                x_new = x + dx
            if not np.all(np.isfinite(x_new)):
                rel_res[-1] = math.inf
                return _pack(x_new, rel_res, a_errs, "overflow", completed_steps)
            if np.array_equal(x_new, x):
                true_rel = _true_rel_residual(A_arr, A_n, e_A, x, b_arr, b_n, e_b, b_n_norm, tol=tol)
                if true_rel <= best_true_rel:
                    best_x = x.copy()
                    best_true_rel = true_rel
                    if a_errs:
                        best_a_err = a_errs[-1]
                    best_iter = completed_steps
                rel_res[-1] = best_true_rel
                if a_errs:
                    a_errs[-1] = best_a_err
                status = "converged" if best_true_rel <= tol else "stagnated"
                return _pack(best_x, rel_res, a_errs, status, best_iter)

            x = x_new
            completed_steps = step
            r = r - _ldexp_safe(alpha_m * Ap_u, alpha_e + e_Ap)
            r_rel = _scaled_norm(r) / b_n_norm
            rel_res.append(r_rel)

            if x_true_arr is not None:
                if has_e0:
                    ee_m, ee_e = _quad_form_exp(A_arr, A_n, e_A, x - x_true_arr)
                    a_errs.append(_energy_ratio(ee_m, ee_e, e0_m, e0_e))
                else:
                    a_errs.append(0.0)

            if r_rel <= tol:
                true_rel = _true_rel_residual(A_arr, A_n, e_A, x, b_arr, b_n, e_b, b_n_norm, tol=tol)
                if true_rel <= best_true_rel:
                    best_x = x.copy()
                    best_true_rel = true_rel
                    if a_errs:
                        best_a_err = a_errs[-1]
                    best_iter = step
                if true_rel <= tol:
                    rel_res[-1] = true_rel
                    return _pack(x, rel_res, a_errs, "converged", step)
                # Recursive residual hit tol while true residual still exceeds tol:
                # refresh residual once (or while making >=2x progress); otherwise stagnated.
                if true_rel < 0.5 * prev_refresh_rel:
                    prev_refresh_rel = true_rel
                    Ax_u, e_Ax = _safe_matvec_exp(A_arr, x)
                    r = b_n - _ldexp_safe(Ax_u, e_Ax - e_b)
                    r_u, e_r = _vec_split_exp(r)
                    if M_arr is None:
                        z_u, e_z = r_u.copy(), e_r
                    else:
                        z_u, e_z_rel = _matvec_scaled_exp(M_arr, M_inv_n, e_M, r_u)
                        e_z = e_r + e_z_rel
                    rz_new_m, rz_new_e_rel = _scaled_dot_exp(r_u, z_u)
                    rz_new_e = e_r + e_z + rz_new_e_rel
                    if rz_new_m <= 0.0 or not math.isfinite(rz_new_m):
                        rel_res[-1] = best_true_rel
                        if a_errs:
                            a_errs[-1] = best_a_err
                        return _pack(best_x, rel_res, a_errs, "stagnated", best_iter)
                    p_u, e_p = z_u.copy(), e_z
                    rz_m, rz_e = rz_new_m, rz_new_e
                    continue
                rel_res[-1] = best_true_rel
                if a_errs:
                    a_errs[-1] = best_a_err
                return _pack(best_x, rel_res, a_errs, "stagnated", best_iter)

            r_u, e_r = _vec_split_exp(r)
            if M_arr is None:
                z_u, e_z = r_u.copy(), e_r
            else:
                z_u, e_z_rel = _matvec_scaled_exp(M_arr, M_inv_n, e_M, r_u)
                e_z = e_r + e_z_rel
            rz_new_m, rz_new_e_rel = _scaled_dot_exp(r_u, z_u)
            rz_new_e = e_r + e_z + rz_new_e_rel
            if rz_new_m <= 0.0 or not math.isfinite(rz_new_m):
                if rz_new_m == 0.0 and M_arr is None:
                    true_rel = _true_rel_residual(A_arr, A_n, e_A, x, b_arr, b_n, e_b, b_n_norm, tol=tol)
                    if true_rel <= best_true_rel:
                        best_x = x.copy()
                        best_true_rel = true_rel
                        if a_errs:
                            best_a_err = a_errs[-1]
                        best_iter = step
                    rel_res[-1] = best_true_rel
                    if a_errs:
                        a_errs[-1] = best_a_err
                    status = "converged" if best_true_rel <= tol else "stagnated"
                    return _pack(best_x, rel_res, a_errs, status, best_iter)
                status = "breakdown"
                break
            beta_m, beta_de = math.frexp(rz_new_m / rz_m)
            beta_e = rz_new_e - rz_e + beta_de
            t_e = beta_e + e_p
            e_p_new = max(e_z, t_e)
            p_raw = _ldexp_safe(z_u, e_z - e_p_new) + _ldexp_safe(beta_m * p_u, t_e - e_p_new)
            p_u, e_p_adj = _vec_split_exp(p_raw)
            e_p = e_p_new + e_p_adj
            rz_m, rz_e = rz_new_m, rz_new_e

    if status == "breakdown":
        if completed_steps == 0:
            return _pack(x, rel_res, a_errs, "breakdown", 0)
        rel_res[-1] = _true_rel_residual(A_arr, A_n, e_A, x, b_arr, b_n, e_b, b_n_norm, tol=tol)
        return _pack(x, rel_res, a_errs, "breakdown", completed_steps)

    # Iteration budget exhausted: return the final CG iterate x_k (A-norm optimal over K_k)
    # together with its matching true relative residual and A-norm energy error.
    true_rel = _true_rel_residual(A_arr, A_n, e_A, x, b_arr, b_n, e_b, b_n_norm, tol=tol)
    rel_res[-1] = true_rel
    if true_rel <= tol:
        status = "converged"
    return _pack(x, rel_res, a_errs, status, completed_steps)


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
        r_norm = _true_rel_residual(A_arr, A_n, e_A, x_cand, b_arr, b_n, e_b, b_n_norm, tol=tol)
        rel_res.append(r_norm)
        if r_norm <= best_r:
            best_x = x_cand
            best_r = r_norm
        if r_norm <= tol:
            return _pack(x_cand, rel_res, "converged")
        if breakdown:
            rel_res[-1] = best_r
            if v_raw_norm == 0.0:
                return _pack(best_x, rel_res, "breakdown")
            # Happy Krylov breakdown on full-rank H_sub whose binary64 residual still exceeds tol
            svals = np.linalg.svd(H[: k + 1, : k + 1], compute_uv=False)
            if svals.size == 0 or svals[0] == 0.0 or svals[-1] <= 1e-14 * svals[0]:
                return _pack(best_x, rel_res, "breakdown")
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


def _safe_matvec_exp(A_arr: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute A_arr @ q as (w_u, e_w) with A_arr @ q == w_u * 2**e_w using only active
    columns of A_arr so inactive extreme-scale entries never erase active small entries,
    and handling wide dynamic ranges in both A_arr and q without intermediate underflow.
    """
    n = A_arr.shape[0]
    nz_q = np.flatnonzero(q != 0.0)
    if nz_q.size == 0:
        return np.zeros(n, dtype=float), 0
    A_act = A_arr[:, nz_q]
    q_act = q[nz_q]
    abs_act = np.abs(A_act)
    a_max = float(np.max(abs_act))
    if a_max == 0.0:
        return np.zeros(n, dtype=float), 0
    e_max = _frexp_exp(a_max)
    e_min = _frexp_exp(float(np.min(abs_act[abs_act > 0.0])))
    q_abs = np.abs(q_act)
    e_q_max = _frexp_exp(float(np.max(q_abs)))
    e_q_min = _frexp_exp(float(np.min(q_abs)))

    if (e_max - e_min) <= 450 and (e_q_max - e_q_min) <= 450:
        A_s = _ldexp_safe(A_act, -e_max)
        q_s = _ldexp_safe(q_act, -e_q_max)
        w_s = A_s @ q_s
        w_max = float(np.max(np.abs(w_s)))
        if w_max == 0.0:
            return np.zeros(n, dtype=float), 0
        e_ws = _frexp_exp(w_max)
        return _ldexp_safe(w_s, -e_ws), e_max + e_q_max + e_ws

    # Wide active dynamic range: evaluate row-by-row via complementary exponent-safe dot
    row_mants = np.zeros(n, dtype=float)
    row_exps = np.zeros(n, dtype=int)
    any_nz = False
    for i in range(n):
        mv, ev = _scaled_dot_exp(A_act[i], q_act)
        if mv != 0.0 and math.isfinite(mv):
            row_mants[i] = mv
            row_exps[i] = ev
            any_nz = True
    if not any_nz:
        return np.zeros(n, dtype=float), 0
    nz_r = np.flatnonzero(row_mants != 0.0)
    e_w = int(np.max(row_exps[nz_r]))
    w_u = np.zeros(n, dtype=float)
    shifts = row_exps[nz_r] - e_w
    w_u[nz_r] = np.where(shifts >= -1074, np.ldexp(row_mants[nz_r], np.maximum(shifts, -1074)), 0.0)
    return w_u, e_w


def _exact_is_eigenvector(A_arr: np.ndarray, v: np.ndarray, lam: float) -> bool:
    """Return True iff the original unscaled dyadic vector v is an exact eigenvector of
    A_arr in exact rational arithmetic (A_arr @ v == lam_exact * v) and the reported
    Ritz value lam agrees with lam_exact.
    """
    if not (math.isfinite(lam) and np.all(np.isfinite(A_arr)) and np.all(np.isfinite(v))):
        return False
    n = v.shape[0]
    v_frac = [Fraction.from_float(float(val)) for val in v]
    nz_idx = [i for i, vf in enumerate(v_frac) if vf != 0]
    if not nz_idx:
        return False
    av_frac: list[Fraction] = []
    for i in range(n):
        row = A_arr[i]
        acc = Fraction(0)
        for j in nz_idx:
            af = float(row[j])
            if af != 0.0:
                acc += Fraction.from_float(af) * v_frac[j]
        av_frac.append(acc)
    p = nz_idx[0]
    lam_exact = av_frac[p] / v_frac[p]
    for i in range(n):
        if av_frac[i] != lam_exact * v_frac[i]:
            return False
    lam_f = Fraction.from_float(float(lam))
    if lam_exact == 0:
        return lam_f == 0
    return abs(lam_f - lam_exact) <= abs(lam_exact) * Fraction(1, 1 << 48)


def lanczos_tridiag(
    mat: np.ndarray,
    v0: np.ndarray,
    m: int,
    return_status: bool = False,
    breakdown_tol: float = 1e-14,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, str]:
    """Run up to m steps of symmetric Lanczos tridiagonalization starting from vector v0
    using per-step exponent-aware operator application (avoiding global scaling erasure of
    active small eigenvalues by inactive large entries), finite-input validation, explicit
    step-budget handling, and distinct reporting of certified exact invariant-subspace
    breakdown ('invariant_subspace', certified via exact dyadic arithmetic), uncertified
    floating-point zero residual ('numerical_zero', when computed beta_j == 0 without
    exact invariance certification), dynamic-range loss ('range_loss', when normalizing
    v0 drops a nonzero coordinate or nonzero entries span > 500 binary exponents, or when
    an intermediate wide-span Ritz scalar underflows binary64 or normalizing w_j / beta_j
    drops a nonzero coordinate, returned before continuing with a changed Krylov span),
    and tolerance-triggered early stopping (0 < beta_j <= breakdown_tol * scale ->
    'breakdown_tol'). The achieved node count is len(alphas) <= m; polynomial exactness
    up to degree 2*len(alphas) - 1 holds in exact arithmetic for completed or certified
    exact-breakdown runs. Other statuses: 'completed', 'empty_run', 'zero_start',
    'nonfinite', or 'overflow'.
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

    v0_abs = np.abs(v0_arr)
    v0_max = float(np.max(v0_abs))
    e_v = _frexp_exp(v0_max)
    e_v_min = _frexp_exp(float(np.min(v0_abs[v0_abs > 0.0])))
    v0_u = _ldexp_safe(v0_arr, -e_v)
    q = v0_u / float(np.sqrt(np.dot(v0_u, v0_u)))
    start_range_loss = bool(np.any((v0_arr != 0.0) & (q == 0.0)) or ((e_v - e_v_min) > 500))
    if start_range_loss:
        return _pack(np.zeros(0, dtype=float), np.zeros(0, dtype=float), "range_loss")

    a_abs = np.abs(A_arr)
    a_max = float(np.max(a_abs)) if A_arr.size else 0.0
    if a_max == 0.0:
        return _pack(
            np.zeros(1, dtype=float),
            np.zeros(0, dtype=float),
            "invariant_subspace",
        )
    e_A = _frexp_exp(a_max)
    e_A_min = _frexp_exp(float(np.min(a_abs[a_abs > 0.0])))

    alphas = np.zeros(m, dtype=float)
    betas = np.zeros(m - 1, dtype=float)
    q_prev = np.zeros_like(q, dtype=float)

    e_q_span = e_v - e_v_min
    e_A_span = e_A - e_A_min

    if (
        e_A_span <= 200
        and e_q_span <= 200
        and (2 * e_q_span + e_A_span) <= 200
        and abs(e_A) <= 300
    ):
        # Fast uniform/normal dynamic-range path: active products stay well above subnormal range
        A_n = _ldexp_safe(A_arr, -e_A)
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
                if b_val == 0.0 or (breakdown_tol > 0.0 and scale > 0.0 and b_val <= breakdown_tol * scale):
                    al_out = _ldexp_safe(alphas[: j + 1], e_A)
                    be_out = _ldexp_safe(betas[:j], e_A)
                    if b_val == 0.0:
                        is_cert_inv = (
                            (j == 0)
                            and (not start_range_loss)
                            and _exact_is_eigenvector(A_arr, v0_arr, float(al_out[0]))
                        )
                        stop_kind = "invariant_subspace" if is_cert_inv else "numerical_zero"
                    else:
                        stop_kind = "breakdown_tol"
                    st = stop_kind if (np.all(np.isfinite(al_out)) and np.all(np.isfinite(be_out))) else "overflow"
                    return _pack(al_out, be_out, st)
                betas[j] = b_val
                q_prev = q
                q = w / b_val
        al_out = _ldexp_safe(alphas, e_A)
        be_out = _ldexp_safe(betas, e_A)
        st = "completed" if (np.all(np.isfinite(al_out)) and np.all(np.isfinite(be_out))) else "overflow"
        return _pack(al_out, be_out, st)

    # Wide dynamic-range path: keep w = A @ q_j in per-coordinate (mantissa, exponent) form
    # and evaluate alpha_j via exact arbitrary-precision _vecexp_dot before float64 conversion,
    # avoiding single-exponent row packing loss (e.g. [[2^-600, 2^600], [2^600, 0]]).
    qm, qe = _to_vecexp(q)
    q_prev_m = np.zeros_like(qm)
    q_prev_e = np.zeros_like(qe)
    b_prev_m = 0.0
    b_prev_e = 0
    for j in range(m):
        wm, we = _vecexp_matvec(A_arr, qm, qe)
        w_raw_m, w_raw_e = _vecexp_norm_exp(wm, we)
        if j > 0 and b_prev_m != 0.0:
            wm, we = _vecexp_axpy(wm, we, -b_prev_m, b_prev_e, q_prev_m, q_prev_e)

        alpha_m, alpha_e = _vecexp_dot(qm, qe, wm, we)
        if not math.isfinite(alpha_m):
            return _pack(alphas[:j], betas[: max(j - 1, 0)], "overflow")
        if alpha_m == 0.0:
            alpha_val = 0.0
        else:
            alpha_val = float(_ldexp_safe(np.array([alpha_m], dtype=float), alpha_e)[0])
            if not math.isfinite(alpha_val):
                return _pack(alphas[:j], betas[: max(j - 1, 0)], "overflow")
            if alpha_val == 0.0:
                return _pack(alphas[:j], betas[: max(j - 1, 0)], "range_loss")
        alphas[j] = alpha_val

        if j < m - 1:
            wm, we = _vecexp_axpy(wm, we, -alpha_m, alpha_e, qm, qe)
            b_m, b_e = _vecexp_norm_exp(wm, we)

            # Exponent-safe comparison: b_m * 2**b_e <= breakdown_tol * max(||A q_j||, |alpha_j|, beta_{j-1})
            tol_stop = False
            if b_m > 0.0 and breakdown_tol > 0.0:
                scale_terms = [
                    (m_t, e_t)
                    for m_t, e_t in (
                        (w_raw_m, w_raw_e),
                        (abs(alpha_m), alpha_e),
                        (b_prev_m, b_prev_e),
                    )
                    if m_t > 0.0
                ]
                if scale_terms:
                    scale_m, scale_e = max(scale_terms, key=lambda pair: (pair[1], pair[0]))
                    bt_m, bt_e = math.frexp(breakdown_tol)
                    tol_m, tol_de = math.frexp(bt_m * scale_m)
                    tol_e = bt_e + scale_e + tol_de
                    tol_stop = (b_e, b_m) <= (tol_e, tol_m)

            if b_m == 0.0 or tol_stop:
                if b_m == 0.0:
                    is_cert_inv = (
                        (j == 0)
                        and (not start_range_loss)
                        and _exact_is_eigenvector(A_arr, v0_arr, float(alphas[0]))
                    )
                    stop_kind = "invariant_subspace" if is_cert_inv else "numerical_zero"
                else:
                    stop_kind = "breakdown_tol"
                return _pack(alphas[: j + 1], betas[:j], stop_kind)

            beta_val = float(_ldexp_safe(np.array([b_m], dtype=float), b_e)[0])
            if not math.isfinite(beta_val):
                return _pack(alphas[: j + 1], betas[:j], "overflow")
            if beta_val == 0.0:
                return _pack(alphas[: j + 1], betas[:j], "range_loss")

            # Normalize w_ve / beta_j into the next unit vector q_{j+1}; refuse with range_loss
            # if binary64 conversion drops any nonzero coordinate of w_ve.
            q_next_m = np.zeros_like(wm)
            q_next_e = np.zeros_like(we)
            for idx in range(wm.size):
                wmi = float(wm[idx])
                if wmi != 0.0:
                    qmi, dei = math.frexp(wmi / b_m)
                    q_next_m[idx] = qmi
                    q_next_e[idx] = int(we[idx]) - b_e + dei
            q_next = _vecexp_to_float(q_next_m, q_next_e)
            if not np.all(np.isfinite(q_next)):
                return _pack(alphas[: j + 1], betas[:j], "overflow")
            if np.any((wm != 0.0) & (q_next == 0.0)):
                return _pack(alphas[: j + 1], betas[:j], "range_loss")

            betas[j] = beta_val
            b_prev_m, b_prev_e = b_m, b_e
            q_prev_m, q_prev_e = qm, qe
            qm, qe = _to_vecexp(q_next)

    return _pack(alphas, betas, "completed")


def slq_logdet_quadrature_rule(
    alpha: np.ndarray, beta: np.ndarray, status: str
) -> tuple[np.ndarray, np.ndarray]:
    """Validate Lanczos tridiagonal output and build Golub-Welsch nodes and weights for log."""
    if status in {"overflow", "nonfinite", "range_loss"} or len(alpha) == 0:
        raise ValueError(f"Unusable Lanczos result ({status})")
    if not (np.isfinite(alpha).all() and np.isfinite(beta).all()):
        raise ValueError("Nonfinite tridiagonal coefficients")
    if len(alpha) == 1:
        theta = np.asarray(alpha, dtype=float).copy()
        weights = np.ones(1, dtype=float)
    else:
        theta, S = sla.eigh_tridiagonal(alpha, beta)
        weights = S[0, :] ** 2
    if not np.all(np.isfinite(theta) & (theta > 0.0)):
        raise ValueError("The SPD logarithm requires finite positive nodes")
    return theta, weights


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
    probe_node_counts: list[int] = []
    probe_statuses: list[str] = []
    for _ in range(n_probes):
        v = rng.choice([-1.0, 1.0], size=n)
        al, be, st = lanczos_tridiag(H, v, m_lanczos, return_status=True)
        theta, weights = slq_logdet_quadrature_rule(al, be, st)
        est_probes.append(float(n * np.sum(weights * np.log(theta))))
        all_nodes.append(theta)
        all_weights.append(weights)
        probe_node_counts.append(len(al))
        probe_statuses.append(st)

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
        "probe_node_counts": probe_node_counts,
        "probe_statuses": probe_statuses,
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
    (FP16 inputs + FP32 accumulation) relative dot-product error against a float64
    reference across N in [64, 16384]. Returns raw unfloored relative errors; any
    positive lower clip for logarithmic axes is applied only at plot time.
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

        # Pure FP32 and Kahan-compensated FP32 (raw unfloored relative errors vs float64 reference)
        p32 = x.astype(np.float32) * y.astype(np.float32)
        s32 = float(np.dot(x.astype(np.float32), y.astype(np.float32)))
        err_fp32.append(abs(s32 - exact) / abs(exact))
        s_kahan = kahan_sum_fp32(p32)
        err_kahan.append(abs(s_kahan - exact) / abs(exact))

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
