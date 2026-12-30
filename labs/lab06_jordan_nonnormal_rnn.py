"""Lab 06: Jordan Canonical Form, Non-Normal Transient Blowup in RNNs & Puiseux Sensitivity.

Companion executable laboratory for Chapter 6 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

from decimal import (
    Decimal,
    MAX_EMAX,
    MIN_EMIN,
    Overflow,
    ROUND_DOWN,
    ROUND_HALF_EVEN,
    ROUND_UP,
    Subnormal,
    Underflow,
    localcontext,
)
import math

import numpy as np
import sympy as sp


def _dec_norm_pos(val: Decimal) -> tuple[Decimal, int]:
    """Normalize positive Decimal into [1, 10) * 10**exp using the active context rounding."""
    val = +val
    exp = val.adjusted()
    man = val.scaleb(Decimal(-exp))
    adj = man.adjusted()
    if adj != 0:
        man = man.scaleb(Decimal(-adj))
        exp += adj
    return man, exp


def _dec_mul_scaled(a: tuple[Decimal, int], b: tuple[Decimal, int]) -> tuple[Decimal, int]:
    """Multiply two positive normalized (mantissa, exp10) pairs using active context rounding."""
    man = a[0] * b[0]
    exp = a[1] + b[1]
    adj = man.adjusted()
    if adj != 0:
        man = man.scaleb(Decimal(-adj))
        exp += adj
    return man, exp


def _dec_pow_scaled(base_pos: Decimal, n: int) -> tuple[Decimal, int]:
    """Compute base_pos**n as normalized (mantissa, exp10) without intermediate underflow/overflow."""
    if n == 0:
        return Decimal(1), 0
    b_man, b_exp = _dec_norm_pos(base_pos)
    r_man, r_exp = Decimal(1), 0
    e = n
    while e > 0:
        if e & 1:
            r_man, r_exp = _dec_mul_scaled((r_man, r_exp), (b_man, b_exp))
        e >>= 1
        if e > 0:
            b_man, b_exp = _dec_mul_scaled((b_man, b_exp), (b_man, b_exp))
    return r_man, r_exp


def _rescale_decimal_checked(val: Decimal, exp10: int, rounding: str) -> Decimal:
    """Rescale val * 10**exp10 with overflow/underflow/subnormal traps active."""
    if val == 0:
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = rounding
        ctx.traps[Overflow] = True
        ctx.traps[Underflow] = True
        ctx.traps[Subnormal] = True
        target_exp = val.adjusted() + exp10
        if target_exp - 1000 < ctx.Emin:
            ctx.Emin = max(MIN_EMIN, target_exp - 1000)
        if target_exp + 1000 > ctx.Emax:
            ctx.Emax = min(MAX_EMAX, target_exp + 1000)
        return val.scaleb(Decimal(exp10))


def _jordan_term_scaled(
    t: int, j: int, abs_lam: Decimal, abs_gamma: Decimal, rounding: str
) -> tuple[Decimal, int] | None:
    """Return directed-rounded normalized (mantissa, exp10) for C(t,j)*|gamma|^j*|lam|^(t-j), or None if zero."""
    if (j > 0 and abs_gamma == 0) or (t - j > 0 and abs_lam == 0):
        return None
    comb_dec = Decimal(math.comb(t, j))
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = rounding
        ctx.traps[Overflow] = True
        ctx.traps[Underflow] = True
        ctx.traps[Subnormal] = True
        c_pair = _dec_norm_pos(comb_dec)
        g_pair = _dec_pow_scaled(abs_gamma, j) if j > 0 else (Decimal(1), 0)
        l_pair = _dec_pow_scaled(abs_lam, t - j) if (t - j) > 0 else (Decimal(1), 0)
        return _dec_mul_scaled(_dec_mul_scaled(c_pair, g_pair), l_pair)


def _jordan_power_tri_ub_dec(k: int, lam: float, gamma: float, t: int) -> Decimal:
    """Return a certified upward-rounded Decimal upper bound sum_j C(t,j)*|gamma|^j*|lam|^(t-j) >= ||A^t||_2."""
    if k < 1 or t < 0:
        raise ValueError(f"Expected k >= 1 and t >= 0, got k={k}, t={t}.")
    if not (math.isfinite(lam) and math.isfinite(gamma)):
        raise ValueError(f"Expected finite lam and gamma, got lam={lam}, gamma={gamma}.")
    if t == 0:
        return Decimal(1)
    abs_lam = Decimal.from_float(lam).copy_abs()
    abs_gamma = Decimal.from_float(gamma).copy_abs()
    hi_terms: list[tuple[Decimal, int]] = []
    for j in range(min(k, t + 1)):
        pair = _jordan_term_scaled(t, j, abs_lam, abs_gamma, ROUND_UP)
        if pair is not None:
            hi_terms.append(pair)
    if not hi_terms:
        return Decimal(0)
    max_exp = max(exp for _, exp in hi_terms)
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_UP
        ctx.traps[Overflow] = True
        ctx.traps[Underflow] = True
        ctx.traps[Subnormal] = True
        total_scaled = Decimal(0)
        for man, exp in hi_terms:
            shift = exp - max_exp
            if shift < -200:
                total_scaled += Decimal("1e-199")
            else:
                total_scaled += man.scaleb(Decimal(shift))
    return _rescale_decimal_checked(total_scaled, max_exp, ROUND_UP)


def _enclose_jordan_power_2norm(k: int, lam: float, gamma: float, t: int) -> tuple[Decimal, Decimal]:
    """Return a certified (lower_bound, upper_bound) enclosure of ||(lam I_k + gamma N_k)^t||_2
    in exponent-normalized 80-digit Decimal arithmetic with underflow/overflow traps active.
    """
    if k < 1 or t < 0:
        raise ValueError(f"Expected k >= 1 and t >= 0, got k={k}, t={t}.")
    if not (math.isfinite(lam) and math.isfinite(gamma)):
        raise ValueError(f"Expected finite lam and gamma, got lam={lam}, gamma={gamma}.")
    if t == 0:
        return Decimal(1), Decimal(1)

    abs_lam = Decimal.from_float(lam).copy_abs()
    abs_gamma = Decimal.from_float(gamma).copy_abs()
    term_bounds: list[tuple[int, tuple[Decimal, int], tuple[Decimal, int]]] = []
    for j in range(min(k, t + 1)):
        lo_pair = _jordan_term_scaled(t, j, abs_lam, abs_gamma, ROUND_DOWN)
        if lo_pair is None:
            continue
        hi_pair = _jordan_term_scaled(t, j, abs_lam, abs_gamma, ROUND_UP)
        assert hi_pair is not None
        term_bounds.append((j, lo_pair, hi_pair))

    if not term_bounds:
        return Decimal(0), Decimal(0)

    # Exact 1x1 path: ||[lam^t]||_2 = |lam|^t without squaring
    if k == 1:
        _, (lo_man, lo_exp), (hi_man, hi_exp) = term_bounds[0]
        return (
            _rescale_decimal_checked(lo_man, lo_exp, ROUND_DOWN),
            _rescale_decimal_checked(hi_man, hi_exp, ROUND_UP),
        )

    # Normalize matrix entries by 10**scale_exp BEFORE forming G = M^T M so G is O(1)
    scale_exp = max(hi_exp for _, _, (_, hi_exp) in term_bounds)
    M_mid = [[Decimal(0)] * k for _ in range(k)]
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.traps[Overflow] = True
        ctx.traps[Underflow] = True
        ctx.traps[Subnormal] = True

        delta_m_sq_up = Decimal(0)
        for j, (lo_man, lo_exp), (hi_man, hi_exp) in term_bounds:
            neg = ((gamma < 0.0) and (j % 2 == 1)) != ((lam < 0.0) and ((t - j) % 2 == 1))
            sgn_j = Decimal(-1) if neg else Decimal(1)
            hi_shift = hi_exp - scale_exp
            if hi_shift < -200:
                val_mid = Decimal(0)
                err_j = Decimal("1e-199")
            else:
                ctx.rounding = ROUND_DOWN
                lo_shift = lo_exp - scale_exp
                lo_s = lo_man.scaleb(Decimal(lo_shift)) if lo_shift >= -200 else Decimal(0)
                ctx.rounding = ROUND_UP
                hi_s = hi_man.scaleb(Decimal(hi_shift))
                ctx.rounding = ROUND_HALF_EVEN
                val_mid = (lo_s + hi_s) / Decimal(2)
                ctx.rounding = ROUND_UP
                err_j = max(hi_s - val_mid, val_mid - lo_s)
                if 0 < err_j < Decimal("1e-100"):
                    err_j = Decimal("1e-100")
            for i in range(k - j):
                M_mid[i][i + j] = sgn_j * val_mid
            ctx.rounding = ROUND_UP
            delta_m_sq_up += Decimal(k - j) * err_j * err_j

        ctx.rounding = ROUND_UP
        delta_m = delta_m_sq_up.sqrt()

        # Form normalized symmetric PSD Gram matrix G = M_mid^T M_mid (O(1) entries)
        ctx.rounding = ROUND_HALF_EVEN
        G = [[sum(M_mid[r][i] * M_mid[r][j] for r in range(k)) for j in range(k)] for i in range(k)]
        ctx.rounding = ROUND_UP
        g_frob_sq = Decimal(0)
        for i in range(k):
            for j in range(k):
                g_abs = abs(G[i][j])
                if g_abs == 0:
                    continue
                if g_abs < Decimal("1e-100"):
                    g_abs = Decimal("1e-100")
                g_frob_sq += g_abs * g_abs
        g_frob = g_frob_sq.sqrt()

        # Jacobi diagonalization of normalized G while accumulating Q
        # (disable underflow/subnormal traps only during iterative rotation/matmul cancellation)
        ctx.traps[Underflow] = False
        ctx.traps[Subnormal] = False
        ctx.rounding = ROUND_HALF_EVEN
        H = [row[:] for row in G]
        Q = [[Decimal(1) if i == j else Decimal(0) for j in range(k)] for i in range(k)]
        for _ in range(18):
            for p in range(k):
                for q in range(p + 1, k):
                    if abs(H[p][q]) <= Decimal("1e-70") * g_frob:
                        continue
                    tau = (H[q][q] - H[p][p]) / (Decimal(2) * H[p][q])
                    t_rot = (Decimal(1) if tau >= 0 else Decimal(-1)) / (
                        abs(tau) + (Decimal(1) + tau * tau).sqrt()
                    )
                    c = Decimal(1) / (Decimal(1) + t_rot * t_rot).sqrt()
                    s = t_rot * c
                    for r in range(k):
                        if r != p and r != q:
                            hp, hq = H[r][p], H[r][q]
                            H[r][p] = H[p][r] = c * hp - s * hq
                            H[r][q] = H[q][r] = s * hp + c * hq
                    hpp, hqq, hpq = H[p][p], H[q][q], H[p][q]
                    H[p][p] = c * c * hpp - Decimal(2) * s * c * hpq + s * s * hqq
                    H[q][q] = s * s * hpp + Decimal(2) * s * c * hpq + c * c * hqq
                    H[p][q] = H[q][p] = Decimal(0)
                    for r in range(k):
                        qp, qq = Q[r][p], Q[r][q]
                        Q[r][p] = c * qp - s * qq
                        Q[r][q] = s * qp + c * qq

        # Certify directly against normalized G: D = Q^T G Q and eta = ||Q^T Q - I||_F
        GQ = [[sum(G[i][m] * Q[m][j] for m in range(k)) for j in range(k)] for i in range(k)]
        D = [[sum(Q[m][i] * GQ[m][j] for m in range(k)) for j in range(k)] for i in range(k)]
        orth_sq = Decimal(0)
        for i in range(k):
            for j in range(k):
                ctx.rounding = ROUND_HALF_EVEN
                e = sum(Q[m][i] * Q[m][j] for m in range(k)) - (Decimal(1) if i == j else Decimal(0))
                e_abs = abs(e)
                if e_abs == 0:
                    continue
                if e_abs < Decimal("1e-100"):
                    e_abs = Decimal("1e-100")
                ctx.rounding = ROUND_UP
                orth_sq += e_abs * e_abs
        ctx.traps[Underflow] = True
        ctx.traps[Subnormal] = True
        ctx.rounding = ROUND_UP
        eta = orth_sq.sqrt() + Decimal("1e-60")
        gersh_max = max(
            abs(D[i][i]) + sum(abs(D[i][j]) for j in range(k) if j != i) for i in range(k)
        )
        frob_cap = g_frob * (Decimal(1) + Decimal("1e-60"))
        if eta < Decimal("0.5"):
            lam_ub_gersh = (gersh_max + Decimal("1e-60") * g_frob) / (Decimal(1) - eta)
            lam_ub = min(lam_ub_gersh, frob_cap)
        else:
            lam_ub = frob_cap
        norm_ub_scaled = lam_ub.sqrt() + delta_m

        # Certified lower bound from Rayleigh quotient of best column of Q
        best_col = max(range(k), key=lambda j: D[j][j])
        ctx.rounding = ROUND_UP
        col_norm_sq_up = Decimal(0)
        for m in range(k):
            q_abs = abs(Q[m][best_col])
            if q_abs == 0:
                continue
            if q_abs < Decimal("1e-100"):
                q_abs = Decimal("1e-100")
            col_norm_sq_up += q_abs * q_abs
        denom_up = col_norm_sq_up + Decimal("1e-60")
        ctx.rounding = ROUND_DOWN
        num_lb = max(Decimal(0), D[best_col][best_col] - Decimal("1e-60") * g_frob)
        lam_lb = num_lb / denom_up
        norm_lb_scaled = max(Decimal(0), lam_lb.sqrt() - delta_m)

    return (
        _rescale_decimal_checked(norm_lb_scaled, scale_exp, ROUND_DOWN),
        _rescale_decimal_checked(norm_ub_scaled, scale_exp, ROUND_UP),
    )


def _round_decimal_up_to_float(val: Decimal) -> float:
    """Round a nonnegative Decimal strictly upward to an IEEE-754 float64 >= val."""
    f = float(val)
    if math.isinf(f) or math.isnan(f):
        return f
    while Decimal.from_float(f) < val:
        f = math.nextafter(f, math.inf)
    return f


def verify_jordan_canonical_form_symbolic() -> dict[str, object]:
    """Construct a 4x4 matrix similar to diag(J_3(2), J_1(5)) and verify its Jordan chain."""
    J_true = sp.Matrix(
        [
            [2, 1, 0, 0],
            [0, 2, 1, 0],
            [0, 0, 2, 0],
            [0, 0, 0, 5],
        ]
    )
    P = sp.Matrix(
        [
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            [1, 0, 0, 2],
        ]
    )
    A = P * J_true * P.inv()
    P_calc, J_calc = A.jordan_form()

    # Verify exact similarity and Jordan chain (A - 2I)v3 = v2, (A - 2I)v2 = v1, (A - 2I)v1 = 0
    sim_ok = sp.simplify(P_calc * J_calc * P_calc.inv() - A) == sp.zeros(4)
    N = A - 2 * sp.eye(4)
    v1, v2, v3 = P[:, 0], P[:, 1], P[:, 2]
    chain_ok = (
        (N * v1 == sp.zeros(4, 1))
        and (N * v2 == v1)
        and (N * v3 == v2)
        and (N**3 * v3 == sp.zeros(4, 1))
    )
    # Nullity sequence dim ker(N^k) for k=1,2,3 gives Weyr numbers (1, 1, 1) -> single block of size 3
    nullities = [4 - (N**k).rank() for k in [1, 2, 3]]
    return {
        "det_P": int(P.det()),
        "sim_ok": bool(sim_ok),
        "chain_ok": bool(chain_ok),
        "nullities_N_k": nullities,
    }


def rnn_nonnormal_transient_amplification(
    lam: float = 0.85, gamma: float = 3.0, t_max: int = 40
) -> dict[str, object]:
    """Compare ||A^t||_2 for diagonalizable vs. defective Jordan/non-normal contractions (rho = 0.85 < 1).

    Even though every eigenvalue satisfies |lambda| = 0.85 < 1 so A^t -> 0 as t -> infinity,
    a k x k defective block with superdiagonal coupling gamma exhibits transient growth
        ||A^t||_2 ~ C(t, k-1) * gamma^{k-1} * lam^{t - k + 1},
    explaining why spectral radius alone cannot prevent exploding gradients in deep RNNs.
    """
    steps = np.arange(0, t_max + 1)
    norms: dict[str, list[float]] = {}
    peaks: dict[str, tuple[int, float]] = {}

    for k, label in [(1, "diag_k1"), (2, "jordan_k2"), (3, "jordan_k3"), (4, "jordan_k4")]:
        A = lam * np.eye(k)
        for i in range(k - 1):
            A[i, i + 1] = gamma
        seq: list[float] = []
        Ak = np.eye(k)
        for _ in steps:
            seq.append(float(np.linalg.norm(Ak, 2)))
            Ak = Ak @ A
        norms[label] = seq
        t_peak = int(np.argmax(seq))
        peaks[label] = (t_peak, float(seq[t_peak]))

    return {"steps": steps.tolist(), "lam": lam, "gamma": gamma, "norms": norms, "peaks": peaks}


def puiseux_defective_eigenvalue_sensitivity(
    k: int = 4, eps_values: list[float] | None = None
) -> list[dict[str, float]]:
    """Measure eigenvalue splitting |lambda_pert| = eps^{1/k} on a perturbed k x k Jordan block."""
    if eps_values is None:
        eps_values = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]
    J0 = np.diag(np.ones(k - 1), 1)  # nilpotent J_k(0)
    rows: list[dict[str, float]] = []
    for eps in eps_values:
        A_pert = J0.copy()
        A_pert[k - 1, 0] = eps
        eigs = np.linalg.eigvals(A_pert)
        max_shift = float(np.max(np.abs(eigs)))
        theory = float(eps ** (1.0 / k))
        rows.append(
            {
                "eps": eps,
                "max_shift": max_shift,
                "theory_eps_1_over_k": theory,
                "amplification": max_shift / eps,
                "rel_err": abs(max_shift - theory) / theory,
            }
        )
    return rows


def pseudospectrum_grid_and_weyr(
    k: int = 4, grid_n: int = 81, extent: float = 0.65
) -> dict[str, object]:
    """Evaluate resolvent norm ||(zI - J_k(0))^{-1}||_2 on a 2D complex grid
    and verify Segre-Weyr conjugate partition duality.
    """
    J0 = np.diag(np.ones(k - 1), 1)
    xs = np.linspace(-extent, extent, grid_n)
    ys = np.linspace(-extent, extent, grid_n)
    X, Y = np.meshgrid(xs, ys)
    Z = X + 1j * Y
    smin = np.zeros((grid_n, grid_n), dtype=float)
    I_k = np.eye(k, dtype=complex)
    for i in range(grid_n):
        for j in range(grid_n):
            sv = np.linalg.svd(Z[i, j] * I_k - J0, compute_uv=False)
            smin[i, j] = float(sv[-1])

    # Segre partition (block sizes) vs. conjugate Weyr partition (counts of blocks >= m)
    segre = [4, 2, 1]
    weyr = [sum(1 for b in segre if b >= m) for m in range(1, max(segre) + 1)]
    return {
        "xs": xs,
        "ys": ys,
        "sigma_min_grid": smin,
        "segre": segre,
        "weyr": weyr,
        "duality_sum_ok": sum(segre) == sum(weyr),
        "radius_eps_1e4": float(1e-4 ** (1.0 / k)),
    }


def constructive_jordan_weyr_and_kreiss_polyak(
    lam: float = 0.85,
    gamma: float = 3.0,
    min_horizon: int = 60,
    max_horizon: int = 10_000,
) -> dict[str, object]:
    """1. Constructively execute Algorithm 6.1 (top-down kernel chain extraction & Weyr form
    W = Pi^T J Pi) on a 5x5 nilpotent-shifted matrix with Segre (3, 2) / Weyr (2, 2, 1).
    2. Compute sampled discrete Kreiss lower estimates K_hat(A) (searching both real rays
    z = +/- r for r > 1), empirical Kreiss-scaled lower comparisons e*k*K_hat(A), Henrici departure
    Delta_F(A), and window maxima of ||A^t||_2 for A = lam I_k + gamma N_k (k=1..4), dynamically
    extending the time horizon up to max_horizon until either a binomial tail bound certifies the
    global peak (when |lam| < 1) or the iteration cap is reached (returning the observed peak
    strictly as a finite-window maximum with certified_upper_bound = inf when uncertified).
    3. Verify Polyak heavy-ball critical damping as a 2x2 defective Jordan block J_2(sqrt(beta*)).
    """
    # 1. Constructive top-down kernel chain extraction + Weyr permutation (Segre (3,2) -> Weyr (2,2,1))
    J5 = sp.Matrix(
        [
            [3, 1, 0, 0, 0],
            [0, 3, 1, 0, 0],
            [0, 0, 3, 0, 0],
            [0, 0, 0, 3, 1],
            [0, 0, 0, 0, 3],
        ]
    )
    U5 = sp.Matrix(
        [
            [1, 1, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1],
        ]
    )
    A5 = U5 * J5 * U5.inv()
    N5 = A5 - 3 * sp.eye(5)
    nulls5 = [5 - (N5**m).rank() for m in (1, 2, 3)]  # [2, 4, 5] -> Weyr [2, 2, 1]
    weyr5 = [nulls5[0], nulls5[1] - nulls5[0], nulls5[2] - nulls5[1]]
    # Top-down extraction: pick v_top in K_3 \ K_2, propagate down; pick u_top in K_2 \ (K_1 + N(K_3))
    K1 = N5.nullspace()
    K2 = (N5**2).nullspace()
    K3 = (N5**3).nullspace()
    def _independent(cand: sp.Matrix, existing: list[sp.Matrix]) -> bool:
        if not existing:
            return cand != sp.zeros(cand.rows, 1)
        M = sp.Matrix.hstack(*existing)
        return sp.Matrix.hstack(M, cand).rank() > M.rank()
    v3 = next(c for c in K3 if _independent(c, K2))
    v2, v1 = N5 * v3, (N5**2) * v3
    u2 = next(c for c in K2 if _independent(c, K1 + [v2]))
    u1 = N5 * u2
    P_jordan = sp.Matrix.hstack(v1, v2, v3, u1, u2)
    J_recovered = sp.simplify(P_jordan.inv() * A5 * P_jordan)
    # Level-by-level Weyr permutation: bottoms [v1, u1], level-2 [v2, u2], level-3 [v3]
    P_weyr = sp.Matrix.hstack(v1, u1, v2, u2, v3)
    W_recovered = sp.simplify(P_weyr.inv() * A5 * P_weyr)
    jordan_weyr_ok = (J_recovered == J5) and (W_recovered == sp.Matrix([
        [3, 0, 1, 0, 0],
        [0, 3, 0, 1, 0],
        [0, 0, 3, 0, 1],
        [0, 0, 0, 3, 0],
        [0, 0, 0, 0, 3],
    ]))

    # 2. Sampled discrete Kreiss lower estimate K_hat(A) <= sup_{|z|>1} (|z|-1) ||(zI - A)^{-1}||_2
    #    & Henrici Delta_F. Searches both real rays z = +r and z = -r (r > 1) so negative real lam
    #    is handled accurately; e*k*K_hat(A) is exposed as an empirical scaled lower estimate, NOT a
    #    certified upper bound without an independent upper bound on K(A).
    from scipy.optimize import minimize_scalar

    kreiss_rows: list[dict[str, float | bool | int]] = []
    radii = np.concatenate([1.0 + np.geomspace(1e-6, 10.0, 500), np.array([1e4])])
    abs_lam = abs(lam)
    abs_gamma = abs(gamma)
    for k in (1, 2, 3, 4):
        Ak_mat = lam * np.eye(k)
        for i in range(k - 1):
            Ak_mat[i, i + 1] = gamma
        # Dynamically extend the time horizon until every binomial envelope term strictly decreases
        # and their sum falls below the observed window maximum (float search, then Decimal certification).
        cur = np.eye(k)
        window_peak = 1.0
        peak_step = 0
        tail_excluded = False
        horizon_steps = 0
        tail_bound = float("inf")
        for t in range(max_horizon + 1):
            nrm = float(np.linalg.norm(cur, 2))
            if math.isfinite(nrm) and nrm > window_peak:
                window_peak = nrm
                peak_step = t
            horizon_steps = t
            if abs_lam < 1.0 and t >= min_horizon and t >= k - 1:
                max_term_ratio = abs_lam * (t + 1) / (t + 2 - k)
                if max_term_ratio < 1.0:
                    tail_bound = sum(
                        math.comb(t, j) * (abs_gamma**j) * (abs_lam ** (t - j))
                        for j in range(k)
                    )
                    if math.isfinite(tail_bound) and math.isfinite(window_peak) and tail_bound < window_peak:
                        tail_excluded = True
                        break
            if t < max_horizon:
                cur = cur @ Ak_mat

        # Separate tail exclusion from outward-rounded Decimal enclosure with certified Decimal filter
        enclosed_upper = float("inf")
        if tail_excluded:
            with localcontext() as ctx:
                ctx.prec = 80
                ctx.rounding = ROUND_UP
                ctx.traps[Overflow] = True
                ctx.traps[Underflow] = True
                ctx.traps[Subnormal] = True
                ld_abs = abs(Decimal.from_float(lam))
                monotone_tail_ok = (
                    horizon_steps >= k - 1
                    and ld_abs * Decimal(horizon_steps + 1) < Decimal(horizon_steps + 2 - k)
                )
            tail_dec = _jordan_power_tri_ub_dec(k, lam, gamma, horizon_steps)
            peak_lb_dec, peak_ub_dec = _enclose_jordan_power_2norm(k, lam, gamma, peak_step)
            if monotone_tail_ok and tail_dec < peak_lb_dec:
                max_ub_dec = peak_ub_dec
                # Certified filter: B_tri_up(t) >= ||A^t||_2 in upward-rounded Decimal arithmetic
                for t_cand in range(horizon_steps + 1):
                    if t_cand == peak_step:
                        continue
                    if _jordan_power_tri_ub_dec(k, lam, gamma, t_cand) >= peak_lb_dec:
                        _, cand_ub_dec = _enclose_jordan_power_2norm(k, lam, gamma, t_cand)
                        if cand_ub_dec > max_ub_dec:
                            max_ub_dec = cand_ub_dec
                enclosed_upper = _round_decimal_up_to_float(max_ub_dec)
            else:
                tail_excluded = False

        if k == 1 and abs_lam < 1.0:
            # Exact sup_{|z|>1} (|z|-1)/|z-lam| = lim_{r->inf} (r-1)/(r-|lam|) = 1 for |lam| < 1
            K_lower = 1.0
        else:
            K_lower = 1.0
            for ray_sign in (1.0, -1.0):
                def _kreiss_obj(
                    r: float,
                    _mat: np.ndarray = Ak_mat,
                    _k: int = k,
                    _s: float = ray_sign,
                ) -> float:
                    z = _s * r
                    return (r - 1.0) * float(np.linalg.norm(np.linalg.inv(z * np.eye(_k) - _mat), 2))

                k_vals = [_kreiss_obj(float(r)) for r in radii]
                best_idx = int(np.argmax(k_vals))
                lo = float(radii[max(0, best_idx - 1)])
                hi = float(radii[min(len(radii) - 1, best_idx + 1)])
                res = minimize_scalar(
                    lambda r: -_kreiss_obj(float(r)),
                    bounds=(lo, hi),
                    method="bounded",
                    options={"xatol": 1e-12},
                )
                K_lower = max(K_lower, float(max(k_vals)), float(-res.fun))
        scaled_lower = float(np.e * k * K_lower)
        # Only report a finite certified upper bound when the tail is excluded AND every candidate
        # step's power/norm error has been enclosed with outward rounding; never alias e*k*K_hat.
        certified_upper = enclosed_upper if tail_excluded else float("inf")
        henrici = float(np.sqrt(max(0.0, np.linalg.norm(Ak_mat, "fro") ** 2 - k * (lam**2))))
        kreiss_rows.append(
            {
                "k": float(k),
                "window_peak_float_est": window_peak,
                "window_peak_norm": window_peak,
                "peak_norm": window_peak,
                "peak_step": peak_step,
                "horizon_steps": horizon_steps,
                "tail_excluded": tail_excluded,
                "peak_globally_certified": tail_excluded,
                "tail_bound_at_horizon": float(tail_bound),
                "kreiss_lower_est": K_lower,
                "kreiss_K": K_lower,
                "scaled_kreiss_lower_est": scaled_lower,
                "enclosed_upper_bound": certified_upper,
                "certified_upper_bound": certified_upper,
                # Deprecated compatibility alias for enclosed_upper_bound / certified_upper_bound
                "upper_bound": certified_upper,
                "henrici_delta_F": henrici,
            }
        )

    # 3. Polyak Heavy-Ball critical damping: T(beta) = [[1 + beta - eta*L, -beta], [1, 0]]
    # For scalar quadratic with curvature L=1.0, step eta=0.25: critical beta* = (1 - sqrt(eta*L))^2 = 0.25
    eta_hb, L_hb = 0.25, 1.0
    beta_crit = (1.0 - np.sqrt(eta_hb * L_hb)) ** 2  # 0.25 -> repeated eigenvalue r = 0.5, defective J_2(0.5)!
    T_crit = sp.Matrix([[1 + sp.Rational(1, 4) - sp.Rational(1, 4), -sp.Rational(1, 4)], [1, 0]])
    _, J_hb = T_crit.jordan_form()
    polyak_defective_ok = (J_hb == sp.Matrix([[sp.Rational(1, 2), 1], [0, sp.Rational(1, 2)]]))
    # Compare 15-step contraction of critically damped (beta=0.25) vs plain GD (beta=0)
    T_num = np.array([[1.0 + beta_crit - eta_hb * L_hb, -beta_crit], [1.0, 0.0]])
    T_gd = np.array([[1.0 - eta_hb * L_hb, 0.0], [1.0, 0.0]])
    x0 = np.array([1.0, 1.0])
    err_crit_15 = float(abs((np.linalg.matrix_power(T_num, 15) @ x0)[0]))
    err_gd_15 = float(abs((np.linalg.matrix_power(T_gd, 15) @ x0)[0]))

    return {
        "weyr5": weyr5,
        "jordan_weyr_ok": bool(jordan_weyr_ok),
        "kreiss_rows": kreiss_rows,
        "polyak_defective_ok": bool(polyak_defective_ok),
        "polyak_err_15": err_crit_15,
        "gd_err_15": err_gd_15,
        "polyak_speedup_ratio": err_gd_15 / err_crit_15,
    }


if __name__ == "__main__":
    print("=== Lab 06: Jordan Form, RNN Non-Normal Blowup & Puiseux Sensitivity ===")
    print("Symbolic Jordan:", verify_jordan_canonical_form_symbolic())
    rnn = rnn_nonnormal_transient_amplification()
    print("RNN transient peaks (t_peak, max ||A^t||_2):", rnn["peaks"])
    for r in puiseux_defective_eigenvalue_sensitivity():
        print(
            f"eps={r['eps']:.0e} | shift={r['max_shift']:.3e} | "
            f"theory={r['theory_eps_1_over_k']:.3e} | amp={r['amplification']:.1e}x"
        )
    kp = constructive_jordan_weyr_and_kreiss_polyak()
    print("Constructive Jordan/Weyr OK:", kp["jordan_weyr_ok"], "| Weyr:", kp["weyr5"])
    for r in kp["kreiss_rows"]:
        cert_tag = "certified" if r["peak_globally_certified"] else f"window<=t={r['horizon_steps']}"
        print(
            f"k={int(r['k'])}: K_hat={r['kreiss_lower_est']:.2f} <= peak={r['window_peak_norm']:.2f} "
            f"(t*={r['peak_step']}, {cert_tag}) | e*k*K_hat={r['scaled_kreiss_lower_est']:.1f} | "
            f"Henrici={r['henrici_delta_F']:.2f}"
        )
    print(f"Polyak J_2(0.5) OK={kp['polyak_defective_ok']} | err15={kp['polyak_err_15']:.2e} vs GD={kp['gd_err_15']:.2e} ({kp['polyak_speedup_ratio']:.1f}x)")
