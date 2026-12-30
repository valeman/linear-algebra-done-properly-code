"""Lab 07: Matrix Functions f(A), Lagrange-Sylvester e^{At}, S4/Mamba SSMs & Muon/Shampoo Roots.

Companion executable laboratory for Chapter 7 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import math
import numpy as np
import scipy.linalg as la
import sympy as sp


def verify_defective_overshoot_symbolic_and_numeric(alpha: float = 11.0) -> dict[str, float | bool]:
    """Verify exact Lagrange-Sylvester e^{At} and interior local peak on (0, inf).

    For A = [[-1, alpha], [0, -1]] (strictly Hurwitz stable: lambda_1 = lambda_2 = -1 < 0),
    Lagrange-Sylvester interpolation gives the exact closed form:
        e^{At} = e^{-t} [[1, alpha * t], [0, 1]].
    Starting from unit state x(0) = [0, 1]^T, ||x(t)||_2 = e^{-t} sqrt(1 + alpha^2 t^2)
    attains a unique interior local maximum on (0, inf) at
        t* = (1 + sqrt(1 - 4/alpha^2)) / 2   (requires alpha > 2).
    Strict global overshoot above ||x(0)||_2 = 1 occurs iff alpha > alpha_c (~2.4853);
    for 2 < alpha <= alpha_c, the global maximum on [0, inf) remains at the boundary t = 0.
    """
    if alpha <= 2.0:
        raise ValueError(f"alpha must satisfy alpha > 2 for an interior local maximum (got {alpha})")
    t = sp.Symbol("t", nonnegative=True, real=True)
    a_sym = sp.nsimplify(alpha, rational=True)
    A_sym = sp.Matrix([[-1, a_sym], [0, -1]])
    exp_sym = sp.exp(A_sym * t)
    exp_ls = sp.exp(-t) * sp.Matrix([[1, a_sym * t], [0, 1]])
    sym_match = sp.simplify(exp_sym - exp_ls) == sp.zeros(2)

    # Exact interior local maximum t* on (0, inf) and boundary comparison against ||x(0)||_2 = 1
    t_star = 0.5 * (1.0 + np.sqrt(1.0 - 4.0 / (alpha**2)))
    peak_analytic = float(np.exp(-t_star) * np.sqrt(1.0 + (alpha * t_star) ** 2))
    is_global_overshoot = bool(peak_analytic > 1.0)
    global_max_t = float(t_star) if is_global_overshoot else 0.0
    global_max_norm = peak_analytic if is_global_overshoot else 1.0

    # Numerical check against scipy.linalg.expm (Padé scaling & squaring)
    A_num = np.array([[-1.0, alpha], [0.0, -1.0]])
    x0 = np.array([0.0, 1.0])
    x_peak_num = la.expm(A_num * t_star) @ x0
    peak_num = float(np.linalg.norm(x_peak_num, 2))
    expm_err = float(np.linalg.norm(la.expm(A_num * t_star) - np.exp(-t_star) * np.array([[1.0, alpha * t_star], [0.0, 1.0]]), 2))

    return {
        "sym_match": bool(sym_match),
        "alpha": alpha,
        "t_star": float(t_star),
        "peak_analytic": peak_analytic,
        "peak_numeric": peak_num,
        "is_global_overshoot": is_global_overshoot,
        "global_max_t": global_max_t,
        "global_max_norm": global_max_norm,
        "expm_err": expm_err,
    }


def ssm_discretization_benchmark(
    dt_values: list[float] | None = None, horizon: float = 4.0
) -> list[dict[str, float]]:
    """Compare exact ZOH e^{dt A}, Bilinear (Tustin), and Explicit Euler discretization on an SSM.

    Uses a 4x4 continuous-time damped oscillatory state matrix (HiPPO/S4 prototype) with
    Re(lambda_i) < 0, measuring terminal state error ||x_disc(T) - x_exact(T)||_2 / ||x_exact(T)||_2.
    """
    if dt_values is None:
        dt_values = [0.4, 0.2, 0.1, 0.05, 0.025]
    A = np.array(
        [
            [-0.4, 2.0, 0.0, 0.0],
            [-2.0, -0.4, 0.5, 0.0],
            [0.0, 0.0, -0.7, 3.5],
            [0.0, 0.0, -3.5, -0.7],
        ],
        dtype=float,
    )
    B = np.array([1.0, 0.0, 0.5, 0.0], dtype=float)
    x0 = np.array([1.0, -0.5, 0.8, 0.2], dtype=float)
    u_const = 0.5  # piecewise-constant input over [0, T]

    # Exact continuous-time terminal state for constant input u:
    # x(T) = e^{AT} x0 + A^{-1}(e^{AT} - I) B u
    E_T = la.expm(A * horizon)
    x_exact = E_T @ x0 + np.linalg.solve(A, (E_T - np.eye(4)) @ (B * u_const))
    norm_exact = float(np.linalg.norm(x_exact, 2))

    if horizon <= 0.0:
        raise ValueError(f"horizon must be positive (got {horizon})")
    I4 = np.eye(4)
    rows: list[dict[str, float]] = []
    for dt in dt_values:
        if dt <= 0.0:
            raise ValueError(f"dt must be positive (got {dt})")
        n_full = int(np.floor(horizon / dt + 1e-12))
        rem = float(horizon - n_full * dt)
        if rem <= 1e-12 * max(1.0, horizon):
            rem = 0.0

        # 1. Zero-Order Hold (exact for piecewise-constant input)
        A_zoh = la.expm(A * dt)
        B_zoh = np.linalg.solve(A, (A_zoh - I4) @ B)
        x_z = x0.copy()
        for _ in range(n_full):
            x_z = A_zoh @ x_z + B_zoh * u_const
        if rem > 0.0:
            A_zoh_rem = la.expm(A * rem)
            B_zoh_rem = np.linalg.solve(A, (A_zoh_rem - I4) @ B)
            x_z = A_zoh_rem @ x_z + B_zoh_rem * u_const

        # 2. Bilinear / Tustin transform (used in S4)
        M_left = I4 - 0.5 * dt * A
        A_bil = np.linalg.solve(M_left, I4 + 0.5 * dt * A)
        B_bil = np.linalg.solve(M_left, dt * B)
        x_b = x0.copy()
        for _ in range(n_full):
            x_b = A_bil @ x_b + B_bil * u_const
        if rem > 0.0:
            M_left_rem = I4 - 0.5 * rem * A
            A_bil_rem = np.linalg.solve(M_left_rem, I4 + 0.5 * rem * A)
            B_bil_rem = np.linalg.solve(M_left_rem, rem * B)
            x_b = A_bil_rem @ x_b + B_bil_rem * u_const

        # 3. Explicit Euler
        A_eu = I4 + dt * A
        B_eu = dt * B
        x_e = x0.copy()
        for _ in range(n_full):
            x_e = A_eu @ x_e + B_eu * u_const
        if rem > 0.0:
            x_e = (I4 + rem * A) @ x_e + (rem * B) * u_const

        rows.append(
            {
                "dt": dt,
                "err_zoh": float(np.linalg.norm(x_z - x_exact, 2) / norm_exact),
                "err_bilinear": float(np.linalg.norm(x_b - x_exact, 2) / norm_exact),
                "err_euler": float(np.linalg.norm(x_e - x_exact, 2) / norm_exact),
            }
        )
    return rows


def _safe_frobenius_prescale(M: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Scale a nonzero finite matrix M by an exact power of two so max|M_s| in [0.5, 1)
    before computing ||M_s||_F, guaranteeing safe norm accumulation without squaring
    overflow/underflow on uniform extreme scales (e.g., 1e200 * I or 1e-200 * I).

    Returns (M_scaled / frob_scaled, frob_scaled, exp) so that:
      - ||M||_F = 2^exp * frob_scaled,
      - M / ||M||_F = M_scaled / frob_scaled (unit Frobenius norm, zero SVD calls).

    Raises ValueError if M is empty, non-finite, or identically zero, and raises
    FloatingPointError if extreme internal dynamic range (e.g., diag(1e200, 1e-200))
    flushes any nonzero entry to zero during pre-scaling or Frobenius normalization.
    """
    M_arr = np.asarray(M, dtype=float)
    if M_arr.size == 0 or not np.all(np.isfinite(M_arr)):
        raise ValueError("Input matrix must be non-empty and contain only finite entries.")
    max_abs = float(np.max(np.abs(M_arr)))
    if max_abs == 0.0:
        raise ValueError("Input matrix must be nonzero for Newton-Schulz Frobenius scaling.")
    _, exp = math.frexp(max_abs)
    with np.errstate(over="ignore", under="ignore"):
        M_scaled = np.ldexp(M_arr, -exp)
    if np.any((M_arr != 0.0) & (M_scaled == 0.0)):
        raise FloatingPointError(
            "Unsupported dynamic range: pre-scaling underflowed a nonzero entry to zero."
        )
    frob_scaled = float(np.linalg.norm(M_scaled, "fro"))
    if not math.isfinite(frob_scaled) or frob_scaled == 0.0:
        raise FloatingPointError("Frobenius norm accumulation failed to produce a finite positive norm.")
    with np.errstate(over="ignore", under="ignore"):
        M_norm = M_scaled / frob_scaled
    if not np.all(np.isfinite(M_norm)) or np.any((M_arr != 0.0) & (M_norm == 0.0)):
        raise FloatingPointError(
            "Unsupported dynamic range: Frobenius normalization lost a nonzero entry."
        )
    return M_norm, frob_scaled, exp


def _safe_scale_by_sqrt_frob(M: np.ndarray, frob_scaled: float, exp: int, *, invert: bool) -> np.ndarray:
    """Multiply M by (2^exp * frob_scaled)^{-1/2} (invert=True) or ^{+1/2} (invert=False)
    using separate integer exponent halving and O(1) mantissa square root.

    Raises FloatingPointError if rescaling overflows binary64 range or flushes a nonzero entry to zero.
    """
    M_arr = np.asarray(M, dtype=float)
    q, r = divmod(exp, 2)
    sqrt_mant = math.sqrt(math.ldexp(frob_scaled, r))
    with np.errstate(over="ignore", under="ignore"):
        out = np.ldexp(M_arr / sqrt_mant, -q) if invert else np.ldexp(M_arr * sqrt_mant, q)
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("Unsupported dynamic range: square-root rescaling overflowed binary64.")
    if np.any((M_arr != 0.0) & (out == 0.0)):
        raise FloatingPointError(
            "Unsupported dynamic range: square-root rescaling underflowed a nonzero entry to zero."
        )
    return out


def verify_polar_identity(
    G: np.ndarray,
    U: np.ndarray,
    *,
    rtol: float = 1e-7,
    require_full_rank: bool = True,
    rank_tol: float | None = None,
) -> dict[str, float | int | bool | str]:
    """Verify defining polar identities, symmetric-factor positivity, active-subspace
    projector agreement, and rank-support convergence for U = polar(G) with zero SVD calls.

    Checks (in safely pre-scaled coordinates G_s = G / ||G||_F, using the smaller
    k x k Gram matrix where k = min(m, n)):
      - Full-rank semi-orthogonality: ||U^T U - I_n||_F / sqrt(n) (m >= n) or ||U U^T - I_m||_F / sqrt(m) (m < n)
      - Partial isometry identity:    ||U U^T U - U||_F / max(||U||_F, 1)
      - Polar factor symmetry:        ||H - H^T||_F / max(||H||_F, 1) where H = U^T G_s (m >= n) or G_s U^T (m < n)
      - Reconstruction identity:      ||U H - G_s||_F / ||G_s||_F (m >= n) or ||H U - G_s||_F / ||G_s||_F (m < n)
      - Genuine positivity of H_sym:  rounding-only spectral uncertainty eig_unc_h = 10 k eps max(||H_sym||_F, 1)
        (never inflated by candidate skew ||H - H^T||_F); every active singular value must be
        resolvable above 20 * eig_unc_h (otherwise status='inconclusive'), every active eigenvalue
        of H_sym must be strictly > eig_unc_h and match the corresponding singular value of G_s
        relatively within max(rtol * s_j, 2 * eig_unc_h).
      - Active-subspace scaled skew & symmetry: projecting H onto the SVD-free active eigenbasis
        B_act (size k x r_g from thin QR + Jordan-Wielandt eigh) and symmetrically scaling by
        sv_active^{-1/2} gives H_tilde = diag(sv_active^{-1/2}) (B_act^T H B_act) diag(sv_active^{-1/2}),
        whose canonical value is I_{r_g}. Both local_skew_err = 0.5 * ||H_tilde - H_tilde^T||_F
        and local_sym_err = ||0.5 * (H_tilde + H_tilde^T) - I_{r_g}||_F must lie within
        max(rtol, 2 * eig_unc_h / min(sv_active)), rejecting locally rotated active blocks that
        would pass global Frobenius skew checks.
      - Rank/support & projector agreement: numerical rank of G_s above rank_tol * sigma_1(G_s)
        matches the active unit-singular-value support and left/right orthogonal support projectors of U.
      Certification verifies these defining polar residual, spectral, support-projector, and
      scaled active-subspace checks at the stated tolerances.
    """
    G_s, _, _ = _safe_frobenius_prescale(G)
    U_arr = np.asarray(U, dtype=float)
    if rank_tol is not None and (not math.isfinite(rank_tol) or rank_tol <= 0.0):
        raise ValueError(f"rank_tol must be positive and finite (got {rank_tol}).")
    if G_s.ndim != 2 or U_arr.shape != G_s.shape or not np.all(np.isfinite(U_arr)):
        return {
            "certified": False,
            "status": "failed",
            "orth_err": float("inf"),
            "partial_isometry_err": float("inf"),
            "symmetry_err": float("inf"),
            "recon_err": float("inf"),
            "min_eig_h": float("-inf"),
            "eig_uncertainty_h": float("inf"),
            "numerical_rank_g": 0,
            "rank_tol": float("nan") if rank_tol is None else float(rank_tol),
            "support_err": float("inf"),
            "proj_err": float("inf"),
            "h_spec_err": float("inf"),
            "local_skew_err": float("inf"),
            "local_sym_err": float("inf"),
        }
    m, n = G_s.shape
    k = min(m, n)
    eps = float(np.finfo(float).eps)
    g_norm = max(float(np.linalg.norm(G_s, "fro")), 1e-300)
    u_norm = max(float(np.linalg.norm(U_arr, "fro")), 1.0)
    if m >= n:
        gram = U_arr.T @ U_arr
        orth_err = float(np.linalg.norm(gram - np.eye(n), "fro") / math.sqrt(n))
        partial_isometry_err = float(np.linalg.norm(U_arr @ gram - U_arr, "fro") / u_norm)
        H = U_arr.T @ G_s
        recon_err = float(np.linalg.norm(U_arr @ H - G_s, "fro") / g_norm)
        Q_g, R_g = np.linalg.qr(G_s, mode="reduced")
    else:
        gram = U_arr @ U_arr.T
        orth_err = float(np.linalg.norm(gram - np.eye(m), "fro") / math.sqrt(m))
        partial_isometry_err = float(np.linalg.norm(gram @ U_arr - U_arr, "fro") / u_norm)
        H = G_s @ U_arr.T
        recon_err = float(np.linalg.norm(H @ U_arr - G_s, "fro") / g_norm)
        Q_g, R_g = np.linalg.qr(G_s.T, mode="reduced")

    # SVD-free singular values & active subspaces of G_s via 2k x 2k Jordan-Wielandt eigh
    jw = np.zeros((2 * k, 2 * k), dtype=float)
    jw[:k, k:] = R_g
    jw[k:, :k] = R_g.T
    jw_evals, jw_evecs = np.linalg.eigh(jw)
    sv_g = np.maximum(jw_evals[k:][::-1], 0.0)
    sigma_1 = max(float(sv_g[0]), 1e-300)
    eff_rank_tol = float(max(m, n) * eps) if rank_tol is None else float(rank_tol)
    sv_thresh = eff_rank_tol * sigma_1
    r_g = int(np.sum(sv_g > sv_thresh))

    h_norm = max(float(np.linalg.norm(H, "fro")), 1.0)
    h_asym = float(np.linalg.norm(H - H.T, "fro"))
    symmetry_err = float(h_asym / h_norm)
    H_sym = 0.5 * (H + H.T)
    h_sym_norm = max(float(np.linalg.norm(H_sym, "fro")), 1.0)
    # Strictly floating-point rounding uncertainty — never inflated by candidate skew ||H - H^T||_F
    eig_unc_h = 10.0 * k * eps * h_sym_norm
    eigs_h_asc = np.linalg.eigvalsh(H_sym)
    min_eig_h = float(eigs_h_asc[0])
    eigs_h_desc = eigs_h_asc[::-1]

    gram_sym = 0.5 * (gram + gram.T)
    sv_u_desc = np.sqrt(np.maximum(np.linalg.eigvalsh(gram_sym)[::-1], 0.0))
    if require_full_rank:
        iso_ok = orth_err <= rtol
        psd_ok = (r_g == k) and (min_eig_h > eig_unc_h)
        active_sv_err = float(np.max(np.abs(sv_u_desc - 1.0))) if k > 0 else 0.0
        null_sv_err = 0.0
    else:
        iso_ok = partial_isometry_err <= rtol
        psd_ok = min_eig_h >= -eig_unc_h
        active_sv_err = float(np.max(np.abs(sv_u_desc[:r_g] - 1.0))) if r_g > 0 else 0.0
        null_sv_err = float(np.max(sv_u_desc[r_g:])) if r_g < k else 0.0

    resolvable = True
    if r_g > 0:
        sv_active = sv_g[:r_g]
        eigs_h_active = eigs_h_desc[:r_g]
        if not bool(np.all(sv_active > 20.0 * eig_unc_h)):
            resolvable = False
        active_pos_ok = bool(np.all(eigs_h_active > eig_unc_h))
        h_spec_diff = np.abs(eigs_h_active - sv_active)
        h_spec_tol = np.maximum(rtol * sv_active, 2.0 * eig_unc_h)
        h_spec_ok = bool(active_pos_ok and np.all(h_spec_diff <= h_spec_tol))
        h_spec_err = float(np.max(h_spec_diff / np.maximum(sv_active, sv_thresh)))

        # Active-subspace eigenbasis of H (size k x r_g) from Jordan-Wielandt eigh (zero SVD calls)
        W_act = jw_evecs[:, 2 * k - r_g :][:, ::-1]
        B_act, _ = np.linalg.qr(math.sqrt(2.0) * W_act[k:, :], mode="reduced")
        H_act = B_act.T @ H @ B_act
        inv_sqrt_sv = 1.0 / np.sqrt(sv_active)
        H_tilde = (inv_sqrt_sv[:, None] * H_act) * inv_sqrt_sv[None, :]
        local_skew_err = float(0.5 * np.linalg.norm(H_tilde - H_tilde.T, "fro"))
        local_sym_err = float(np.linalg.norm(0.5 * (H_tilde + H_tilde.T) - np.eye(r_g), "fro"))
        local_tol = max(rtol, 2.0 * eig_unc_h / float(sv_active[-1]))
        local_ok = bool((local_skew_err <= local_tol) and (local_sym_err <= local_tol))

        # SVD-free orthogonal support projector agreement ||U U^T - P_left||_F and ||U^T U - P_right||_F
        if r_g == k:
            if m >= n:
                U_active = Q_g
                proj_right_err = float(np.linalg.norm(gram - np.eye(n), "fro"))
                _, R_c = np.linalg.qr(np.hstack([U_arr, U_active]), mode="reduced")
                R_u = R_c[:, :k]
                R_a = R_c[:, k:]
                proj_left_err = float(np.linalg.norm(R_u @ R_u.T - R_a @ R_a.T, "fro"))
            else:
                V_active = Q_g
                proj_left_err = float(np.linalg.norm(gram - np.eye(m), "fro"))
                _, R_c = np.linalg.qr(np.hstack([U_arr.T, V_active]), mode="reduced")
                R_u = R_c[:, :k]
                R_a = R_c[:, k:]
                proj_right_err = float(np.linalg.norm(R_u @ R_u.T - R_a @ R_a.T, "fro"))
        else:
            A_act, _ = np.linalg.qr(math.sqrt(2.0) * W_act[:k, :], mode="reduced")
            if m >= n:
                U_active = Q_g @ A_act
                V_active = B_act
                P_right = V_active @ V_active.T
                proj_right_err = float(np.linalg.norm(gram - P_right, "fro"))
                _, R_c = np.linalg.qr(np.hstack([U_arr, U_active]), mode="reduced")
                R_u = R_c[:, :k]
                R_a = R_c[:, k:]
                proj_left_err = float(np.linalg.norm(R_u @ R_u.T - R_a @ R_a.T, "fro"))
            else:
                U_active = B_act
                V_active = Q_g @ A_act
                P_left = U_active @ U_active.T
                proj_left_err = float(np.linalg.norm(gram - P_left, "fro"))
                _, R_c = np.linalg.qr(np.hstack([U_arr.T, V_active]), mode="reduced")
                R_u = R_c[:, :k]
                R_a = R_c[:, k:]
                proj_right_err = float(np.linalg.norm(R_u @ R_u.T - R_a @ R_a.T, "fro"))
        proj_err = max(proj_left_err, proj_right_err)
    else:
        resolvable = False
        h_spec_ok = False
        h_spec_err = float("inf")
        local_ok = False
        local_skew_err = float("inf")
        local_sym_err = float("inf")
        proj_err = float("inf")

    support_err = max(active_sv_err, null_sv_err, proj_err)
    support_ok = bool(
        (active_sv_err <= rtol)
        and (null_sv_err <= rtol)
        and (proj_err <= rtol)
        and h_spec_ok
        and local_ok
    )
    all_checks_ok = bool(iso_ok and symmetry_err <= rtol and recon_err <= rtol and psd_ok and support_ok)
    if not resolvable:
        certified = False
        status = "inconclusive"
    elif all_checks_ok:
        certified = True
        status = "certified"
    else:
        certified = False
        status = "failed"
    return {
        "certified": certified,
        "status": status,
        "orth_err": orth_err,
        "partial_isometry_err": partial_isometry_err,
        "symmetry_err": symmetry_err,
        "recon_err": recon_err,
        "min_eig_h": min_eig_h,
        "eig_uncertainty_h": eig_unc_h,
        "numerical_rank_g": r_g,
        "rank_tol": eff_rank_tol,
        "support_err": support_err,
        "proj_err": proj_err,
        "h_spec_err": h_spec_err,
        "local_skew_err": local_skew_err,
        "local_sym_err": local_sym_err,
    }


def verify_inv_sqrt_identity(
    A: np.ndarray,
    Z: np.ndarray,
    *,
    rtol: float = 1e-6,
) -> dict[str, float | bool]:
    """Verify defining SPD inverse-square-root identities A Z^2 = I and Z A Z = I
    and strict positive definiteness of both A and Z (via symmetric eigenvalues above
    numerical uncertainty) in safely pre-scaled coordinates (A_s = A / s, Z_s = Z * sqrt(s))
    with zero SVD calls.
    """
    A_s, frob_scaled, exp = _safe_frobenius_prescale(A)
    Z_arr = np.asarray(Z, dtype=float)
    if (
        A_s.ndim != 2
        or A_s.shape[0] != A_s.shape[1]
        or Z_arr.shape != A_s.shape
        or not np.all(np.isfinite(Z_arr))
    ):
        return {
            "certified": False,
            "gz2_err": float("inf"),
            "zaz_err": float("inf"),
            "sym_err": float("inf"),
            "a_sym_err": float("inf"),
            "min_eig_a": float("-inf"),
            "min_eig_z": float("-inf"),
            "eig_uncertainty_z": float("inf"),
        }
    Z_s = _safe_scale_by_sqrt_frob(Z_arr, frob_scaled, exp, invert=False)
    n = A_s.shape[0]
    eps = float(np.finfo(float).eps)
    I_n = np.eye(n)
    gz2_err = float(np.linalg.norm(A_s @ (Z_s @ Z_s) - I_n, "fro") / math.sqrt(n))
    zaz_err = float(np.linalg.norm(Z_s @ A_s @ Z_s - I_n, "fro") / math.sqrt(n))
    a_asym = float(np.linalg.norm(A_s - A_s.T, "fro"))
    a_sym_err = float(a_asym / max(float(np.linalg.norm(A_s, "fro")), 1.0))
    z_asym = float(np.linalg.norm(Z_s - Z_s.T, "fro"))
    sym_err = float(z_asym / max(float(np.linalg.norm(Z_s, "fro")), 1.0))
    A_sym = 0.5 * (A_s + A_s.T)
    Z_sym = 0.5 * (Z_s + Z_s.T)
    eig_unc_a = max(0.5 * a_asym, 10.0 * n * eps * max(float(np.linalg.norm(A_sym, "fro")), 1.0))
    eig_unc_z = max(0.5 * z_asym, 10.0 * n * eps * max(float(np.linalg.norm(Z_sym, "fro")), 1.0))
    min_eig_a = float(np.linalg.eigvalsh(A_sym)[0])
    min_eig_z = float(np.linalg.eigvalsh(Z_sym)[0])
    spd_ok = bool((min_eig_a > eig_unc_a) and (min_eig_z > eig_unc_z))
    certified = bool(
        gz2_err <= rtol
        and zaz_err <= rtol
        and sym_err <= rtol
        and a_sym_err <= rtol
        and spd_ok
    )
    return {
        "certified": certified,
        "gz2_err": gz2_err,
        "zaz_err": zaz_err,
        "sym_err": sym_err,
        "a_sym_err": a_sym_err,
        "min_eig_a": min_eig_a,
        "min_eig_z": min_eig_z,
        "eig_uncertainty_z": eig_unc_z,
    }


def newton_schulz_polar_kernel(
    G: np.ndarray,
    n_iter: int = 15,
    record_iterates: bool = False,
    *,
    certify: bool = True,
    certify_tol: float = 1e-7,
    require_full_rank: bool = True,
    rank_tol: float | None = None,
) -> np.ndarray | tuple[np.ndarray, list[np.ndarray]]:
    """Strictly SVD-free, matrix-multiply-only Newton-Schulz polar iteration (Muon core).

    Pre-scales G by an exact power of two derived from max|G| for safe norm accumulation
    (raising ValueError on zero/non-finite input and FloatingPointError if extreme internal
    dynamic range flushes any nonzero entry to zero during normalization). Transposes wide
    inputs (m < n) so the inner Gram matrix X^T X always has size min(m, n) x min(m, n),
    applies X_{k+1} = 0.5 X_k (3 I - X_k^T X_k) with zero SVD calls, restores the original
    orientation in both the result and recorded history, and verifies defining polar
    identities, symmetric-factor positivity, and rank-support convergence before certifying
    the answer (when certify=True).
    """
    X, _, _ = _safe_frobenius_prescale(G)
    if X.ndim != 2:
        raise ValueError(f"Expected a 2D matrix for polar Newton-Schulz (got shape {X.shape}).")
    transposed = X.shape[0] < X.shape[1]
    if transposed:
        X = X.T
    I_k = np.eye(X.shape[1], dtype=X.dtype)
    history: list[np.ndarray] = [X.T.copy() if transposed else X.copy()] if record_iterates else []
    for _ in range(n_iter):
        X = 0.5 * X @ (3.0 * I_k - X.T @ X)
        if record_iterates:
            history.append(X.T.copy() if transposed else X.copy())
    X_out = X.T.copy() if transposed else X
    if not np.all(np.isfinite(X_out)):
        raise FloatingPointError("Newton-Schulz polar iteration produced non-finite entries.")
    if certify:
        check = verify_polar_identity(
            G,
            X_out,
            rtol=certify_tol,
            require_full_rank=require_full_rank,
            rank_tol=rank_tol,
        )
        if not check["certified"]:
            raise RuntimeError(f"Newton-Schulz polar defining identity check failed: {check}")
    return (X_out, history) if record_iterates else X_out


def coupled_newton_schulz_inv_sqrt_kernel(
    A: np.ndarray,
    n_iter: int = 15,
    record_iterates: bool = False,
    *,
    certify: bool = True,
    certify_tol: float = 1e-6,
) -> np.ndarray | tuple[np.ndarray, list[np.ndarray]]:
    """Strictly SVD-free coupled Newton-Schulz iteration for SPD A^{-1/2} (Shampoo core).

    Pre-scales A by an exact power of two from max|A| for safe norm accumulation (raising
    ValueError on zero/non-square/non-finite input and FloatingPointError if extreme internal
    dynamic range flushes any nonzero entry to zero during normalization), iterates
    Y_0 = A / s, Z_0 = I, T_k = 0.5 (3 I - Z_k Y_k), Y_{k+1} = Y_k T_k, Z_{k+1} = T_k Z_k,
    restores Z_k / sqrt(s) -> A^{-1/2} via separate exponent/mantissa square roots with zero
    SVD calls, and verifies A Z^2 = I and Z A Z = I before certifying the output (when certify=True).
    """
    A_arr = np.asarray(A, dtype=float)
    if A_arr.ndim != 2 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError(f"Expected a square 2D SPD matrix (got shape {A_arr.shape}).")
    Y, frob_scaled, exp = _safe_frobenius_prescale(A_arr)
    n = Y.shape[0]
    I_n = np.eye(n, dtype=float)
    Z = I_n.copy()
    history: list[np.ndarray] = (
        [_safe_scale_by_sqrt_frob(Z, frob_scaled, exp, invert=True)] if record_iterates else []
    )
    for _ in range(n_iter):
        T = 0.5 * (3.0 * I_n - Z @ Y)
        Y = Y @ T
        Z = T @ Z
        if record_iterates:
            history.append(_safe_scale_by_sqrt_frob(Z, frob_scaled, exp, invert=True))
    Z_out = _safe_scale_by_sqrt_frob(Z, frob_scaled, exp, invert=True)
    if certify:
        check = verify_inv_sqrt_identity(A_arr, Z_out, rtol=certify_tol)
        if not check["certified"]:
            raise RuntimeError(f"Coupled Newton-Schulz inverse-square-root identity check failed: {check}")
    return (Z_out, history) if record_iterates else Z_out


def newton_schulz_polar_and_inv_sqrt(
    n: int = 16, n_iter: int = 15, seed: int = 33, compute_diagnostics: bool = True
) -> dict[str, object]:
    """Verify SVD-free matrix-multiply-only Newton-Schulz kernels for Muon polar & Shampoo A^{-1/2}.

    Frobenius scaling and all Newton-Schulz updates execute strictly inside
    `newton_schulz_polar_kernel` and `coupled_newton_schulz_inv_sqrt_kernel` with zero SVD calls.
    When `compute_diagnostics=True`, post-hoc spectral-norm (ord=2) error trajectories are
    evaluated separately on the recorded iterates for plotting and verification; setting
    `compute_diagnostics=False` runs the entire routine with zero SVD calls.
    """
    rng = np.random.default_rng(seed)
    U_g, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V_g, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sig_g = np.geomspace(1.0, 0.2, n)
    G = (U_g * sig_g) @ V_g.T
    U_polar_exact = U_g @ V_g.T

    # 1. Strictly SVD-free Muon polar orthogonalization kernel
    polar_hist: list[np.ndarray] = []
    if compute_diagnostics:
        X_polar, polar_hist = newton_schulz_polar_kernel(G, n_iter=n_iter, record_iterates=True)
    else:
        X_polar = newton_schulz_polar_kernel(G, n_iter=n_iter, record_iterates=False)

    # 2. Strictly SVD-free coupled Newton-Schulz SPD inverse square root kernel
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs = np.geomspace(1.0, 0.15, n)
    A = (Q * eigs) @ Q.T
    A_inv_sqrt_exact = (Q * (1.0 / np.sqrt(eigs))) @ Q.T

    inv_sqrt_hist: list[np.ndarray] = []
    if compute_diagnostics:
        A_inv_sqrt, inv_sqrt_hist = coupled_newton_schulz_inv_sqrt_kernel(
            A, n_iter=n_iter, record_iterates=True
        )
    else:
        A_inv_sqrt = coupled_newton_schulz_inv_sqrt_kernel(A, n_iter=n_iter, record_iterates=False)

    result: dict[str, object] = {
        "X_polar": X_polar,
        "A_inv_sqrt": A_inv_sqrt,
        "n_iter": n_iter,
    }
    if not compute_diagnostics:
        return result

    # Post-hoc spectral-norm diagnostics (separated cleanly from the SVD-free kernels)
    I_n = np.eye(n)
    polar_orth_errs = [float(np.linalg.norm(Xk.T @ Xk - I_n, 2)) for Xk in polar_hist]
    polar_exact_errs = [float(np.linalg.norm(Xk - U_polar_exact, 2)) for Xk in polar_hist]
    ref_norm = float(np.linalg.norm(A_inv_sqrt_exact, 2))
    inv_sqrt_errs = [float(np.linalg.norm(Zk - A_inv_sqrt_exact, 2) / ref_norm) for Zk in inv_sqrt_hist]

    result.update(
        {
            "polar_orth_errs": polar_orth_errs,
            "polar_exact_errs": polar_exact_errs,
            "inv_sqrt_errs": inv_sqrt_errs,
            "final_polar_orth_err": polar_orth_errs[-1],
            "final_polar_exact_err": polar_exact_errs[-1],
            "final_inv_sqrt_err": inv_sqrt_errs[-1],
        }
    )
    return result


def quintic_muon_and_higham_instability_demo(seed: int = 31) -> dict[str, object]:
    """Verify (1) Muon's 5-step quintic polar polynomial (a=3.4445, b=-4.7750, c=2.0315)
    lifting small singular values into [0.68, 1.25] and (2) Higham's conditional
    instability warning for Shampoo's coupled matrix-root Newton-Schulz on ill-conditioned SPD
    matrices (distinct from Muon's polar iteration).
    """
    # 1) 5-step tuned quintic odd polynomial on [0.02, 1.0] (Muon polar orthogonalization)
    a, b, c = 3.4445, -4.7750, 2.0315
    s0 = np.geomspace(0.02, 1.0, 20)
    s_cubic = s0.copy()
    s_quintic = s0.copy()
    for _ in range(5):
        s_cubic = 1.5 * s_cubic - 0.5 * (s_cubic**3)
        s_quintic = a * s_quintic + b * (s_quintic**3) + c * (s_quintic**5)

    # 2) Coupled Newton-Schulz on ill-conditioned SPD (kappa = 1e6) vs well-conditioned (kappa = 10)
    rng = np.random.default_rng(seed)
    n = 12
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    errs_by_cond: dict[str, float] = {}
    for label, cond in [("well_k10", 10.0), ("ill_k1e6", 1e6)]:
        eigs = np.geomspace(1.0, 1.0 / cond, n)
        A = (Q * eigs) @ Q.T
        A_ref = (Q * (1.0 / np.sqrt(eigs))) @ Q.T
        Z_out = coupled_newton_schulz_inv_sqrt_kernel(A, n_iter=35, record_iterates=False)
        errs_by_cond[label] = float(np.linalg.norm(Z_out - A_ref, 2) / np.linalg.norm(A_ref, 2))

    return {
        "quintic_5step_min": float(np.min(s_quintic)),
        "quintic_5step_max": float(np.max(s_quintic)),
        "cubic_5step_min": float(np.min(s_cubic)),
        "coupled_ns_well_err": errs_by_cond["well_k10"],
        "coupled_ns_ill_err": errs_by_cond["ill_k1e6"],
    }


def shampoo_inv_fourth_root_and_rect_muon(seed: int = 37) -> dict[str, float]:
    """Verify two distinct Newton-Schulz families separately:
    (1) Shampoo's two-pass coupled matrix-root Newton-Schulz for SPD A^{-1/4} using
        Y_k * sqrt(s) -> (A^{-1/2})^{+1/2} = A^{-1/4} (distinct from polar orthogonalization:
        at scalar 16, polar is 1 while 16^{-1/4} = 1/2), and
    (2) Muon's rectangular m x n (32 x 16) polar orthogonalization via cubic/quintic polar updates.
    """
    rng = np.random.default_rng(seed)
    n = 12
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs = np.geomspace(1.0, 0.1, n)
    A = (Q * eigs) @ Q.T
    A_m14_exact = (Q * (eigs ** (-0.25))) @ Q.T

    def coupled_ns(M: np.ndarray, steps: int = 18) -> tuple[np.ndarray, np.ndarray]:
        Y, frob_scaled, exp = _safe_frobenius_prescale(M)
        Z = np.eye(Y.shape[0])
        for _ in range(steps):
            T = 0.5 * (3.0 * np.eye(Y.shape[0]) - Z @ Y)
            Y = Y @ T
            Z = T @ Z
        return (
            _safe_scale_by_sqrt_frob(Y, frob_scaled, exp, invert=False),
            _safe_scale_by_sqrt_frob(Z, frob_scaled, exp, invert=True),
        )  # (M^{+1/2}, M^{-1/2})

    A_p12, A_m12 = coupled_ns(A)
    # Pass 2 on A^{-1/2}: forward factor Y*sqrt(s) gives (A^{-1/2})^{+1/2} = A^{-1/4}!
    A_m14_from_m12, _ = coupled_ns(A_m12)
    # Equivalently, inverse factor Z/sqrt(s) on A^{+1/2} gives (A^{+1/2})^{-1/2} = A^{-1/4}!
    _, A_m14_from_p12 = coupled_ns(A_p12)

    err_y = float(np.linalg.norm(A_m14_from_m12 - A_m14_exact, 2) / np.linalg.norm(A_m14_exact, 2))
    err_z = float(np.linalg.norm(A_m14_from_p12 - A_m14_exact, 2) / np.linalg.norm(A_m14_exact, 2))

    # Rectangular 32 x 16 Muon polar orthogonalization
    G = rng.standard_normal((32, 16))
    U_g, _, Vt_g = np.linalg.svd(G, full_matrices=False)
    polar_ref = U_g @ Vt_g
    X = newton_schulz_polar_kernel(G, n_iter=18, record_iterates=False)
    rect_polar_err = float(np.linalg.norm(X - polar_ref, 2))

    return {
        "shampoo_m14_from_Y_err": err_y,
        "shampoo_m14_from_Z_err": err_z,
        "rect_muon_polar_err": rect_polar_err,
    }


if __name__ == "__main__":
    print("=== Lab 07: Matrix Functions, Defective e^{At}, SSMs & Newton-Schulz ===")
    print("Defective overshoot:", verify_defective_overshoot_symbolic_and_numeric())
    for row in ssm_discretization_benchmark():
        print(
            f"dt={row['dt']:.3f} | ZOH={row['err_zoh']:.2e} | "
            f"Bilinear={row['err_bilinear']:.2e} | Euler={row['err_euler']:.2e}"
        )
    ns = newton_schulz_polar_and_inv_sqrt()
    print(
        f"Newton-Schulz (k={len(ns['polar_orth_errs']) - 1}): polar_orth={ns['final_polar_orth_err']:.2e} | "
        f"polar_exact={ns['final_polar_exact_err']:.2e} | inv_sqrt={ns['final_inv_sqrt_err']:.2e}"
    )
    print("Quintic & Higham:", quintic_muon_and_higham_instability_demo())
    print("Shampoo A^{-1/4} & Rect Muon:", shampoo_inv_fourth_root_and_rect_muon())
