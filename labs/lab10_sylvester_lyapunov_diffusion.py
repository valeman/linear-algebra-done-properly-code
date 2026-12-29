"""Lab 10: Matrix Equations (Sylvester, Lyapunov, Riccati), Diffusion SDEs & LQR Control.

Companion executable laboratory for Chapter 10 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import math
import numpy as np
import scipy.linalg as sla
import sympy as sp


def verify_sylvester_kronecker_symbolic() -> dict[str, object]:
    """Symbolically verify unique solvability of AX + XB = C via Kronecker vectorization
    (I_n kron A + B^T kron I_m) vec(X) = vec(C) when sigma(A) cap sigma(-B) = empty.
    """
    A = sp.Matrix([[1, 2], [0, 3]])  # eigenvalues {1, 3}
    B = sp.Matrix([[2, 1], [0, 4]])  # eigenvalues {2, 4} -> -sigma(B) = {-2, -4}, disjoint!
    C = sp.Matrix([[5, 11], [6, 17]])

    K = sp.kronecker_product(sp.eye(2), A) + sp.kronecker_product(B.T, sp.eye(2))
    det_K = int(K.det())
    # Column-major vec(C)
    vec_C = sp.Matrix([C[0, 0], C[1, 0], C[0, 1], C[1, 1]])
    vec_X = K.LUsolve(vec_C)
    X = sp.Matrix([[vec_X[0], vec_X[2]], [vec_X[1], vec_X[3]]])
    res_ok = (A * X + X * B - C) == sp.zeros(2)
    return {
        "det_kronecker": det_K,
        "X_exact": [[str(X[i, j]) for j in range(2)] for i in range(2)],
        "residual_zero": bool(res_ok),
    }


def _max_component_abs(arr: np.ndarray) -> float:
    """Overflow-safe componentwise maximum max(|Re|, |Im|) across a real or complex array."""
    if arr.size == 0:
        return 0.0
    if np.iscomplexobj(arr):
        return float(max(np.max(np.abs(arr.real)), np.max(np.abs(arr.imag))))
    return float(np.max(np.abs(arr)))


def _ldexp_array(arr: np.ndarray, exp: int) -> np.ndarray:
    """Binary power-of-two scaling arr * 2**exp (exact whenever nonzero entries do not underflow)."""
    if exp == 0:
        return arr.copy()
    with np.errstate(over="ignore", under="ignore"):
        if np.iscomplexobj(arr):
            return np.ldexp(arr.real, exp) + 1j * np.ldexp(arr.imag, exp)
        return np.ldexp(arr, exp)


def _has_underflowed_nonzero(orig: np.ndarray, scaled: np.ndarray) -> bool:
    """Return True if shifting `orig` to `scaled` flushed any nonzero real/imag component to zero."""
    if np.iscomplexobj(orig):
        return bool(
            np.any((orig.real != 0.0) & (scaled.real == 0.0))
            or np.any((orig.imag != 0.0) & (scaled.imag == 0.0))
        )
    return bool(np.any((orig != 0.0) & (scaled == 0.0)))


def _split_rhs_exponent_bands(C: np.ndarray, band_width: int = 512) -> list[tuple[np.ndarray, int]]:
    """Decompose C into disjoint binary-exponent bands C = sum_k C^{(k)} so each nonzero band
    has componentwise max(|Re|, |Im|) in [2^{e_k-1}, 2^{e_k}) and internal dynamic range <= 2^{band_width}.

    Leaves C == 0 unscaled as [(C, 0)]. For ordinary inputs (spread <= 512 bits ~ 10^{154}),
    returns a single band with zero overhead; for extreme mixed-scale inputs such as
    diag(1e200, 1e-200), prevents global scaling from erasing small nonzero entries.
    """
    if _max_component_abs(C) == 0.0:
        return [(C.copy(), 0)]

    if not np.iscomplexobj(C):
        nz = C != 0.0
        _, exps = np.frexp(np.abs(C))
        remaining = nz.copy()
        bands: list[tuple[np.ndarray, int]] = []
        while np.any(remaining):
            e_max = int(np.max(exps[remaining]))
            in_band = remaining & (exps >= e_max - band_width)
            band = np.where(in_band, C, 0.0)
            bands.append((band, e_max))
            remaining &= ~in_band
        return bands

    nz_r = C.real != 0.0
    nz_i = C.imag != 0.0
    _, exps_r = np.frexp(np.abs(C.real))
    _, exps_i = np.frexp(np.abs(C.imag))
    rem_r = nz_r.copy()
    rem_i = nz_i.copy()
    bands = []
    while np.any(rem_r) or np.any(rem_i):
        candidates: list[int] = []
        if np.any(rem_r):
            candidates.append(int(np.max(exps_r[rem_r])))
        if np.any(rem_i):
            candidates.append(int(np.max(exps_i[rem_i])))
        e_max = max(candidates)
        in_r = rem_r & (exps_r >= e_max - band_width)
        in_i = rem_i & (exps_i >= e_max - band_width)
        band_r = np.where(in_r, C.real, 0.0)
        band_i = np.where(in_i, C.imag, 0.0)
        bands.append((band_r + 1j * band_i, e_max))
        rem_r &= ~in_r
        rem_i &= ~in_i
    return bands


def bartels_stewart_sylvester(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Constructive Bartels-Stewart algorithm solving AX + XB = C in O(m^3 + n^3) flops
    via complex Schur decompositions A = U T_A U^H and B = V S_B V^H (both upper-triangular),
    reducing to column-by-column O(mn(m+n)) triangular back-substitution.

    Preserves complex output whenever any of A, B, or C is complex (never discarding small
    imaginary solutions) and returns real float64 whenever all inputs are real. Scales (A, B)
    jointly by 2^{-e_ab} using componentwise max(|Re|, |Im|) (signaling FloatingPointError if
    extreme operator scale disparity underflows a nonzero entry in A or B), leaves C = 0 at
    zero, and partitions nonzero C into exponent bands of width <= 512 bits so mixed-scale
    right-hand sides (e.g., C = diag(1e200, 1e-200)) solve componentwise without erasing small
    nonzero entries. True solutions exceeding binary64 range raise OverflowError.
    """
    A_arr = np.asarray(A)
    B_arr = np.asarray(B)
    C_arr = np.asarray(C)
    is_complex = bool(np.iscomplexobj(A_arr) or np.iscomplexobj(B_arr) or np.iscomplexobj(C_arr))
    dtype = np.complex128 if is_complex else np.float64
    A_arr = A_arr.astype(dtype, copy=False)
    B_arr = B_arr.astype(dtype, copy=False)
    C_arr = C_arr.astype(dtype, copy=False)

    if not (np.all(np.isfinite(A_arr)) and np.all(np.isfinite(B_arr)) and np.all(np.isfinite(C_arr))):
        raise ValueError("Inputs A, B, and C must contain only finite entries.")

    # Binary exponent shift of (A, B) by 2^{-e_ab} using componentwise max(|Re|, |Im|).
    max_ab = max(_max_component_abs(A_arr), _max_component_abs(B_arr))
    e_ab = math.frexp(max_ab)[1] if max_ab > 0.0 else 0

    A_s = _ldexp_array(A_arr, -e_ab)
    B_s = _ldexp_array(B_arr, -e_ab)
    if _has_underflowed_nonzero(A_arr, A_s) or _has_underflowed_nonzero(B_arr, B_s):
        raise FloatingPointError(
            "Joint power-of-two scaling underflowed a nonzero entry in A or B due to extreme scale disparity."
        )

    T_A, U = sla.schur(A_s, output="complex")
    S_B, V = sla.schur(B_s, output="complex")
    m, n = C_arr.shape
    I_m = np.eye(m, dtype=np.complex128)
    X_total = np.zeros((m, n), dtype=dtype)

    # Linearity in C: solve each exponent band C^{(k)} reusing (T_A, U, S_B, V), leaving C = 0 at 0.
    for C_band, e_c in _split_rhs_exponent_bands(C_arr):
        C_s = _ldexp_array(C_band, -e_c)
        if _has_underflowed_nonzero(C_band, C_s):
            raise FloatingPointError(
                "Right-hand side band scaling unexpectedly underflowed a nonzero entry of C."
            )
        F = U.conj().T @ C_s @ V
        Y = np.zeros((m, n), dtype=np.complex128)
        for j in range(n):
            rhs = F[:, j].copy()
            if j > 0:
                rhs -= Y[:, :j] @ S_B[:j, j]
            Y[:, j] = sla.solve_triangular(T_A + S_B[j, j] * I_m, rhs, lower=False)
        X_s = U @ Y @ V.conj().T
        if not is_complex:
            # For real A, B, C with sigma(A) cap sigma(-B) = empty, the unique solution is real.
            X_s = X_s.real
        X_band = _ldexp_array(X_s, e_c - e_ab)
        if not np.all(np.isfinite(X_band)):
            raise OverflowError("Sylvester solution exceeds finite binary64 range.")
        with np.errstate(over="ignore"):
            X_total = X_total + X_band
        if not np.all(np.isfinite(X_total)):
            raise OverflowError("Sylvester solution exceeds finite binary64 range.")
    return X_total


def verify_bartels_stewart_and_lyapunov(n: int = 12, seed: int = 11) -> dict[str, float]:
    """Verify Bartels-Stewart Sylvester & continuous Lyapunov A X + X A^T + Q = 0 against SciPy
    and confirm positive definiteness of X when A is Hurwitz and Q > 0.
    """
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    # Shift to strictly Hurwitz: Re(lambda_i) < -1.0
    max_re = float(np.max(np.real(np.linalg.eigvals(M))))
    A = M - (max_re + 1.5) * np.eye(n)
    G = rng.standard_normal((n, n))
    Q = G @ G.T + 0.5 * np.eye(n)

    X_bs = bartels_stewart_sylvester(A, A.T, -Q)
    X_ref = sla.solve_continuous_lyapunov(A, -Q)
    res_bs = float(np.linalg.norm(A @ X_bs + X_bs @ A.T + Q, 2) / np.linalg.norm(Q, 2))
    diff_ref = float(np.linalg.norm(X_bs - X_ref, 2) / np.linalg.norm(X_ref, 2))
    min_eig_X = float(np.min(np.linalg.eigvalsh(0.5 * (X_bs + X_bs.T))))
    return {
        "n": float(n),
        "res_bs": res_bs,
        "diff_scipy": diff_ref,
        "min_eig_X": min_eig_X,
    }


def diffusion_sde_lyapunov_covariance_study() -> dict[str, object]:
    """Simulate a 4D linear Ornstein-Uhlenbeck / score-based diffusion SDE
        dX_t = A X_t dt + B dW_t
    whose exact covariance evolves via the differential Lyapunov equation
        dSigma/dt = A Sigma + Sigma A^T + Q  (Q = B B^T),
    converging exponentially to the steady-state Lyapunov solution Sigma_inf.
    """
    A = np.array(
        [
            [-0.8, 1.2, 0.0, 0.0],
            [-1.2, -0.8, 0.5, 0.0],
            [0.0, 0.0, -1.4, 0.9],
            [0.0, 0.0, -0.9, -1.4],
        ]
    )
    B = np.array([[0.9, 0.2], [0.0, 0.8], [0.3, 0.5], [0.1, 0.7]])
    Q = B @ B.T
    Sigma_inf = sla.solve_continuous_lyapunov(A, -Q)

    # Exact closed-form covariance evolution: Sigma(t) = Sigma_inf + e^{At} (Sigma_0 - Sigma_inf) e^{A^T t}
    Sigma_0 = 2.5 * np.eye(4)
    ts = np.linspace(0.0, 6.0, 121)
    dists: list[float] = []
    traces: list[float] = []
    for t in ts:
        E = sla.expm(A * t)
        Sig_t = Sigma_inf + E @ (Sigma_0 - Sigma_inf) @ E.T
        dists.append(float(np.linalg.norm(Sig_t - Sigma_inf, "fro")))
        traces.append(float(np.trace(Sig_t)))

    # Monte Carlo cross-check at T = 6.0 with 8000 Euler-Maruyama trajectories
    rng = np.random.default_rng(7)
    n_paths = 8000
    dt = 0.02
    n_steps = int(6.0 / dt)
    X = rng.standard_normal((n_paths, 4)) * np.sqrt(2.5)
    sqrt_dt = np.sqrt(dt)
    for _ in range(n_steps):
        dW = rng.standard_normal((n_paths, 2)) * sqrt_dt
        X = X + dt * (X @ A.T) + dW @ B.T
    Sigma_mc = (X.T @ X) / n_paths
    mc_rel_err = float(np.linalg.norm(Sigma_mc - Sigma_inf, "fro") / np.linalg.norm(Sigma_inf, "fro"))

    return {
        "ts": ts,
        "dists": dists,
        "traces": traces,
        "trace_inf": float(np.trace(Sigma_inf)),
        "final_dist": dists[-1],
        "mc_rel_err": mc_rel_err,
    }


def lqr_riccati_and_balanced_truncation_study() -> dict[str, object]:
    """Verify (1) Continuous Algebraic Riccati Equation (CARE) for LQR stabilization of an
    unstable double-integrator + oscillator and (2) Balanced Truncation of an 8-state SSM
    using controllability & observability Lyapunov Gramians W_c, W_o.
    """
    # 1) Unstable 4-state plant stabilized via LQR CARE: A^T P + P A - P B R^{-1} B^T P + Q = 0
    A_p = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.0, -0.3, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [-0.3, 0.0, 0.2, 0.0],
        ]
    )
    B_p = np.array([[0.0], [1.0], [0.0], [0.5]])
    Q_p = np.diag([2.0, 0.5, 2.0, 0.5])
    R_p = np.array([[1.0]])

    open_loop_max_re = float(np.max(np.real(np.linalg.eigvals(A_p))))
    P = sla.solve_continuous_are(A_p, B_p, Q_p, R_p)
    K_lqr = sla.solve(R_p, B_p.T @ P)
    A_cl = A_p - B_p @ K_lqr
    closed_loop_max_re = float(np.max(np.real(np.linalg.eigvals(A_cl))))
    care_res = float(
        np.linalg.norm(A_p.T @ P + P @ A_p - P @ B_p @ K_lqr + Q_p, 2) / max(np.linalg.norm(P, 2), 1.0)
    )

    # 2) Balanced Truncation of an 8-state Hurwitz SSM via Lyapunov Gramians
    n_ssm = 8
    lam = -np.geomspace(0.25, 18.0, n_ssm)
    A_s = np.diag(lam)
    B_s = np.ones((n_ssm, 1))
    C_s = (1.0 / np.arange(1, n_ssm + 1, dtype=float))[None, :]

    Wc = sla.solve_continuous_lyapunov(A_s, -(B_s @ B_s.T))
    Wo = sla.solve_continuous_lyapunov(A_s.T, -(C_s.T @ C_s))
    # Hankel singular values = sqrt(eig(Wc Wo))
    Lc = np.linalg.cholesky(Wc)
    Lo = np.linalg.cholesky(Wo)
    U_b, hsv, Vt_b = np.linalg.svd(Lo.T @ Lc)

    # Glover H-infinity truncation error bound for keeping r states: <= 2 * sum_{i>r} hsv_i
    trunc_rows: list[dict[str, float]] = []
    # Exact balanced transformation T = Lc @ Vt_b.T @ diag(hsv^{-1/2})
    inv_sqrt_s = 1.0 / np.sqrt(hsv)
    T = Lc @ Vt_b.T @ np.diag(inv_sqrt_s)
    T_inv = np.diag(inv_sqrt_s) @ U_b.T @ Lo.T
    A_bal = T_inv @ A_s @ T
    B_bal = T_inv @ B_s
    C_bal = C_s @ T

    # Include DC (omega = 0), where positive-residue relaxation SSMs attain their true H_inf peak,
    # alongside the 200-point logarithmic grid on [1e-2, 1e2].
    freqs = np.concatenate(([0.0], np.geomspace(1e-2, 1e2, 200)))
    G_full_c = np.array([(C_s @ sla.solve(1j * w * np.eye(n_ssm) - A_s, B_s))[0, 0] for w in freqs])
    for r in [1, 2, 3, 4, 5, 6]:
        Ar, Br, Cr = A_bal[:r, :r], B_bal[:r, :], C_bal[:, :r]
        G_r = np.array([(Cr @ sla.solve(1j * w * np.eye(r) - Ar, Br))[0, 0] for w in freqs])
        hinf_err = float(np.max(np.abs(G_full_c - G_r)))
        glover_bound = 2.0 * float(np.sum(hsv[r:]))
        trunc_rows.append(
            {
                "r": float(r),
                "hinf_err": hinf_err,
                "glover_bound": glover_bound,
                "bound_holds": float(hinf_err <= glover_bound * (1.0 + 1e-9)),
            }
        )

    return {
        "open_loop_max_re": open_loop_max_re,
        "closed_loop_max_re": closed_loop_max_re,
        "care_res": care_res,
        "hsv": [float(x) for x in hsv],
        "trunc_rows": trunc_rows,
    }


if __name__ == "__main__":
    print("=== Lab 10: Sylvester, Lyapunov, Diffusion SDEs & LQR/Balanced Truncation ===")
    print("Symbolic Sylvester:", verify_sylvester_kronecker_symbolic())
    print("Bartels-Stewart & Lyapunov:", verify_bartels_stewart_and_lyapunov())
    diff = diffusion_sde_lyapunov_covariance_study()
    print(f"Diffusion SDE: final_dist={diff['final_dist']:.2e}, trace_inf={diff['trace_inf']:.4f}, mc_rel_err={diff['mc_rel_err']:.4f}")
    lqr = lqr_riccati_and_balanced_truncation_study()
    print(f"LQR CARE: open={lqr['open_loop_max_re']:+.3f} -> closed={lqr['closed_loop_max_re']:+.3f}, res={lqr['care_res']:.2e}")
    for row in lqr["trunc_rows"]:
        print(f"BalTrunc r={int(row['r'])} | Sampled max (incl. DC)={row['hinf_err']:.2e} <= bound={row['glover_bound']:.2e}")
