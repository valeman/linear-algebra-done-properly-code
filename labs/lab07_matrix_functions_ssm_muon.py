"""Lab 07: Matrix Functions f(A), Lagrange-Sylvester e^{At}, S4/Mamba SSMs & Muon/Shampoo Roots.

Companion executable laboratory for Chapter 7 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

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


def newton_schulz_polar_and_inv_sqrt(n: int = 16, n_iter: int = 15, seed: int = 33) -> dict[str, object]:
    """Verify SVD-free matrix-multiply-only Newton-Schulz iterations for Muon polar & Shampoo A^{-1/2}.

    1. Polar orthogonalization (Muon optimizer core): X_{k+1} = 0.5 X_k (3 I - X_k^T X_k)
       initialized strictly SVD-free via X_0 = G / ||G||_F (so ||X_0||_2 <= 1 < sqrt(3)),
       converges quadratically to the nearest orthogonal matrix U V^T.
    2. Coupled Newton-Schulz for symmetric PD inverse square root (Shampoo optimizer core):
       Y_0 = A / ||A||_F, Z_0 = I, T_k = 0.5 (3 I - Z_k Y_k), Y_{k+1} = Y_k T_k, Z_{k+1} = T_k Z_k
       converges quadratically to Z_k / sqrt(||A||_F) -> A^{-1/2} (zero SVD/eigh calls).
    """
    rng = np.random.default_rng(seed)
    U_g, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V_g, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sig_g = np.geomspace(1.0, 0.2, n)
    G = (U_g * sig_g) @ V_g.T
    U_polar_exact = U_g @ V_g.T

    # Strictly SVD-free O(n^2) Frobenius scaling: ||X_0||_2 <= ||X_0||_F = 1 < sqrt(3)
    # Record k = 0 (initial state), then append after each update (k = 1, ..., n_iter).
    X = G / np.linalg.norm(G, "fro")
    I_n = np.eye(n)
    polar_orth_errs: list[float] = [float(np.linalg.norm(X.T @ X - I_n, 2))]
    polar_exact_errs: list[float] = [float(np.linalg.norm(X - U_polar_exact, 2))]
    for _ in range(n_iter):
        X = 0.5 * X @ (3.0 * I_n - X.T @ X)
        polar_orth_errs.append(float(np.linalg.norm(X.T @ X - I_n, 2)))
        polar_exact_errs.append(float(np.linalg.norm(X - U_polar_exact, 2)))

    # Coupled Newton-Schulz for SPD matrix inverse square root A^{-1/2} (strictly SVD-free)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs = np.geomspace(1.0, 0.15, n)
    A = (Q * eigs) @ Q.T
    A_inv_sqrt_exact = (Q * (1.0 / np.sqrt(eigs))) @ Q.T

    # O(n^2) Frobenius scaling guarantees spectrum of A / scale lies strictly in (0, 1] < 2
    scale = float(np.linalg.norm(A, "fro"))
    Y = A / scale
    Z = I_n.copy()
    inv_sqrt_errs: list[float] = [
        float(np.linalg.norm(Z / np.sqrt(scale) - A_inv_sqrt_exact, 2) / np.linalg.norm(A_inv_sqrt_exact, 2))
    ]
    for _ in range(n_iter):
        T = 0.5 * (3.0 * I_n - Z @ Y)
        Y = Y @ T
        Z = T @ Z
        Z_unscaled = Z / np.sqrt(scale)
        inv_sqrt_errs.append(
            float(np.linalg.norm(Z_unscaled - A_inv_sqrt_exact, 2) / np.linalg.norm(A_inv_sqrt_exact, 2))
        )

    return {
        "polar_orth_errs": polar_orth_errs,
        "polar_exact_errs": polar_exact_errs,
        "inv_sqrt_errs": inv_sqrt_errs,
        "final_polar_orth_err": polar_orth_errs[-1],
        "final_polar_exact_err": polar_exact_errs[-1],
        "final_inv_sqrt_err": inv_sqrt_errs[-1],
    }


def quintic_muon_and_higham_instability_demo(seed: int = 31) -> dict[str, object]:
    """Verify (1) 5-step quintic Muon polynomial (a=3.4445, b=-4.7750, c=2.0315)
    lifting small singular values into [0.68, 1.25] and (2) Higham's conditional
    instability warning for coupled Newton-Schulz on ill-conditioned SPD matrices.
    """
    # 1) 5-step tuned quintic odd polynomial on [0.02, 1.0]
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
        scale = float(np.linalg.norm(A, "fro"))
        Y = A / scale
        Z = np.eye(n)
        for _ in range(35):
            T = 0.5 * (3.0 * np.eye(n) - Z @ Y)
            Y = Y @ T
            Z = T @ Z
        Z_out = Z / np.sqrt(scale)
        errs_by_cond[label] = float(np.linalg.norm(Z_out - A_ref, 2) / np.linalg.norm(A_ref, 2))

    return {
        "quintic_5step_min": float(np.min(s_quintic)),
        "quintic_5step_max": float(np.max(s_quintic)),
        "cubic_5step_min": float(np.min(s_cubic)),
        "coupled_ns_well_err": errs_by_cond["well_k10"],
        "coupled_ns_ill_err": errs_by_cond["ill_k1e6"],
    }


def shampoo_inv_fourth_root_and_rect_muon(seed: int = 37) -> dict[str, float]:
    """Verify (1) exact two-pass coupled Newton-Schulz for Shampoo A^{-1/4} using
    Y_k * sqrt(s) -> (A^{-1/2})^{+1/2} = A^{-1/4} (never Z_k / sqrt(s), which yields A^{+1/4}),
    and (2) rectangular m x n (32 x 16) Muon polar orthogonalization.
    """
    rng = np.random.default_rng(seed)
    n = 12
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs = np.geomspace(1.0, 0.1, n)
    A = (Q * eigs) @ Q.T
    A_m14_exact = (Q * (eigs ** (-0.25))) @ Q.T

    def coupled_ns(M: np.ndarray, steps: int = 18) -> tuple[np.ndarray, np.ndarray]:
        s = float(np.linalg.norm(M, "fro"))
        Y, Z = M / s, np.eye(M.shape[0])
        for _ in range(steps):
            T = 0.5 * (3.0 * np.eye(M.shape[0]) - Z @ Y)
            Y = Y @ T
            Z = T @ Z
        return Y * np.sqrt(s), Z / np.sqrt(s)  # (M^{+1/2}, M^{-1/2})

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
    X = G / np.linalg.norm(G, "fro")
    I16 = np.eye(16)
    for _ in range(18):
        X = 0.5 * X @ (3.0 * I16 - X.T @ X)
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
