"""Lab 11: Skew-Symmetric & Symplectic Matrices, Cayley Orthogonal Layers & Symplectic HMC.

Companion executable laboratory for Chapter 11 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import sympy as sp


def verify_cayley_and_symplectic_symbolic() -> dict[str, object]:
    """Symbolically verify (1) Cayley transform Q = (I - S)(I + S)^{-1} maps skew-symmetric S
    to SO(3) (Q^T Q = I, det Q = +1) and (2) Störmer-Verlet leapfrog step preserves the
    canonical symplectic 2-form J = [[0, I], [-I, 0]].
    """
    a, b, c = sp.symbols("a b c", real=True)
    S = sp.Matrix([[0, -a, b], [a, 0, -c], [-b, c, 0]])
    I3 = sp.eye(3)
    Q = (I3 - S) * (I3 + S).inv()
    orth_ok = sp.simplify(Q.T * Q - I3) == sp.zeros(3)
    det_ok = sp.simplify(Q.det() - 1) == 0

    # Symplectic verification of 1-step leapfrog Jacobian for harmonic oscillator H = 0.5(p^2 + w^2 q^2)
    h, w = sp.symbols("h w", real=True, positive=True)
    J2 = sp.Matrix([[0, 1], [-1, 0]])
    # Kick(h/2) -> Drift(h) -> Kick(h/2)
    K_half = sp.Matrix([[1, 0], [-sp.Rational(1, 2) * h * w**2, 1]])
    D_full = sp.Matrix([[1, h], [0, 1]])
    M_leap = sp.simplify(K_half * D_full * K_half)
    symp_ok = sp.simplify(M_leap.T * J2 * M_leap - J2) == sp.zeros(2)
    det_symp_ok = sp.simplify(M_leap.det() - 1) == 0

    return {
        "cayley_orth_ok": bool(orth_ok),
        "cayley_det_plus_one": bool(det_ok),
        "leapfrog_symplectic_ok": bool(symp_ok),
        "leapfrog_area_preserving": bool(det_symp_ok),
    }


def cayley_orthogonal_layer_and_rnn_study(d: int = 32, depth: int = 100, seed: int = 5) -> dict[str, object]:
    """Compare Cayley-parameterized orthogonal layers Q = (I - S)(I + S)^{-1} (a sufficient
    norm-preserving 1-Lipschitz choice with ||Q||_2 = 1, det Q = +1) against an unconstrained
    non-normal transition matrix across 100 linear recurrent steps.

    Also verifies exact Cayley conditioning cond_2(I + S) = sqrt((1 + sigma_max(S)^2)/(1 + sigma_min(S)^2))
    on both the d x d layer and extreme 2D nonsingular (cond=1) vs 3D singular skew examples.
    """
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d)) * 0.4
    S = 0.5 * (A - A.T)  # skew-symmetric: S^T = -S
    I_d = np.eye(d)
    Q_cay = sla.solve(I_d + S, I_d - S)
    Q_exp = sla.expm(S)

    orth_err_cay = float(np.linalg.norm(Q_cay.T @ Q_cay - I_d, 2))
    det_cay = float(np.linalg.det(Q_cay))
    orth_err_exp = float(np.linalg.norm(Q_exp.T @ Q_exp - I_d, 2))

    # Exact condition number formula: cond_2(I + S) = sqrt((1 + sigma_max(S)^2)/(1 + sigma_min(S)^2))
    sv_S = np.linalg.svd(S, compute_uv=False)
    cond_IpS_formula = float(np.sqrt((1.0 + sv_S[0] ** 2) / (1.0 + sv_S[-1] ** 2)))
    cond_IpS_numeric = float(np.linalg.cond(I_d + S))

    # Extreme t = 1e12 conditioning checks contrasting nonsingular 2D planar skew vs 3D null-augmented:
    # Planar: sigma_max = sigma_min = t => cond_2(I_2 + S_planar) = 1.
    # Null-augmented: sigma_max = t, sigma_min = 0 => cond_2(I_3 + S_null_aug) = sqrt(1 + t^2).
    t_ext = 1e12
    S_planar = np.array([[0.0, -t_ext], [t_ext, 0.0]])
    S_null_aug = np.array([[0.0, -t_ext, 0.0], [t_ext, 0.0, 0.0], [0.0, 0.0, 0.0]])
    sv_planar = np.linalg.svd(S_planar, compute_uv=False)
    sv_null_aug = np.linalg.svd(S_null_aug, compute_uv=False)
    cond_planar_formula = float(np.sqrt((1.0 + sv_planar[0] ** 2) / (1.0 + sv_planar[-1] ** 2)))
    cond_planar_numeric = float(np.linalg.cond(np.eye(2) + S_planar))
    cond_null_aug_formula = float(np.sqrt((1.0 + sv_null_aug[0] ** 2) / (1.0 + sv_null_aug[-1] ** 2)))
    cond_null_aug_numeric = float(np.linalg.cond(np.eye(3) + S_null_aug))

    # Propagate unit gradient vector backwards through 100 linear recurrent steps
    # (nonlinear recurrent Jacobians also include diagonal activation derivatives).
    # Compare Cayley orthogonal linear recurrence vs non-normal recurrence with rho = 0.96.
    W_nonnorm = np.triu(rng.standard_normal((d, d)) * 0.25, k=1)
    np.fill_diagonal(W_nonnorm, 0.96)
    g0 = rng.standard_normal(d)
    g0 /= np.linalg.norm(g0)

    g_cay = g0.copy()
    g_nn = g0.copy()
    norms_cay = [1.0]
    norms_nn = [1.0]
    for _ in range(depth):
        g_cay = Q_cay.T @ g_cay
        g_nn = W_nonnorm.T @ g_nn
        norms_cay.append(float(np.linalg.norm(g_cay)))
        norms_nn.append(float(np.linalg.norm(g_nn)))

    return {
        "d": d,
        "orth_err_cay": orth_err_cay,
        "det_cay": det_cay,
        "orth_err_exp": orth_err_exp,
        "cond_IpS_formula": cond_IpS_formula,
        "cond_IpS_numeric": cond_IpS_numeric,
        "cond_planar_t1e12_formula": cond_planar_formula,
        "cond_planar_t1e12_numeric": cond_planar_numeric,
        "cond_null_aug_t1e12_formula": cond_null_aug_formula,
        "cond_null_aug_t1e12_numeric": cond_null_aug_numeric,
        "norms_cay": norms_cay,
        "norms_nonnorm": norms_nn,
        "cay_final_err": abs(norms_cay[-1] - 1.0),
        "nonnorm_peak": max(norms_nn),
    }


def symplectic_hmc_vs_euler_study(h: float = 0.08, n_steps: int = 220) -> dict[str, object]:
    """Compare Explicit Euler, Symplectic Leapfrog (Störmer-Verlet, HMC core), and RK4
    on an anharmonic Hamiltonian H(q, p) = 0.5 p^2 + 0.5 q^2 + 0.08 q^4.
    """
    def hamiltonian(q: float, p: float) -> float:
        return 0.5 * p * p + 0.5 * q * q + 0.08 * (q**4)

    def dU_dq(q: float) -> float:
        return q + 0.32 * (q**3)

    q0, p0 = 1.2, 0.0
    H0 = hamiltonian(q0, p0)

    # 1) Explicit Euler (non-symplectic: energy explodes!)
    qe, pe = q0, p0
    H_euler = [H0]
    traj_euler = [(qe, pe)]
    for _ in range(n_steps):
        qe_new = qe + h * pe
        pe_new = pe - h * dU_dq(qe)
        qe, pe = qe_new, pe_new
        H_euler.append(hamiltonian(qe, pe))
        traj_euler.append((qe, pe))

    # 2) Störmer-Verlet Leapfrog (symplectic, time-reversible, 2nd-order: bounded shadow Hamiltonian!)
    ql, pl = q0, p0
    H_leap = [H0]
    traj_leap = [(ql, pl)]
    for _ in range(n_steps):
        p_half = pl - 0.5 * h * dU_dq(ql)
        ql = ql + h * p_half
        pl = p_half - 0.5 * h * dU_dq(ql)
        H_leap.append(hamiltonian(ql, pl))
        traj_leap.append((ql, pl))

    # 3) Standard RK4 (4th-order, non-symplectic: slow secular drift over long horizon)
    qr, pr = q0, p0
    H_rk4 = [H0]
    for _ in range(n_steps):
        def f(q: float, p: float) -> tuple[float, float]:
            return p, -dU_dq(q)

        k1q, k1p = f(qr, pr)
        k2q, k2p = f(qr + 0.5 * h * k1q, pr + 0.5 * h * k1p)
        k3q, k3p = f(qr + 0.5 * h * k2q, pr + 0.5 * h * k2p)
        k4q, k4p = f(qr + h * k3q, pr + h * k3p)
        qr += (h / 6.0) * (k1q + 2 * k2q + 2 * k3q + k4q)
        pr += (h / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
        H_rk4.append(hamiltonian(qr, pr))

    # Leapfrog is volume-preserving and time-reversible, so min(1, exp(-dH)) is a valid HMC
    # Metropolis acceptance probability. Explicit Euler is neither volume-preserving nor
    # reversible and lacks Jacobian correction, so exp(-max(0, dH)) is only a Metropolis
    # energy factor, not a valid HMC acceptance probability.
    dH_euler_max = float(np.max(np.abs(np.array(H_euler) - H0)))
    dH_leap_max = float(np.max(np.abs(np.array(H_leap) - H0)))
    hmc_accept_leap = float(np.min(np.exp(-np.maximum(0.0, np.array(H_leap) - H0))))
    euler_energy_factor_end = float(np.exp(-max(0.0, H_euler[-1] - H0)))

    return {
        "h": h,
        "n_steps": n_steps,
        "H0": H0,
        "H_euler": H_euler,
        "H_leap": H_leap,
        "H_rk4": H_rk4,
        "traj_euler": traj_euler,
        "traj_leap": traj_leap,
        "dH_euler_max": dH_euler_max,
        "dH_leap_max": dH_leap_max,
        "hmc_accept_leap_min": hmc_accept_leap,
        "euler_energy_factor_end": euler_energy_factor_end,
    }


def verify_lorentz_hyperboloid_and_projective_epipolar() -> dict[str, float]:
    """Verify Lorentz O(n,1) hyperboloid isometry & projective 3D camera epipolar constraint."""
    # 1. Minkowski metric J = diag(-1, 1, 1, 1) on R^{3,1} and Lorentz boost of rapidity phi=0.8
    J = np.diag([-1.0, 1.0, 1.0, 1.0])
    phi = 0.8
    L_boost = np.array(
        [
            [np.cosh(phi), np.sinh(phi), 0.0, 0.0],
            [np.sinh(phi), np.cosh(phi), 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    lorentz_group_err = float(np.linalg.norm(L_boost.T @ J @ L_boost - J))
    # Two points on hyperboloid H^3: x_0 = sqrt(1 + ||x_s||^2)
    u_s = np.array([0.6, -0.4, 0.2])
    v_s = np.array([-0.5, 0.8, 0.3])
    u = np.concatenate([[np.sqrt(1.0 + np.dot(u_s, u_s))], u_s])
    v = np.concatenate([[np.sqrt(1.0 + np.dot(v_s, v_s))], v_s])
    d_before = float(np.arccosh(max(1.0, -float(u @ J @ v))))
    u_b, v_b = L_boost @ u, L_boost @ v
    d_after = float(np.arccosh(max(1.0, -float(u_b @ J @ v_b))))
    hyperbolic_isom_err = float(abs(d_before - d_after))

    # 2. Projective camera P = K [R | t] and rank-2 Essential matrix E = [t]_x R
    rng = np.random.default_rng(1111)
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R_cam = Q if np.linalg.det(Q) > 0 else -Q
    t_cam = np.array([0.4, -0.2, 0.1])
    t_hat = np.array(
        [[0.0, -t_cam[2], t_cam[1]], [t_cam[2], 0.0, -t_cam[0]], [-t_cam[1], t_cam[0], 0.0]]
    )
    E = t_hat @ R_cam
    s_E = np.linalg.svd(E, compute_uv=False)
    # Essential matrix singular values satisfy sigma_1 == sigma_2 > 0, sigma_3 == 0
    ess_sv_eq_err = float(abs(s_E[0] - s_E[1]))
    ess_sv_zero = float(s_E[2])
    # Verify epipolar equation x2_norm^T E x1_norm = 0 for a 3D world point X
    X_w = np.array([1.2, -0.7, 5.0])
    x1_h = K @ X_w
    x2_h = K @ (R_cam @ X_w + t_cam)
    x1_n = np.linalg.solve(K, x1_h)
    x2_n = np.linalg.solve(K, x2_h)
    epipolar_err = float(abs(x2_n @ E @ x1_n))
    return {
        "lorentz_group_err": lorentz_group_err,
        "hyperbolic_dist": d_before,
        "hyperbolic_isom_err": hyperbolic_isom_err,
        "essential_sv_eq_err": ess_sv_eq_err,
        "essential_sv3": ess_sv_zero,
        "epipolar_err": epipolar_err,
    }


if __name__ == "__main__":
    print("=== Lab 11: Skew-Symmetric, Symplectic, Cayley Layers & HMC ===")
    print("Symbolic Cayley & Symplectic:", verify_cayley_and_symplectic_symbolic())
    cay = cayley_orthogonal_layer_and_rnn_study()
    print(f"Cayley RNN: orth_err={cay['orth_err_cay']:.2e}, det={cay['det_cay']:.6f}, final_err={cay['cay_final_err']:.2e}, nonnorm_peak={cay['nonnorm_peak']:.2f}")
    hmc = symplectic_hmc_vs_euler_study()
    print(
        f"HMC Leapfrog max |dH|={hmc['dH_leap_max']:.4e} "
        f"(min HMC accept={hmc['hmc_accept_leap_min']:.4f}) vs "
        f"Euler max |dH|={hmc['dH_euler_max']:.2e} "
        f"(Metropolis energy factor={hmc['euler_energy_factor_end']:.2e}, not a valid HMC accept prob)"
    )
    print("Lorentz Hyperboloid & Projective Epipolar:", verify_lorentz_hyperboloid_and_projective_epipolar())
