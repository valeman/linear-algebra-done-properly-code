"""Module 23 (Chapter 10): Ornstein-Uhlenbeck Diffusion Covariance & Differential Lyapunov SDE.

Companion executable module for Chapter 10 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Verifies exact forward covariance evolution of the multivariate Ornstein-Uhlenbeck
SDE dX_t = A X_t dt + G dW_t solving dSigma/dt = A Sigma + Sigma A^T + G G^T,
comparing the analytic Lyapunov flow, block-exponential exact discretization,
and RK4 integration.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def exact_discrete_ou(A: np.ndarray, Q: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact transition Phi = exp(dt A) and noise covariance Q_d = int_0^dt exp(sA) Q exp(sA^T) ds."""
    n = A.shape[0]
    block = np.block([[-A, Q], [np.zeros((n, n)), A.T]])
    M = sla.expm(dt * block)
    Phi = M[n:, n:].T
    Q_d = Phi @ M[:n, n:]
    Q_d = 0.5 * (Q_d + Q_d.T)
    return Phi, Q_d


def rk4_lyapunov_step(A: np.ndarray, Q: np.ndarray, S: np.ndarray, dt: float) -> np.ndarray:
    """Single fourth-order Runge-Kutta step for dS/dt = A S + S A^T + Q."""
    def rhs(X: np.ndarray) -> np.ndarray:
        return A @ X + X @ A.T + Q

    k1 = rhs(S)
    k2 = rhs(S + 0.5 * dt * k1)
    k3 = rhs(S + 0.5 * dt * k2)
    k4 = rhs(S + dt * k3)
    S_next = S + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return 0.5 * (S_next + S_next.T)


def main() -> None:
    rng = np.random.default_rng(42)
    n = 5

    # Construct strictly Hurwitz drift A (mean-reverting with rotational coupling)
    B = rng.standard_normal((n, n))
    S_skew = 0.5 * (B - B.T)
    A = -0.8 * np.eye(n) - 0.15 * (B @ B.T) / n + 0.7 * S_skew
    assert float(np.max(np.linalg.eigvals(A).real)) < -0.5

    G = rng.standard_normal((n, n)) * 0.6 + 0.3 * np.eye(n)
    Q = G @ G.T

    # Stationary covariance solving A Sigma_inf + Sigma_inf A^T + Q = 0
    Sigma_inf = sla.solve_continuous_lyapunov(A, -Q)
    lyap_res = float(np.linalg.norm(A @ Sigma_inf + Sigma_inf @ A.T + Q, ord="fro"))
    assert lyap_res < 1e-13
    assert float(np.min(sla.eigvalsh(Sigma_inf))) > 0.0

    # Initial SPD covariance Sigma_0
    L0 = rng.standard_normal((n, n))
    Sigma_0 = (L0 @ L0.T) / n + 1.5 * np.eye(n)

    dt = 0.02
    steps = 100  # T = 2.0
    T = steps * dt

    Phi, Q_d = exact_discrete_ou(A, Q, dt)
    assert float(np.min(sla.eigvalsh(Q_d))) > 0.0

    S_disc = Sigma_0.copy()
    S_rk4 = Sigma_0.copy()
    max_disc_err = 0.0
    max_rk4_err = 0.0
    min_eig_all = float(np.min(sla.eigvalsh(Sigma_0)))

    for k in range(1, steps + 1):
        t = k * dt
        E_t = sla.expm(t * A)
        S_exact = Sigma_inf + E_t @ (Sigma_0 - Sigma_inf) @ E_t.T

        S_disc = Phi @ S_disc @ Phi.T + Q_d
        S_rk4 = rk4_lyapunov_step(A, Q, S_rk4, dt)

        max_disc_err = max(max_disc_err, float(np.linalg.norm(S_disc - S_exact, ord="fro")))
        max_rk4_err = max(max_rk4_err, float(np.linalg.norm(S_rk4 - S_exact, ord="fro")))
        min_eig_all = min(min_eig_all, float(np.min(sla.eigvalsh(0.5 * (S_exact + S_exact.T)))))

    assert max_disc_err < 1e-12, f"Block-exponential discretization error too high: {max_disc_err}"
    assert max_rk4_err < 1e-7, f"RK4 trajectory error too high: {max_rk4_err}"
    assert min_eig_all > 0.0, f"Covariance lost positive definiteness: {min_eig_all}"

    # Long-horizon convergence to stationary covariance Sigma_inf
    E_long = sla.expm(25.0 * A)
    S_long = Sigma_inf + E_long @ (Sigma_0 - Sigma_inf) @ E_long.T
    stat_gap = float(np.linalg.norm(S_long - Sigma_inf, ord="fro"))
    assert stat_gap < 1e-8, f"Did not converge to stationary covariance: {stat_gap}"

    # Fast Monte Carlo cross-check at T = 2.0 using exact one-step transition
    Phi_T, Q_T = exact_discrete_ou(A, Q, T)
    n_samples = 6000
    X0 = rng.standard_normal((n_samples, n)) @ sla.cholesky(Sigma_0, lower=False)
    Z = rng.standard_normal((n_samples, n)) @ sla.cholesky(Q_T, lower=False)
    XT = X0 @ Phi_T.T + Z
    S_mc = np.cov(XT, rowvar=False)
    E_T = sla.expm(T * A)
    S_T_exact = Sigma_inf + E_T @ (Sigma_0 - Sigma_inf) @ E_T.T
    mc_rel_err = float(np.linalg.norm(S_mc - S_T_exact, ord="fro") / np.linalg.norm(S_T_exact, ord="fro"))
    assert mc_rel_err < 0.08, f"Monte Carlo covariance deviated from exact Lyapunov flow: {mc_rel_err}"

    print(f"[m23] OU Diff-Lyapunov (T={T:.1f}): exact_disc_err={max_disc_err:.2e}, rk4_err={max_rk4_err:.2e}")
    print(f"[m23] Stationary gap (t=25)={stat_gap:.2e}, min_eig={min_eig_all:.4f}, MC_rel_err={mc_rel_err:.4f}")
    print("[m23] PASS: OU differential Lyapunov flow, block-expm discretization, and stationarity verified.")


if __name__ == "__main__":
    main()
