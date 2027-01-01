"""Module 25 (Chapter 11): Symplectic Leapfrog Integrator vs. Explicit Euler in HMC.

Companion executable module for Chapter 11 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Verifies that the Stormer-Verlet leapfrog integrator preserves the canonical
symplectic 2-form (M^T J M = J, det M = +1), time-reversibility, and bounded
shadow Hamiltonian error, whereas Explicit Euler expands phase-space volume
and blows up exponentially.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def hamiltonian_nonlinear(q: np.ndarray, p: np.ndarray, K: np.ndarray, alpha: float) -> float:
    """Separable Hamiltonian H(q, p) = 0.5 q^T K q + (alpha/4) sum(q_i^4) + 0.5 ||p||^2."""
    return 0.5 * float(q @ (K @ q)) + 0.25 * alpha * float(np.sum(q**4)) + 0.5 * float(p @ p)


def grad_potential(q: np.ndarray, K: np.ndarray, alpha: float) -> np.ndarray:
    """Gradient of U(q) = 0.5 q^T K q + (alpha/4) sum(q_i^4)."""
    return K @ q + alpha * (q**3)


def leapfrog_integrate(
    q0: np.ndarray, p0: np.ndarray, K: np.ndarray, alpha: float, h: float, steps: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Stormer-Verlet leapfrog and record Hamiltonian energy trajectory."""
    q = q0.copy()
    p = p0.copy()
    energies = np.empty(steps + 1)
    energies[0] = hamiltonian_nonlinear(q, p, K, alpha)
    for k in range(1, steps + 1):
        p = p - 0.5 * h * grad_potential(q, K, alpha)
        q = q + h * p
        p = p - 0.5 * h * grad_potential(q, K, alpha)
        energies[k] = hamiltonian_nonlinear(q, p, K, alpha)
    return q, p, energies


def explicit_euler_integrate(
    q0: np.ndarray, p0: np.ndarray, K: np.ndarray, alpha: float, h: float, steps: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run standard Explicit Euler and record Hamiltonian energy trajectory (capping overflow)."""
    q = q0.copy()
    p = p0.copy()
    energies = np.empty(steps + 1)
    energies[0] = hamiltonian_nonlinear(q, p, K, alpha)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(1, steps + 1):
            q_new = q + h * p
            p_new = p - h * grad_potential(q, K, alpha)
            q, p = q_new, p_new
            e_val = hamiltonian_nonlinear(q, p, K, alpha)
            if not np.isfinite(e_val) or e_val > 1e12:
                energies[k:] = np.inf
                break
            energies[k] = e_val
    return q, p, energies


def main() -> None:
    rng = np.random.default_rng(42)
    d = 4
    A = rng.standard_normal((d, d))
    K = 0.5 * (A @ A.T) / d + np.diag([1.0, 2.0, 3.5, 5.0])
    h = 0.08

    # 1. Exact linear symplectic operator verification (alpha = 0)
    eye = np.eye(d)
    zero = np.zeros((d, d))
    J = np.block([[zero, eye], [-eye, zero]])

    kick = np.block([[eye, zero], [-0.5 * h * K, eye]])
    drift = np.block([[eye, h * eye], [zero, eye]])
    M_lf = kick @ drift @ kick
    M_eu = np.block([[eye, h * eye], [-h * K, eye]])

    symp_err_lf = float(np.linalg.norm(M_lf.T @ J @ M_lf - J, ord="fro"))
    det_lf = float(np.linalg.det(M_lf))
    symp_err_eu = float(np.linalg.norm(M_eu.T @ J @ M_eu - J, ord="fro"))
    det_eu = float(np.linalg.det(M_eu))

    assert symp_err_lf < 1e-14, f"Leapfrog not symplectic: {symp_err_lf}"
    assert abs(det_lf - 1.0) < 1e-13, f"Leapfrog volume not preserved: det={det_lf}"
    assert symp_err_eu > 1e-2, f"Euler should violate symplecticity: {symp_err_eu}"
    assert det_eu > 1.05, f"Euler should expand phase-space volume: det={det_eu}"

    # 2. Long nonlinear HMC trajectory: bounded Delta H vs Explicit Euler blow-up
    q0 = rng.standard_normal(d)
    q0 /= np.linalg.norm(q0)
    p0 = rng.standard_normal(d)
    p0 /= np.linalg.norm(p0)
    alpha = 0.15
    steps = 600

    q_lf, p_lf, H_lf = leapfrog_integrate(q0, p0, K, alpha, h, steps)
    _, _, H_eu = explicit_euler_integrate(q0, p0, K, alpha, h, steps)

    max_dH_lf = float(np.max(np.abs(H_lf - H_lf[0])))
    # Check O(h^2) energy error scaling on half step
    _, _, H_lf_half = leapfrog_integrate(q0, p0, K, alpha, 0.5 * h, 2 * steps)
    max_dH_lf_half = float(np.max(np.abs(H_lf_half - H_lf_half[0])))
    order_ratio = max_dH_lf / max(max_dH_lf_half, 1e-16)

    # Exact time-reversibility check: flip momentum, integrate backward, flip again
    q_rev, p_rev, _ = leapfrog_integrate(q_lf, -p_lf, K, alpha, h, steps)
    p_rev = -p_rev
    rev_err = float(np.linalg.norm(q_rev - q0) + np.linalg.norm(p_rev - p0))

    euler_blew_up = (not np.isfinite(H_eu[-1])) or (H_eu[-1] > 100.0 * H_eu[0])
    assert max_dH_lf < 0.05, f"Leapfrog energy drift too large: {max_dH_lf}"
    assert 3.5 < order_ratio < 4.5, f"Expected O(h^2) ratio ~4, got {order_ratio}"
    assert rev_err < 1e-10, f"Leapfrog time-reversibility failed: {rev_err}"
    assert euler_blew_up, f"Expected Euler blow-up, got H_end/H_0={H_eu[-1]/H_eu[0]}"

    print(f"[m25] Symplectic map: ||M_lf^T J M_lf - J||={symp_err_lf:.2e}, det(M_lf)={det_lf:.12f}, det(M_eu)={det_eu:.4f}")
    print(f"[m25] Nonlinear HMC ({steps} steps): max|dH_lf|={max_dH_lf:.4e} (h/2 ratio={order_ratio:.2f}), rev_err={rev_err:.2e}")
    print(f"[m25] Explicit Euler energy blow-up ratio H(T)/H(0)={H_eu[-1]/H_eu[0]:.2e} -> PASS.")


if __name__ == "__main__":
    main()
