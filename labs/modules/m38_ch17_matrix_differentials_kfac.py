"""Module 38 (Chapter 17): Matrix Differentials & Kronecker-Free K-FAC Preconditioning.

Companion executable module for Chapter 17 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Verifies exact analytic matrix differentials d(A^{-1}) = -A^{-1} dA A^{-1},
d(log det A) = tr(A^{-1} dA), and second differential d^2(-log det A) against
central finite differences, and proves the Kronecker-free K-FAC natural gradient
identity (A kron G) vec(X) = vec(G X A^T) for both undamped and damped updates.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def vec_f(M: np.ndarray) -> np.ndarray:
    """Column-major vectorization vec(M)."""
    return M.reshape(-1, order="F")


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Exact first and second matrix differentials vs. central finite differences
    n = 6
    B = rng.standard_normal((n, n))
    A = (B @ B.T) / n + 2.0 * np.eye(n)
    E = rng.standard_normal((n, n)) * 0.3
    E_sym = 0.5 * (E + E.T)

    A_inv = sla.inv(A)
    h1 = 1e-6

    # d(A^{-1})[E] = -A^{-1} E A^{-1}
    dAinv_exact = -A_inv @ E @ A_inv
    dAinv_fd = (sla.inv(A + h1 * E) - sla.inv(A - h1 * E)) / (2.0 * h1)
    err_inv_diff = float(np.linalg.norm(dAinv_exact - dAinv_fd, ord="fro"))

    # d(log det A)[E] = tr(A^{-1} E)
    dlogdet_exact = float(np.trace(A_inv @ E))
    _, ld_plus = np.linalg.slogdet(A + h1 * E)
    _, ld_minus = np.linalg.slogdet(A - h1 * E)
    dlogdet_fd = float((ld_plus - ld_minus) / (2.0 * h1))
    err_logdet_diff = abs(dlogdet_exact - dlogdet_fd)

    # Second differential of convex barrier phi(A) = -log det A along symmetric E_sym:
    # d^2 phi(A)[E_sym, E_sym] = tr(A^{-1} E_sym A^{-1} E_sym) > 0
    h2 = 1e-4
    _, ld_0 = np.linalg.slogdet(A)
    _, ld_p2 = np.linalg.slogdet(A + h2 * E_sym)
    _, ld_m2 = np.linalg.slogdet(A - h2 * E_sym)
    d2phi_exact = float(np.trace(A_inv @ E_sym @ A_inv @ E_sym))
    d2phi_fd = float((-ld_p2 + 2.0 * ld_0 - ld_m2) / (h2**2))
    err_d2_barrier = abs(d2phi_exact - d2phi_fd)

    assert err_inv_diff < 1e-8, f"d(A^-1) mismatch: {err_inv_diff}"
    assert err_logdet_diff < 1e-8, f"d(log det A) mismatch: {err_logdet_diff}"
    assert d2phi_exact > 0.0 and err_d2_barrier < 1e-4, f"d^2(-log det A) mismatch: {err_d2_barrier}"

    # 2. Kronecker-free K-FAC identity: (A_act kron G_grad) vec(X) = vec(G_grad X A_act^T)
    d_out, d_in = 10, 8
    batch = 32
    acts = rng.standard_normal((batch, d_in))
    grads = rng.standard_normal((batch, d_out))
    A_act = (acts.T @ acts) / batch + 0.5 * np.eye(d_in)
    G_grad = (grads.T @ grads) / batch + 0.5 * np.eye(d_out)
    grad_W = rng.standard_normal((d_out, d_in))

    # Forward Kronecker identity check
    F_explicit = np.kron(A_act, G_grad)
    fwd_vec_err = float(
        np.linalg.norm(F_explicit @ vec_f(grad_W) - vec_f(G_grad @ grad_W @ A_act.T))
    )
    assert fwd_vec_err < 1e-12, f"Kronecker vec identity failed: {fwd_vec_err}"

    # Undamped K-FAC natural gradient: F^{-1} vec(grad_W) = vec(G_grad^{-1} grad_W A_act^{-1})
    nat_explicit = sla.solve(F_explicit, vec_f(grad_W), assume_a="pos").reshape((d_out, d_in), order="F")
    tmp = sla.solve(G_grad, grad_W, assume_a="pos")
    nat_kfac = sla.solve(A_act, tmp.T, assume_a="pos").T
    undamped_err = float(np.linalg.norm(nat_kfac - nat_explicit, ord="fro"))
    assert undamped_err < 1e-12, f"Undamped K-FAC solve mismatch: {undamped_err}"

    # Exact Tikhonov-damped K-FAC via factored eigendecomposition: (A kron G + gamma I)^{-1}
    gamma = 0.25
    lam_A, Q_A = sla.eigh(A_act)
    lam_G, Q_G = sla.eigh(G_grad)
    proj = Q_G.T @ grad_W @ Q_A
    denom = np.outer(lam_G, lam_A) + gamma
    nat_damped_kfac = Q_G @ (proj / denom) @ Q_A.T
    nat_damped_explicit = sla.solve(
        F_explicit + gamma * np.eye(d_out * d_in), vec_f(grad_W), assume_a="pos"
    ).reshape((d_out, d_in), order="F")
    damped_err = float(np.linalg.norm(nat_damped_kfac - nat_damped_explicit, ord="fro"))
    assert damped_err < 1e-12, f"Damped K-FAC eigen-solve mismatch: {damped_err}"

    print(f"[m38] Matrix differentials vs FD: d(A^-1)={err_inv_diff:.2e}, d(logdet)={err_logdet_diff:.2e}, d2(-logdet)={err_d2_barrier:.2e}")
    print(f"[m38] K-FAC ({d_out}x{d_in}): vec_id_err={fwd_vec_err:.2e}, undamped_err={undamped_err:.2e}, damped_err={damped_err:.2e}")
    print("[m38] PASS: Matrix differentials and Kronecker-free K-FAC natural gradient verified.")


if __name__ == "__main__":
    main()
