"""Module 37 (Chapter 16): Stochastic Lanczos Quadrature (SLQ) for Hessian Trace & Log-Det.

Companion executable module for Chapter 16 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Estimates tr(H), log det(H) = tr(log H), and tr(H^{-1}) using exclusively
matrix-vector products via Lanczos tridiagonalization, Gauss quadrature nodes
and weights, and Rademacher stochastic trace probes.
"""
from __future__ import annotations

from typing import Callable
import numpy as np
import scipy.linalg as sla


def lanczos_tridiag(
    matvec: Callable[[np.ndarray], np.ndarray], v0: np.ndarray, m: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run m steps of reorthogonalized Lanczos tridiagonalization on symmetric operator."""
    n = v0.shape[0]
    Q = np.zeros((n, m))
    alphas = np.zeros(m)
    betas = np.zeros(m - 1)

    q = v0 / float(np.linalg.norm(v0))
    Q[:, 0] = q
    beta_prev = 0.0
    q_prev = np.zeros(n)
    beta_end = 0.0

    for j in range(m):
        w = matvec(q) - beta_prev * q_prev
        alpha = float(q @ w)
        alphas[j] = alpha
        w = w - alpha * q

        # Full reorthogonalization keeps Lanczos Krylov basis numerically exact
        if j >= 0:
            coeffs = Q[:, : j + 1].T @ w
            w = w - Q[:, : j + 1] @ coeffs

        beta = float(np.linalg.norm(w))
        if j == m - 1:
            beta_end = beta
            q_next = w / beta if beta > 1e-14 else np.zeros(n)
            break
        if beta < 1e-14:
            # Invariant subspace reached early
            T_sub = np.diag(alphas[: j + 1]) + np.diag(betas[:j], 1) + np.diag(betas[:j], -1)
            return T_sub, Q[:, : j + 1], np.zeros(n), 0.0
        betas[j] = beta
        q_prev = q
        q = w / beta
        Q[:, j + 1] = q
        beta_prev = beta

    T = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
    return T, Q, q_next, beta_end


def lanczos_quadrature(
    matvec: Callable[[np.ndarray], np.ndarray],
    v: np.ndarray,
    m: int,
    f: Callable[[np.ndarray], np.ndarray],
) -> float:
    """Approximate v^T f(H) v via m-point Gauss quadrature from Lanczos tridiagonal matrix."""
    v_norm_sq = float(v @ v)
    T, _, _, _ = lanczos_tridiag(matvec, v, m)
    theta, Y = sla.eigh(T)
    weights = Y[0, :] ** 2
    return v_norm_sq * float(weights @ f(theta))


def main() -> None:
    rng = np.random.default_rng(42)
    n = 100

    # Construct dense SPD Hessian-like operator H with known spectrum in [0.6, 8.0]
    eigs_true = np.geomspace(0.6, 8.0, n)
    Q_orth, _ = np.linalg.qr(rng.standard_normal((n, n)))
    H = (Q_orth * eigs_true[None, :]) @ Q_orth.T
    matvec = lambda v: H @ v  # noqa: E731

    true_trace = float(np.sum(eigs_true))
    true_logdet = float(np.sum(np.log(eigs_true)))
    true_inv_trace = float(np.sum(1.0 / eigs_true))

    # 1. Verify exact Lanczos factorization H Q_m = Q_m T_m + beta_m q_{m+1} e_m^T
    m_check = 18
    u0 = rng.standard_normal(n)
    T_m, Q_m, q_next, beta_end = lanczos_tridiag(matvec, u0, m_check)
    em = np.zeros(m_check)
    em[-1] = 1.0
    lanczos_res = float(
        np.linalg.norm(H @ Q_m - Q_m @ T_m - beta_end * np.outer(q_next, em), ord="fro")
    )
    assert lanczos_res < 1e-12, f"Lanczos three-term matrix identity failed: {lanczos_res}"

    # 2. Deterministic single-vector Gauss-Lanczos quadrature matches exact u0^T log(H) u0
    u_proj = Q_orth.T @ u0
    exact_quad_log = float(np.sum((u_proj**2) * np.log(eigs_true)))
    approx_quad_log = lanczos_quadrature(matvec, u0, m=m_check, f=np.log)
    quad_rel_err = abs(approx_quad_log - exact_quad_log) / abs(exact_quad_log)
    assert quad_rel_err < 1e-8, f"Single-vector Lanczos quadrature inaccurate: {quad_rel_err}"

    # 3. Stochastic Lanczos Quadrature (SLQ) with Rademacher probes (matvec-only)
    n_probes = 96
    m_slq = 14
    est_trace_samples = np.empty(n_probes)
    est_logdet_samples = np.empty(n_probes)
    est_inv_samples = np.empty(n_probes)

    for l in range(n_probes):
        z = rng.choice([-1.0, 1.0], size=n)
        T_l, _, _, _ = lanczos_tridiag(matvec, z, m_slq)
        theta, Y = sla.eigh(T_l)
        w = float(n) * (Y[0, :] ** 2)
        est_trace_samples[l] = float(w @ theta)
        est_logdet_samples[l] = float(w @ np.log(theta))
        est_inv_samples[l] = float(w @ (1.0 / theta))

    slq_trace = float(np.mean(est_trace_samples))
    slq_logdet = float(np.mean(est_logdet_samples))
    slq_inv = float(np.mean(est_inv_samples))

    rel_trace = abs(slq_trace - true_trace) / abs(true_trace)
    rel_logdet = abs(slq_logdet - true_logdet) / abs(true_logdet)
    rel_inv = abs(slq_inv - true_inv_trace) / abs(true_inv_trace)

    assert rel_trace < 0.06, f"SLQ trace rel error too high: {rel_trace}"
    assert rel_logdet < 0.06, f"SLQ log-det rel error too high: {rel_logdet}"
    assert rel_inv < 0.06, f"SLQ tr(H^-1) rel error too high: {rel_inv}"

    print(f"[m37] Lanczos (n={n}, m={m_check}): factorization_res={lanczos_res:.2e}, single_vec_log_err={quad_rel_err:.2e}")
    print(f"[m37] SLQ ({n_probes} probes, m={m_slq}): tr(H)={slq_trace:.2f}/{true_trace:.2f} ({rel_trace:.2%}), logdet={slq_logdet:.2f}/{true_logdet:.2f} ({rel_logdet:.2%}), tr(H^-1)={slq_inv:.2f}/{true_inv_trace:.2f} ({rel_inv:.2%})")
    print("[m37] PASS: Matrix-free Stochastic Lanczos Quadrature trace and log-det verified.")


if __name__ == "__main__":
    main()
