"""Module 10: Courant-Fischer Rayleigh-Ritz Bounds & Cauchy Interlacing.

Companion executable laboratory for Chapter 4 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Verifies Hermitian spectral reality, Rayleigh quotient extremal bounds and
eigenvector stationarity, Courant-Fischer subspace extrema, Cauchy interlacing
on principal submatrices, and Poincare separation for compressed Ritz values.
"""
from __future__ import annotations

import numpy as np


def rayleigh_quotient(H: np.ndarray, x: np.ndarray) -> float:
    """Evaluate the real Rayleigh quotient (x^* H x) / (x^* x) for Hermitian H."""
    val = np.vdot(x, H @ x) / np.vdot(x, x)
    assert abs(val.imag) < 1e-13
    return float(val.real)


def main() -> None:
    rng = np.random.default_rng(42)
    n = 10

    # Construct a complex Hermitian operator H = U diag(lam) U^* with exact spectrum
    Z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    U_true, _ = np.linalg.qr(Z)
    lam_true = np.array([-4.0, -2.5, -1.0, 0.0, 1.0, 2.0, 3.5, 5.0, 7.0, 10.0])
    H = (U_true * lam_true) @ U_true.conj().T
    H = 0.5 * (H + H.conj().T)

    # 1. Spectral decomposition checks
    eigs, U = np.linalg.eigh(H)
    assert np.linalg.norm(eigs - lam_true) < 1e-12
    assert np.linalg.norm(U.conj().T @ U - np.eye(n), ord="fro") < 1e-13

    # 2. Rayleigh quotient bounds across 500 random complex vectors & eigenvector stationarity
    rqs = []
    for _ in range(500):
        v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        rqs.append(rayleigh_quotient(H, v))
    rq_min, rq_max = min(rqs), max(rqs)
    assert rq_min >= eigs[0] - 1e-13
    assert rq_max <= eigs[-1] + 1e-13

    max_stat_grad = 0.0
    for j in range(n):
        u_j = U[:, j]
        rq_j = rayleigh_quotient(H, u_j)
        assert abs(rq_j - eigs[j]) < 1e-13
        grad_j = 2.0 * (H @ u_j - rq_j * u_j)
        max_stat_grad = max(max_stat_grad, float(np.linalg.norm(grad_j)))
    assert max_stat_grad < 1e-12

    # 3. Cauchy interlacing on (n-1) x (n-1) principal submatrix
    H_sub = H[:-1, :-1]
    theta = np.linalg.eigvalsh(H_sub)
    for j in range(n - 1):
        assert eigs[j] - 1e-12 <= theta[j] <= eigs[j + 1] + 1e-12

    # 4. Poincare separation / Rayleigh-Ritz interlacing on random k-dim subspace
    k = 4
    W_raw = rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))
    Q, _ = np.linalg.qr(W_raw)
    H_ritz = Q.conj().T @ H @ Q
    H_ritz = 0.5 * (H_ritz + H_ritz.conj().T)
    mu = np.linalg.eigvalsh(H_ritz)
    for j in range(k):
        assert eigs[j] - 1e-12 <= mu[j] <= eigs[j + n - k] + 1e-12

    # 5. Courant-Fischer exact attainment on span(u_1, ..., u_k)
    Q_opt = U[:, :k]
    mu_opt = np.linalg.eigvalsh(Q_opt.conj().T @ H @ Q_opt)
    assert abs(float(mu_opt[-1]) - float(eigs[k - 1])) < 1e-12

    print(
        f"[m10] Hermitian {n}x{n} spectrum [{eigs[0]:.1f}, {eigs[-1]:.1f}], "
        f"500 random R_H(x) in [{rq_min:.3f}, {rq_max:.3f}], max_grad={max_stat_grad:.2e}"
    )
    print(
        f"[m10] Cauchy interlacing verified ({n-1} modes); "
        f"Ritz (k={k}) values {np.round(mu, 3).tolist()} satisfy Poincare separation"
    )


if __name__ == "__main__":
    main()
