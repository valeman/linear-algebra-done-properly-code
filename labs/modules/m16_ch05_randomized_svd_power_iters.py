"""Module 16: Halko-Martinsson-Tropp Randomized SVD & Power Iterations.

Companion executable laboratory for Chapter 5 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Implements QR-stabilized randomized SVD with subspace power iterations (q=0 vs
q=2), verifying exact recovery of low-rank matrices and demonstrating dramatic
accuracy gains on slowly decaying polynomial singular spectra.
"""
from __future__ import annotations

import numpy as np


def randomized_svd(
    A: np.ndarray,
    k: int,
    oversampling: int = 8,
    n_power_iters: int = 0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halko-Martinsson-Tropp randomized SVD with QR-stabilized subspace iteration."""
    if rng is None:
        rng = np.random.default_rng(42)
    _, n = A.shape
    ell = min(n, k + oversampling)
    Omega = rng.standard_normal((n, ell))
    Y = A @ Omega
    Q, _ = np.linalg.qr(Y, mode="reduced")

    for _ in range(n_power_iters):
        Z, _ = np.linalg.qr(A.T @ Q, mode="reduced")
        Q, _ = np.linalg.qr(A @ Z, mode="reduced")

    B = Q.T @ A
    U_tilde, s, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ U_tilde
    return U[:, :k], s[:k], Vt[:k, :]


def main() -> None:
    rng = np.random.default_rng(42)
    m, n, k, p = 160, 120, 10, 8

    # 1. Exact recovery check on a genuinely rank-k matrix even with q=0
    U0, _ = np.linalg.qr(rng.standard_normal((m, k)))
    V0, _ = np.linalg.qr(rng.standard_normal((n, k)))
    s0 = np.linspace(10.0, 1.0, k)
    A_lowrank = (U0 * s0) @ V0.T
    Ur, sr, Vtr = randomized_svd(
        A_lowrank, k=k, oversampling=p, n_power_iters=0, rng=np.random.default_rng(42)
    )
    lowrank_err = float(
        np.linalg.norm(A_lowrank - (Ur * sr) @ Vtr, ord="fro")
        / np.linalg.norm(A_lowrank, ord="fro")
    )
    assert lowrank_err < 1e-13

    # 2. Slow polynomial singular-value decay sigma_j = j^(-0.7)
    U_full, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V_full, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s_exact = np.arange(1, n + 1, dtype=float) ** (-0.7)
    A = (U_full * s_exact) @ V_full.T

    ey_spec = float(s_exact[k])
    ey_frob = float(np.sqrt(np.sum(s_exact[k:] ** 2)))

    # Compare q=0 vs q=2 using identical Gaussian test matrix seed
    U_q0, s_q0, Vt_q0 = randomized_svd(
        A, k=k, oversampling=p, n_power_iters=0, rng=np.random.default_rng(42)
    )
    U_q2, s_q2, Vt_q2 = randomized_svd(
        A, k=k, oversampling=p, n_power_iters=2, rng=np.random.default_rng(42)
    )

    err_spec_q0 = float(np.linalg.norm(A - (U_q0 * s_q0) @ Vt_q0, ord=2))
    err_spec_q2 = float(np.linalg.norm(A - (U_q2 * s_q2) @ Vt_q2, ord=2))
    err_frob_q0 = float(np.linalg.norm(A - (U_q0 * s_q0) @ Vt_q0, ord="fro"))
    err_frob_q2 = float(np.linalg.norm(A - (U_q2 * s_q2) @ Vt_q2, ord="fro"))

    ratio_q0 = err_spec_q0 / ey_spec
    ratio_q2 = err_spec_q2 / ey_spec
    sv_err_q0 = float(np.linalg.norm(s_q0 - s_exact[:k]) / np.linalg.norm(s_exact[:k]))
    sv_err_q2 = float(np.linalg.norm(s_q2 - s_exact[:k]) / np.linalg.norm(s_exact[:k]))

    # Eckart-Young lower bound cannot be beaten
    assert err_spec_q0 >= ey_spec - 1e-12
    assert err_spec_q2 >= ey_spec - 1e-12
    assert err_frob_q0 >= ey_frob - 1e-12
    assert err_frob_q2 >= ey_frob - 1e-12

    # Subspace power iteration q=2 closes nearly the entire gap to optimal Eckart-Young
    assert ratio_q2 < 1.20
    assert ratio_q0 > ratio_q2 + 0.15
    assert err_frob_q2 < err_frob_q0
    assert sv_err_q2 < 0.25 * sv_err_q0

    print(
        f"[m16] Exact rank-{k} recovery (q=0): rel_err={lowrank_err:.2e} | "
        f"Slow decay (sigma_j=j^-0.7), optimal sigma_{{k+1}}={ey_spec:.4f}"
    )
    print(
        f"[m16] Spectral ratio to optimal: q=0 -> {ratio_q0:.3f}x vs q=2 -> {ratio_q2:.3f}x | "
        f"top-{k} singular value rel_err: q=0 {sv_err_q0:.2e} -> q=2 {sv_err_q2:.2e}"
    )


if __name__ == "__main__":
    main()
