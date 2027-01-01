"""Module 35 (Chapter 15): Truncated Exact Dynamic Mode Decomposition & Koopman Modes.

Companion executable module for Chapter 15 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Implements rank-r Truncated Exact DMD on multi-dimensional oscillatory snapshots,
verifying exact eigenvalue/mode recovery on clean trajectories, the Exact DMD
eigenvector identity A_DMD Phi = Phi Lambda, and noise-resilient frequency and
growth-rate recovery under sensor noise.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def exact_dmd(
    X: np.ndarray, rank: int, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run rank-r Truncated Exact DMD on snapshot matrix X (d x m)."""
    X1 = X[:, :-1]
    X2 = X[:, 1:]
    U, s, Vt = sla.svd(X1, full_matrices=False)
    Ur = U[:, :rank]
    sr = s[:rank]
    Vr = Vt[:rank, :].T

    # Reduced Koopman operator A_tilde = U_r^T X_2 V_r Sigma_r^{-1}
    X2_V_Sinv = (X2 @ Vr) / sr[None, :]
    A_tilde = Ur.T @ X2_V_Sinv
    lam, W = sla.eig(A_tilde)

    # Exact DMD modes Phi = X_2 V_r Sigma_r^{-1} W
    Phi = X2_V_Sinv @ W
    omega = np.log(lam) / dt

    # Optimal initial modal amplitudes b = Phi^+ x_0
    b, *_ = sla.lstsq(Phi, X[:, 0])
    return lam, omega, Phi, b


def reconstruct_dmd(Phi: np.ndarray, lam: np.ndarray, b: np.ndarray, m: int) -> np.ndarray:
    """Reconstruct m-step trajectory X_hat[:, k] = Phi diag(lam^k) b."""
    k = np.arange(m)
    vand = lam[:, None] ** k[None, :]
    return (Phi @ (b[:, None] * vand)).real


def main() -> None:
    rng = np.random.default_rng(42)
    d, m = 24, 120
    dt = 0.05
    t = np.arange(m) * dt

    # Two coupled oscillatory Koopman pairs (rank r = 4)
    sigma_true = np.array([-0.15, -0.05])
    freq_true = np.array([2.5, 6.0])

    # Orthonormal spatial basis for the 4 real oscillatory components
    Q, _ = np.linalg.qr(rng.standard_normal((d, 4)))
    c1 = np.exp(sigma_true[0] * t) * np.cos(freq_true[0] * t + 0.3)
    s1 = np.exp(sigma_true[0] * t) * np.sin(freq_true[0] * t + 0.3)
    c2 = np.exp(sigma_true[1] * t) * np.cos(freq_true[1] * t - 0.5)
    s2 = np.exp(sigma_true[1] * t) * np.sin(freq_true[1] * t - 0.5)
    Z = np.vstack([1.4 * c1, 1.4 * s1, 1.0 * c2, 1.0 * s2])
    X_clean = Q @ Z

    # 1. Noiseless Exact DMD verification
    lam_c, omega_c, Phi_c, b_c = exact_dmd(X_clean, rank=4, dt=dt)
    X_rec_c = reconstruct_dmd(Phi_c, lam_c, b_c, m)
    rec_err_clean = float(np.linalg.norm(X_rec_c - X_clean, ord="fro") / np.linalg.norm(X_clean, ord="fro"))

    # Verify Exact DMD operator eigenvector identity: A_DMD Phi = Phi diag(lam)
    U, s, Vt = sla.svd(X_clean[:, :-1], full_matrices=False)
    A_dmd = (X_clean[:, 1:] @ Vt[:4, :].T / s[:4][None, :]) @ U[:, :4].T
    eig_id_err = float(np.linalg.norm(A_dmd @ Phi_c - Phi_c * lam_c[None, :], ord="fro"))

    pos_c = omega_c[omega_c.imag > 0.0]
    order_c = np.argsort(pos_c.imag)
    pos_c = pos_c[order_c]
    freq_err_c = float(np.max(np.abs(pos_c.imag - freq_true)))
    sigma_err_c = float(np.max(np.abs(pos_c.real - sigma_true)))

    assert rec_err_clean < 1e-12, f"Clean DMD reconstruction error: {rec_err_clean}"
    assert eig_id_err < 1e-12, f"Exact DMD eigenvector identity failed: {eig_id_err}"
    assert freq_err_c < 1e-11 and sigma_err_c < 1e-11

    # 2. Noisy snapshots: rank-4 truncated Exact DMD recovers frequencies and growth rates
    X_noisy = X_clean + 1e-3 * rng.standard_normal(X_clean.shape)
    lam_n, omega_n, Phi_n, b_n = exact_dmd(X_noisy, rank=4, dt=dt)
    X_rec_n = reconstruct_dmd(Phi_n, lam_n, b_n, m)
    rec_err_noisy = float(np.linalg.norm(X_rec_n - X_clean, ord="fro") / np.linalg.norm(X_clean, ord="fro"))

    pos_n = omega_n[omega_n.imag > 0.0]
    assert len(pos_n) == 2, f"Expected 2 positive-frequency modes, got {len(pos_n)}"
    pos_n = pos_n[np.argsort(pos_n.imag)]
    freq_err_n = float(np.max(np.abs(pos_n.imag - freq_true)))
    sigma_err_n = float(np.max(np.abs(pos_n.real - sigma_true)))

    assert freq_err_n < 0.02, f"Noisy frequency error too large: {freq_err_n}"
    assert sigma_err_n < 0.02, f"Noisy growth-rate error too large: {sigma_err_n}"
    assert rec_err_noisy < 0.02, f"Noisy denoised reconstruction error too large: {rec_err_noisy}"

    print(f"[m35] Clean Exact DMD: rec_err={rec_err_clean:.2e}, eig_id_err={eig_id_err:.2e}, freq_err={freq_err_c:.2e}")
    print(f"[m35] Noisy Exact DMD (r=4): freqs={np.round(pos_n.imag, 4).tolist()} (true {freq_true.tolist()}), sigmas={np.round(pos_n.real, 4).tolist()}")
    print(f"[m35] Noisy denoised rel_err={rec_err_noisy:.4e} -> PASS.")


if __name__ == "__main__":
    main()
