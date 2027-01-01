"""Module 18: Quintic Newton-Schulz Polar Orthogonalization (Muon) & Norm Scaling.

Companion executable laboratory for Chapter 7 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Verifies SVD commutation of odd-polynomial Newton-Schulz iterations, contrasts
5-step Muon quintic orthogonalization with and without Frobenius norm scaling
(demonstrating rapid spectral equalization when scaled vs. catastrophic
divergence when unscaled), and confirms machine-precision polar convergence of
the classical quintic polynomial.
"""
from __future__ import annotations

import numpy as np


def quintic_newton_schulz(
    X0: np.ndarray, a: float, b: float, c: float, steps: int
) -> np.ndarray:
    """Run odd quintic Newton-Schulz: X_{k+1} = X_k (a I + b B + c B^2), B = X_k^T X_k."""
    X = X0.astype(float, copy=True)
    m, n = X.shape
    transpose = m < n
    if transpose:
        X = X.T
    for _ in range(steps):
        B = X.T @ X
        B2 = B @ B
        X = a * X + X @ (b * B + c * B2)
    return X.T if transpose else X


def scalar_poly_iter(s: np.ndarray, a: float, b: float, c: float, steps: int) -> np.ndarray:
    """Apply scalar odd polynomial phi(s) = a s + b s^3 + c s^5 iteratively."""
    y = s.astype(float, copy=True)
    for _ in range(steps):
        y2 = y * y
        y = y * (a + b * y2 + c * y2 * y2)
    return y


def main() -> None:
    rng = np.random.default_rng(42)
    m, n = 64, 48

    # Gradient matrix G with sigma_1 = 3.0 (outside unscaled convergence radius) and kappa = 20
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s_true = np.geomspace(3.0, 0.15, n)
    G = (U * s_true) @ V.T
    U_polar = U @ V.T

    # Muon 5-step quintic coefficients
    a_muon, b_muon, c_muon = 3.4445, -4.7750, 2.0315

    # 1. With Frobenius norm scaling: X0 = G / ||G||_F has all singular values in (0, 1)
    X0_scaled = G / float(np.linalg.norm(G, ord="fro"))
    s0_scaled = s_true / float(np.linalg.norm(s_true))
    X5_muon = quintic_newton_schulz(X0_scaled, a_muon, b_muon, c_muon, steps=5)

    # Exact SVD commutation: X_k == U diag(phi^k(s0)) V^T
    s5_expected = scalar_poly_iter(s0_scaled, a_muon, b_muon, c_muon, steps=5)
    comm_err = float(
        np.linalg.norm(X5_muon - (U * s5_expected) @ V.T, ord="fro")
    )
    assert comm_err < 1e-12

    s5_muon = np.linalg.svd(X5_muon, compute_uv=False)
    kappa_before = float(s_true[0] / s_true[-1])
    kappa_after_muon = float(s5_muon[0] / s5_muon[-1])
    assert float(s5_muon[-1]) >= 0.65 and float(s5_muon[0]) <= 1.25
    assert kappa_after_muon < 1.8

    # 2. Without norm scaling: sigma_1 = 3.0 triggers catastrophic quintic explosion
    with np.errstate(over="ignore", invalid="ignore"):
        X5_unscaled = quintic_newton_schulz(G, a_muon, b_muon, c_muon, steps=5)
    unscaled_diverged = (not bool(np.all(np.isfinite(X5_unscaled)))) or (
        float(np.linalg.norm(X5_unscaled, ord="fro")) > 1e20
    )
    assert unscaled_diverged

    # 3. Classical exact quintic Newton-Schulz (15/8, -10/8, 3/8) converges to exact polar U V^T
    X_polar = quintic_newton_schulz(X0_scaled, 15.0 / 8.0, -10.0 / 8.0, 3.0 / 8.0, steps=12)
    polar_err = float(np.linalg.norm(X_polar - U_polar, ord="fro"))
    assert polar_err < 1e-12

    print(
        f"[m18] 5-step Muon quintic (Frobenius-scaled): kappa {kappa_before:.1f} -> "
        f"{kappa_after_muon:.3f}, singular values in [{s5_muon[-1]:.3f}, {s5_muon[0]:.3f}], "
        f"SVD-commute err={comm_err:.2e}"
    )
    print(
        f"[m18] Unscaled G (sigma_1=3.0) diverged={unscaled_diverged} | "
        f"Exact quintic (12 steps) ||X - U V^T||_F={polar_err:.2e}"
    )


if __name__ == "__main__":
    main()
