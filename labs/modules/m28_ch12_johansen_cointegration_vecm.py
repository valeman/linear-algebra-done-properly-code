"""Module 28 (Chapter 12): Johansen Cointegration & VECM Recovery via Generalized Eigenproblem.

Companion executable module for Chapter 12 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Simulates a 3-dimensional cointegrated VAR(2) process in Vector Error Correction
Model (VECM) form with true cointegration rank r = 1 and recovers the cointegrating
vector beta and trace statistics via Johansen's symmetric generalized eigenproblem
S_10 S_00^{-1} S_01 v = lambda S_11 v and equivalent canonical correlations.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def simulate_cointegrated_vecm(
    T: int,
    alpha: np.ndarray,
    beta: np.ndarray,
    Gamma1: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate Delta y_t = alpha beta^T y_{t-1} + Gamma1 Delta y_{t-1} + eps_t."""
    p = alpha.shape[0]
    burn = 200
    total = T + burn + 2
    y = np.zeros((total, p))
    eps = rng.standard_normal((total, p)) * 0.5
    Pi = np.outer(alpha, beta)
    for t in range(2, total):
        dy_prev = y[t - 1] - y[t - 2]
        dy = Pi @ y[t - 1] + Gamma1 @ dy_prev + eps[t]
        y[t] = y[t - 1] + dy
    return y[burn:]


def main() -> None:
    rng = np.random.default_rng(42)
    T = 1200
    beta_true = np.array([1.0, -2.0, 0.5])
    alpha_true = np.array([-0.35, 0.15, -0.10])
    Gamma1 = 0.2 * np.eye(3)

    # Confirm stationary error-correction multiplier 1 + beta^T alpha in (-1, 1)
    ec_root = 1.0 + float(beta_true @ alpha_true)
    assert abs(ec_root) < 1.0, f"Error correction root must be inside unit circle, got {ec_root}"

    y = simulate_cointegrated_vecm(T, alpha_true, beta_true, Gamma1, rng)

    # Build VECM regression matrices for t = 2 .. N-1:
    # dY_t = Pi Y_{t-1} + Gamma_1 dY_{t-1} + eps_t
    dY = np.diff(y, axis=0)         # dY[k] = y[k+1] - y[k]
    Y0 = dY[1:]                     # Delta y_t
    Y1 = y[1:-1]                    # y_{t-1}
    Z = dY[:-1]                     # Delta y_{t-1}
    n_obs = Y0.shape[0]

    # Partialling out short-run dynamics Z via QR projection
    Qz, _ = np.linalg.qr(Z, mode="reduced")
    R0 = Y0 - Qz @ (Qz.T @ Y0)
    R1 = Y1 - Qz @ (Qz.T @ Y1)

    S00 = (R0.T @ R0) / n_obs
    S11 = (R1.T @ R1) / n_obs
    S01 = (R0.T @ R1) / n_obs
    S10 = S01.T

    # Johansen symmetric generalized eigenproblem: S10 S00^{-1} S01 v = lambda S11 v
    M = S10 @ sla.solve(S00, S01, assume_a="pos")
    M = 0.5 * (M + M.T)
    eigvals, V = sla.eigh(M, S11)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    V = V[:, idx]

    # Equivalence with squared canonical correlations of (R0, R1)
    Q0, _ = np.linalg.qr(R0, mode="reduced")
    Q1, _ = np.linalg.qr(R1, mode="reduced")
    cc_sq = sla.svdvals(Q0.T @ Q1) ** 2
    cc_diff = float(np.linalg.norm(eigvals - cc_sq))
    assert cc_diff < 1e-12, f"Johansen eigenvalues != squared canonical correlations: {cc_diff}"

    # Normalized cointegrating vector recovery (first coordinate = 1)
    beta_hat = V[:, 0] / V[0, 0]
    beta_err = float(np.linalg.norm(beta_hat - beta_true))

    # Johansen trace statistics: LR_trace(r) = -T_eff * sum_{i=r}^{p-1} ln(1 - lambda_i)
    lr_trace_0 = float(-n_obs * np.sum(np.log(1.0 - eigvals)))
    lr_trace_1 = float(-n_obs * np.sum(np.log(1.0 - eigvals[1:])))

    # Assert rank-1 cointegration separation & super-consistent beta recovery
    assert eigvals[0] > 8.0 * eigvals[1], f"Weak spectral gap: {eigvals}"
    assert lr_trace_0 > 80.0, f"Trace test failed to reject r=0: {lr_trace_0}"
    assert lr_trace_1 < 20.0, f"Trace test spuriously rejected r=1: {lr_trace_1}"
    assert beta_err < 0.05, f"Cointegrating vector error too large: {beta_err}, hat={beta_hat}"

    print(f"[m28] Johansen eigs={np.round(eigvals, 4)}, trace(r=0)={lr_trace_0:.1f}, trace(r=1)={lr_trace_1:.2f}")
    print(f"[m28] beta_true={beta_true.tolist()}, beta_hat={np.round(beta_hat, 4).tolist()}, err={beta_err:.4e}")
    print(f"[m28] CCA equivalence diff={cc_diff:.2e} -> PASS.")


if __name__ == "__main__":
    main()
