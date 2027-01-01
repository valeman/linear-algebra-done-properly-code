"""Module 32 (Chapter 14): Analytic Ledoit-Wolf Covariance Shrinkage & Minimum-Variance Portfolio.

Companion executable module for Chapter 14 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Implements the analytic Ledoit-Wolf linear shrinkage estimator toward the scaled
identity target mu I_p in the high-dimensional regime (p/n = 0.8), verifying
condition-number reduction, Frobenius error reduction, and out-of-sample
minimum-variance portfolio stability against the raw sample covariance matrix.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def ledoit_wolf_shrinkage(X: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute analytic Ledoit-Wolf shrinkage covariance toward mu * I from n x p data X."""
    Xc = X - np.mean(X, axis=0, keepdims=True)
    n, p = Xc.shape
    S = (Xc.T @ Xc) / n
    mu = float(np.trace(S)) / p
    target = mu * np.eye(p)

    # d^2 = (1/p) ||S - mu I||_F^2
    d2 = float(np.sum((S - target) ** 2)) / p

    # b_bar^2 = (1 / (p n^2)) sum_t ||x_t x_t^T - S||_F^2 = (1 / (p n^2)) (sum_t ||x_t||^4 - n ||S||_F^2)
    row_norms_sq = np.sum(Xc**2, axis=1)
    s_frob_sq = float(np.sum(S**2))
    b_bar2 = float(np.sum(row_norms_sq**2) - n * s_frob_sq) / (p * (n**2))
    b2 = min(max(b_bar2, 0.0), d2)

    delta = b2 / d2 if d2 > 1e-16 else 1.0
    Sigma_lw = (1.0 - delta) * S + delta * target
    return Sigma_lw, delta, S


def min_variance_weights(Sigma: np.ndarray) -> np.ndarray:
    """Compute global minimum-variance portfolio weights w = Sigma^{-1} 1 / (1^T Sigma^{-1} 1)."""
    ones = np.ones(Sigma.shape[0])
    inv_ones = sla.solve(Sigma, ones, assume_a="pos")
    return inv_ones / float(ones @ inv_ones)


def main() -> None:
    rng = np.random.default_rng(42)
    p, n = 80, 100  # High-dimensional regime gamma = p/n = 0.8

    # Construct true 3-factor + idiosyncratic covariance Sigma in high-dim regime
    B = rng.standard_normal((p, 3)) * 0.22
    D = np.diag(rng.uniform(0.5, 1.3, size=p))
    Sigma_true = B @ B.T + D
    L_true = sla.cholesky(Sigma_true, lower=True)

    # Draw n synthetic return observations
    X = rng.standard_normal((n, p)) @ L_true.T
    Sigma_lw, delta, S_sample = ledoit_wolf_shrinkage(X)

    assert 0.05 < delta < 0.95, f"Expected interior shrinkage intensity, got delta={delta}"
    assert float(np.min(sla.eigvalsh(Sigma_lw))) > 0.0

    # 1. Conditioning gain and Frobenius estimation accuracy
    cond_true = float(np.linalg.cond(Sigma_true))
    cond_sample = float(np.linalg.cond(S_sample))
    cond_lw = float(np.linalg.cond(Sigma_lw))

    err_sample = float(np.linalg.norm(S_sample - Sigma_true, ord="fro"))
    err_lw = float(np.linalg.norm(Sigma_lw - Sigma_true, ord="fro"))

    assert cond_lw < 0.25 * cond_sample, f"Insufficient conditioning gain: {cond_lw:.1f} vs {cond_sample:.1f}"
    assert err_lw < 0.75 * err_sample, f"LW did not beat sample Frobenius error: {err_lw:.3f} vs {err_sample:.3f}"

    # 2. Out-of-sample minimum-variance portfolio risk w^T Sigma_true w
    w_oracle = min_variance_weights(Sigma_true)
    w_sample = min_variance_weights(S_sample)
    w_lw = min_variance_weights(Sigma_lw)

    assert abs(float(np.sum(w_sample)) - 1.0) < 1e-13
    assert abs(float(np.sum(w_lw)) - 1.0) < 1e-13

    var_oracle = float(w_oracle @ Sigma_true @ w_oracle)
    var_sample = float(w_sample @ Sigma_true @ w_sample)
    var_lw = float(w_lw @ Sigma_true @ w_lw)

    assert var_lw >= var_oracle - 1e-12
    assert var_lw < 0.55 * var_sample, f"Expected large OOS variance reduction: LW={var_lw:.4f} vs Sample={var_sample:.4f}"
    assert float(np.linalg.norm(w_lw)) < float(np.linalg.norm(w_sample))

    print(f"[m32] Ledoit-Wolf (p={p}, n={n}, delta*={delta:.3f}): cond {cond_sample:.1f} -> {cond_lw:.1f} (true {cond_true:.1f})")
    print(f"[m32] Frobenius error: sample={err_sample:.3f} -> LW={err_lw:.3f}")
    print(f"[m32] True OOS MV variance: oracle={var_oracle:.4f}, LW={var_lw:.4f}, sample={var_sample:.4f} -> PASS.")


if __name__ == "__main__":
    main()
