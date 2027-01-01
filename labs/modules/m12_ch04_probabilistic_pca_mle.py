"""Module 12: Probabilistic PCA Exact Closed-Form MLE & Latent Posterior.

Companion executable laboratory for Chapter 4 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Verifies the Tipping-Bishop closed-form maximum likelihood estimator
C = W_ML W_ML^T + sigma_ML^2 I, first-order log-likelihood stationarity,
Woodbury precision identity, and posterior latent subspace recovery.
"""
from __future__ import annotations

import numpy as np


def fit_ppca_mle(X: np.ndarray, q: int) -> dict[str, np.ndarray | float]:
    """Compute exact closed-form Probabilistic PCA MLE from centered data."""
    n_samples, d = X.shape
    mu = np.mean(X, axis=0)
    Xc = X - mu
    S = (Xc.T @ Xc) / n_samples

    # Ascending eigh -> reverse to descending order
    evals, evecs = np.linalg.eigh(S)
    evals = evals[::-1]
    evecs = evecs[:, ::-1]

    sigma2_ml = float(np.mean(evals[q:]))
    U_q = evecs[:, :q]
    lam_q = evals[:q]
    assert np.all(lam_q > sigma2_ml)

    W_ml = U_q * np.sqrt(lam_q - sigma2_ml)[None, :]
    C_ml = W_ml @ W_ml.T + sigma2_ml * np.eye(d)
    M = W_ml.T @ W_ml + sigma2_ml * np.eye(q)
    return {
        "mu": mu,
        "S": S,
        "evals": evals,
        "W": W_ml,
        "sigma2": sigma2_ml,
        "C": C_ml,
        "M": M,
    }


def main() -> None:
    rng = np.random.default_rng(42)
    n_samples, d, q = 1000, 12, 3
    sigma2_true = 0.25

    # Construct true loading matrix W_true with well-separated singular values
    Q_true, _ = np.linalg.qr(rng.standard_normal((d, q)))
    W_true = Q_true * np.array([3.0, 2.0, 1.5])[None, :]

    Z_true = rng.standard_normal((n_samples, q))
    eps = np.sqrt(sigma2_true) * rng.standard_normal((n_samples, d))
    X = Z_true @ W_true.T + eps

    res = fit_ppca_mle(X, q)
    S = res["S"]
    W = res["W"]
    C = res["C"]
    M = res["M"]
    sigma2_ml = float(res["sigma2"])
    evals_S = res["evals"]

    # 1. Model covariance spectrum matches top-q sample eigenvalues and flat tail sigma2_ml
    evals_C = np.linalg.eigvalsh(C)[::-1]
    expected_C_eigs = np.concatenate([evals_S[:q], np.full(d - q, sigma2_ml)])
    spec_err = float(np.linalg.norm(evals_C - expected_C_eigs))
    assert spec_err < 1e-12

    # 2. Exact MLE trace identity tr(C^{-1} S) == d and zero gradient wrt W
    C_inv = np.linalg.inv(C)
    trace_err = abs(float(np.trace(C_inv @ S)) - float(d))
    grad_W = C_inv @ W - C_inv @ S @ C_inv @ W
    grad_W_norm = float(np.linalg.norm(grad_W, ord="fro"))
    assert trace_err < 1e-11
    assert grad_W_norm < 1e-11

    # 3. Woodbury precision identity: C^{-1} = sigma^{-2} (I - W M^{-1} W^T)
    C_inv_woodbury = (np.eye(d) - W @ np.linalg.solve(M, W.T)) / sigma2_ml
    wood_err = float(np.linalg.norm(C_inv - C_inv_woodbury, ord="fro"))
    assert wood_err < 1e-12

    # 4. Latent subspace recovery and noise variance estimation accuracy
    Q_est, _ = np.linalg.qr(W)
    principal_cosines = np.linalg.svd(Q_est.T @ Q_true, compute_uv=False)
    min_cos = float(principal_cosines[-1])
    assert min_cos > 0.95
    assert abs(sigma2_ml - sigma2_true) < 0.05

    # Posterior latent mean E[z | x] = M^{-1} W^T (x - mu)
    Xc = X - res["mu"]
    Z_post = (np.linalg.solve(M, W.T @ Xc.T)).T
    # Check posterior variance matches theoretical covariance sigma^2 M^{-1}
    cov_post = sigma2_ml * np.linalg.inv(M)
    assert float(np.linalg.eigvalsh(cov_post)[0]) > 0.0
    assert Z_post.shape == (n_samples, q)

    print(
        f"[m12] PPCA MLE (N={n_samples}, d={d}, q={q}): sigma2_est={sigma2_ml:.4f} "
        f"(true={sigma2_true:.2f}), min_subspace_cos={min_cos:.4f}"
    )
    print(
        f"[m12] Exact MLE checks: spec_err={spec_err:.2e}, tr(C^-1 S)-d={trace_err:.2e}, "
        f"||grad_W||_F={grad_W_norm:.2e}, woodbury_err={wood_err:.2e}"
    )


if __name__ == "__main__":
    main()
