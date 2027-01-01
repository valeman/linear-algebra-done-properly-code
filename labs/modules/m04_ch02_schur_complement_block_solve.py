"""Module 04: Block Gaussian Elimination & Schur Complement Conditioning.

Companion executable laboratory for Chapter 2 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Verifies block LDU factorization, determinant and log-determinant decomposition,
exact block linear solves via the Schur complement, variance reduction under
Gaussian conditioning, and the precision-matrix block inverse identity.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def schur_complement_and_solve(
    Sigma: np.ndarray, b: np.ndarray, p: int
) -> dict[str, np.ndarray | float]:
    """Compute Schur complement S = Sigma_11 - Sigma_12 Sigma_22^{-1} Sigma_21 and block solve."""
    S11 = Sigma[:p, :p]
    S12 = Sigma[:p, p:]
    S21 = Sigma[p:, :p]
    S22 = Sigma[p:, p:]

    c22 = cho_factor(S22, lower=True)
    # K = S22^{-1} S21  =>  S = S11 - S12 K
    K = cho_solve(c22, S21)
    S = S11 - S12 @ K
    S = 0.5 * (S + S.T)

    # Block solve Sigma x = b using Schur complement on x1
    b1, b2 = b[:p], b[p:]
    rhs1 = b1 - S12 @ cho_solve(c22, b2)
    cS = cho_factor(S, lower=True)
    x1 = cho_solve(cS, rhs1)
    x2 = cho_solve(c22, b2 - S21 @ x1)
    x = np.concatenate([x1, x2])

    # Log-determinant via Cholesky factors of S22 and S
    logdet_22 = 2.0 * float(np.sum(np.log(np.diag(c22[0]))))
    logdet_S = 2.0 * float(np.sum(np.log(np.diag(cS[0]))))
    return {
        "S": S,
        "x": x,
        "gain": K.T,  # Sigma_12 Sigma_22^{-1}
        "logdet": logdet_22 + logdet_S,
        "cS": cS,
    }


def main() -> None:
    rng = np.random.default_rng(42)
    p, q = 20, 15
    n = p + q

    # Build a well-conditioned SPD Gaussian covariance matrix
    M = rng.standard_normal((n, n))
    Sigma = (M @ M.T) / n + 0.5 * np.eye(n)
    b = rng.standard_normal(n)

    out = schur_complement_and_solve(Sigma, b, p)
    S = out["S"]
    x_block = out["x"]

    # 1. Exact block solve matches dense solve
    x_dense = np.linalg.solve(Sigma, b)
    solve_rel_err = float(
        np.linalg.norm(x_block - x_dense) / np.linalg.norm(x_dense)
    )
    assert solve_rel_err < 1e-13

    # 2. Schur complement is SPD and conditioning never increases marginal variance
    eig_S = np.linalg.eigvalsh(S)
    assert float(eig_S[0]) > 0.0
    var_drop = np.diag(Sigma[:p, :p]) - np.diag(S)
    assert np.all(var_drop >= -1e-14)
    assert float(np.mean(var_drop)) > 0.05

    # 3. Log-determinant decomposition: log|Sigma| = log|Sigma_22| + log|S|
    sign, logdet_dense = np.linalg.slogdet(Sigma)
    assert sign > 0
    logdet_err = abs(float(out["logdet"]) - float(logdet_dense))
    assert logdet_err < 1e-11

    # 4. Precision-matrix identity: (Sigma^{-1})_{11} == S^{-1}
    Theta = np.linalg.inv(Sigma)
    S_inv = np.linalg.inv(S)
    prec_err = float(
        np.linalg.norm(Theta[:p, :p] - S_inv, ord="fro")
        / np.linalg.norm(S_inv, ord="fro")
    )
    assert prec_err < 1e-12

    print(
        f"[m04] Block solve rel_err={solve_rel_err:.2e}, "
        f"logdet_err={logdet_err:.2e}, precision_block_err={prec_err:.2e}"
    )
    print(
        f"[m04] Conditional covariance S: lambda_min={eig_S[0]:.4f}, "
        f"mean_var_reduction={float(np.mean(var_drop)):.4f}"
    )


if __name__ == "__main__":
    main()
