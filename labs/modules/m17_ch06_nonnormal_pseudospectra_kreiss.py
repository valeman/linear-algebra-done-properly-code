"""Module 17: Non-Normal Transient Amplification, Pseudospectra & Kreiss Bound.

Companion executable laboratory for Chapter 6 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Analyzes a 6x6 upper-bidiagonal Jordan block with spectral radius rho(A) = 0.85 < 1,
verifying massive transient norm amplification ||A^k||_2 >> rho(A)^k, the exact
binomial power formula, discrete Kreiss Matrix Theorem bounds, and
epsilon-pseudospectral destabilization under a 1e-3 perturbation.
"""
from __future__ import annotations

import math
import numpy as np


def jordan_block(n: int, lam: float) -> np.ndarray:
    """Construct an n x n upper-bidiagonal Jordan block with eigenvalue lam."""
    return lam * np.eye(n, dtype=float) + np.eye(n, k=1, dtype=float)


def discrete_kreiss_lower_bound(A: np.ndarray) -> tuple[float, float]:
    """Estimate discrete Kreiss constant sup_{|z|>1} (|z|-1) ||(zI - A)^{-1}||_2 on real axis z > 1."""
    n = A.shape[0]
    eye_n = np.eye(n, dtype=float)
    # For nonnegative upper-bidiagonal A with lam > 0, resolvent norm peaks on z = r > 1
    deltas = np.geomspace(1e-4, 10.0, 500)
    best_val = 0.0
    best_r = 1.0
    for d in deltas:
        r = 1.0 + float(d)
        res_inv = np.linalg.inv(r * eye_n - A)
        val = float(d) * float(np.linalg.norm(res_inv, ord=2))
        if val > best_val:
            best_val = val
            best_r = r
    return best_val, best_r


def main() -> None:
    n = 6
    lam = 0.85
    A = jordan_block(n, lam)

    # 1. Verify strictly Schur-stable spectral radius rho(A) = 0.85 < 1
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    assert abs(rho - lam) < 1e-13

    # 2. Track ||A^k||_2 vs rho(A)^k and verify exact binomial superdiagonal formula
    norms = []
    Ak = np.eye(n, dtype=float)
    for k in range(121):
        norms.append(float(np.linalg.norm(Ak, ord=2)))
        if k in (10, 20, 30):
            exact_corner = math.comb(k, n - 1) * (lam ** (k - (n - 1)))
            assert np.isclose(Ak[0, n - 1], exact_corner, rtol=1e-12)
        Ak = Ak @ A

    peak_k = int(np.argmax(norms))
    peak_norm = norms[peak_k]
    rho_at_peak = rho**peak_k

    # Massive transient amplification despite exponential spectral-radius decay
    assert peak_norm > 2000.0
    assert rho_at_peak < 0.02
    assert peak_norm / rho_at_peak > 1e5

    # Asymptotic stability eventually takes over
    norm_250 = float(np.linalg.norm(np.linalg.matrix_power(A, 250), ord=2))
    assert norm_250 < 1e-4

    # 3. Discrete Kreiss Matrix Theorem: K(A) <= sup_k ||A^k||_2 <= e * n * K(A)
    kreiss_lb, r_star = discrete_kreiss_lower_bound(A)
    assert kreiss_lb > 500.0
    assert kreiss_lb <= peak_norm + 1e-9
    assert peak_norm <= math.e * n * kreiss_lb

    # 4. Epsilon-pseudospectrum destabilization: ||E||_2 = 1e-3 shifts rho(A+E) > 1
    eps = 1e-3
    E = np.zeros((n, n), dtype=float)
    E[n - 1, 0] = eps
    assert abs(float(np.linalg.norm(E, ord=2)) - eps) < 1e-15
    rho_pert = float(np.max(np.abs(np.linalg.eigvals(A + E))))
    expected_rho_pert = lam + eps ** (1.0 / n)
    assert abs(rho_pert - expected_rho_pert) < 1e-10
    assert rho_pert > 1.15

    print(
        f"[m17] 6x6 Jordan block (rho={rho:.2f}): peak ||A^{peak_k}||_2={peak_norm:.1f} "
        f"vs rho^{peak_k}={rho_at_peak:.4f} (asymptotic ||A^250||_2={norm_250:.2e})"
    )
    print(
        f"[m17] Discrete Kreiss bound: K={kreiss_lb:.1f} (at r={r_star:.4f}) <= "
        f"sup||A^k||_2={peak_norm:.1f} <= e*n*K={math.e * n * kreiss_lb:.1f} | "
        f"rho(A+E)={rho_pert:.4f} for ||E||_2={eps:.0e}"
    )


if __name__ == "__main__":
    main()
