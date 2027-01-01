"""Module 07: Classical vs. Modified Gram-Schmidt with Reorthogonalization (DGKS).

Companion executable laboratory for Chapter 3 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Compares orthogonality loss ||Q^T Q - I||_2 across Classical Gram-Schmidt (CGS),
single-pass Modified Gram-Schmidt (MGS), and two-pass reorthogonalized MGS
(Daniel-Gragg-Kaufman-Stewart, MGS2) on an ill-conditioned matrix with
kappa_2(A) = 10^10.
"""
from __future__ import annotations

import numpy as np


def cgs_qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classical Gram-Schmidt thin QR factorization."""
    m, n = A.shape
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    for j in range(n):
        v = A[:, j].astype(float, copy=True)
        if j > 0:
            R[:j, j] = Q[:, :j].T @ v
            v = v - Q[:, :j] @ R[:j, j]
        R[j, j] = float(np.linalg.norm(v))
        Q[:, j] = v / R[j, j]
    return Q, R


def mgs_qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass Modified Gram-Schmidt thin QR factorization."""
    m, n = A.shape
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    for j in range(n):
        v = A[:, j].astype(float, copy=True)
        for i in range(j):
            R[i, j] = float(Q[:, i] @ v)
            v = v - R[i, j] * Q[:, i]
        R[j, j] = float(np.linalg.norm(v))
        Q[:, j] = v / R[j, j]
    return Q, R


def mgs2_qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass Modified Gram-Schmidt (DGKS reorthogonalization) thin QR."""
    m, n = A.shape
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    for j in range(n):
        v = A[:, j].astype(float, copy=True)
        for i in range(j):
            r_ij = float(Q[:, i] @ v)
            R[i, j] += r_ij
            v = v - r_ij * Q[:, i]
        # Second orthogonalization pass restores machine-precision orthogonality
        for i in range(j):
            dr_ij = float(Q[:, i] @ v)
            R[i, j] += dr_ij
            v = v - dr_ij * Q[:, i]
        R[j, j] = float(np.linalg.norm(v))
        Q[:, j] = v / R[j, j]
    return Q, R


def main() -> None:
    rng = np.random.default_rng(42)
    m, n = 40, 12

    # Construct A with controlled condition number kappa_2(A) = 1e10
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.geomspace(1.0, 1e-10, n)
    A = (U * s) @ V.T
    norm_A = float(np.linalg.norm(A, ord="fro"))

    Q_cgs, R_cgs = cgs_qr(A)
    Q_mgs, R_mgs = mgs_qr(A)
    Q_mgs2, R_mgs2 = mgs2_qr(A)

    # All three accurately reconstruct A = Q R
    for Q, R in ((Q_cgs, R_cgs), (Q_mgs, R_mgs), (Q_mgs2, R_mgs2)):
        assert float(np.linalg.norm(A - Q @ R, ord="fro")) / norm_A < 1e-14

    eye_n = np.eye(n)
    orth_cgs = float(np.linalg.norm(Q_cgs.T @ Q_cgs - eye_n, ord=2))
    orth_mgs = float(np.linalg.norm(Q_mgs.T @ Q_mgs - eye_n, ord=2))
    orth_mgs2 = float(np.linalg.norm(Q_mgs2.T @ Q_mgs2 - eye_n, ord=2))

    # CGS collapses (O(kappa^2 u)), MGS degrades as O(kappa u), MGS2 achieves O(u)
    assert orth_cgs > 1e-2
    assert 1e-10 < orth_mgs < 1e-4
    assert orth_mgs2 < 1e-14
    assert orth_mgs2 < orth_mgs < orth_cgs

    print(
        f"[m07] Ill-conditioned {m}x{n} matrix (kappa=1e10) orthogonality loss ||Q^T Q - I||_2:"
    )
    print(
        f"[m07] CGS={orth_cgs:.2e} | MGS={orth_mgs:.2e} | MGS2(DGKS)={orth_mgs2:.2e}"
    )


if __name__ == "__main__":
    main()
