"""Module 26 (Chapter 12): Moler-Stewart QZ Algorithm on Singular-B Matrix Pencils.

Companion executable module for Chapter 12 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Demonstrates why converting A v = lambda B v into B^{-1} A v = lambda v fails
completely when B is singular or nearly singular, while the unitary QZ
generalized Schur factorization cleanly separates exact finite and infinite
eigenvalues with machine-precision backward stability.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def main() -> None:
    rng = np.random.default_rng(42)
    n = 6

    # Construct a regular pencil (A, B) with 4 known finite eigenvalues and 2 infinite eigenvalues
    finite_true = np.array([-3.5, 2.0, 2.5, 3.0])
    S_diag = np.array([-3.5, 2.0, 1.25, 6.0, 1.8, -2.4])
    T_diag = np.array([1.0, 1.0, 0.5, 2.0, 0.0, 0.0])  # rank(B) = 4 < 6

    S0 = np.triu(rng.standard_normal((n, n)) * 0.5, k=1) + np.diag(S_diag)
    T0 = np.triu(rng.standard_normal((n, n)) * 0.5, k=1) + np.diag(T_diag)

    Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Z0, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = Q0 @ S0 @ Z0.T
    B = Q0 @ T0 @ Z0.T

    # 1. Confirm B is numerically singular so naive B^{-1} A fails
    svals_B = sla.svdvals(B)
    assert svals_B[-1] < 1e-14, f"Expected singular B, got sigma_min={svals_B[-1]}"

    naive_failed = False
    try:
        B_inv_A = sla.solve(B, A)
        eigs_naive = np.linalg.eigvals(B_inv_A)
        if not np.all(np.isfinite(eigs_naive)) or np.max(np.abs(eigs_naive)) > 1e8:
            naive_failed = True
    except sla.LinAlgError:
        naive_failed = True
    assert naive_failed, "Naive B^{-1} A should fail or explode on a singular-B pencil"

    # 2. Moler-Stewart QZ factorization: A = Q AA Z^H, B = Q BB Z^H
    AA, BB, Q, Z = sla.qz(A, B, output="complex")
    rec_A = float(np.linalg.norm(Q @ AA @ Z.conj().T - A, ord="fro"))
    rec_B = float(np.linalg.norm(Q @ BB @ Z.conj().T - B, ord="fro"))
    orth_Q = float(np.linalg.norm(Q.conj().T @ Q - np.eye(n), ord="fro"))
    orth_Z = float(np.linalg.norm(Z.conj().T @ Z - np.eye(n), ord="fro"))

    assert rec_A < 1e-12, f"QZ reconstruction error on A: {rec_A}"
    assert rec_B < 1e-12, f"QZ reconstruction error on B: {rec_B}"
    assert orth_Q < 1e-13 and orth_Z < 1e-13

    alpha = np.diag(AA)
    beta = np.diag(BB)
    inf_mask = np.abs(beta) < 1e-12
    fin_mask = ~inf_mask

    assert int(np.sum(inf_mask)) == 2, f"Expected 2 infinite eigenvalues, found {int(np.sum(inf_mask))}"
    assert float(np.min(np.abs(alpha[inf_mask]))) > 0.1, "Infinite eigenvalues must have alpha != 0"

    finite_qz = np.sort((alpha[fin_mask] / beta[fin_mask]).real)
    finite_imag = float(np.max(np.abs((alpha[fin_mask] / beta[fin_mask]).imag)))
    finite_err = float(np.linalg.norm(finite_qz - np.sort(finite_true)))

    assert finite_imag < 1e-12, f"Unexpected imaginary part in real finite spectrum: {finite_imag}"
    assert finite_err < 1e-11, f"Finite QZ eigenvalues deviated from truth: {finite_err}"

    # 3. Verify generalized eigenvectors satisfy A v_i = lambda_i B v_i on finite modes
    w, vr = sla.eig(A, B)
    valid = np.isfinite(w)
    assert int(np.sum(valid)) == 4
    max_eigvec_res = max(
        float(np.linalg.norm(A @ vr[:, j] - w[j] * (B @ vr[:, j])))
        for j in np.where(valid)[0]
    )
    assert max_eigvec_res < 1e-11, f"Generalized eigenvector residual too large: {max_eigvec_res}"

    print(f"[m26] Singular-B pencil (rank={int(np.sum(svals_B > 1e-10))}/{n}): naive B^-1 A failed={naive_failed}")
    print(f"[m26] QZ: rec_A={rec_A:.2e}, rec_B={rec_B:.2e}, inf_modes={int(np.sum(inf_mask))}, finite_err={finite_err:.2e}")
    print(f"[m26] Generalized eigenvector residual={max_eigvec_res:.2e} -> PASS.")


if __name__ == "__main__":
    main()
