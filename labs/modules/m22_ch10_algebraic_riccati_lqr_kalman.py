"""Module 22 (Chapter 10): Continuous-Time Algebraic Riccati Equation for LQR & Kalman.

Companion executable module for Chapter 10 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Solves the continuous-time Algebraic Riccati Equation (CARE) via the stable
invariant subspace of the 2n x 2n Hamiltonian matrix, verifying optimal LQR
state feedback stabilization and the dual steady-state Kalman filter gain.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def solve_care_hamiltonian(
    A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Solve A^T P + P A - P B R^{-1} B^T P + Q = 0 via ordered real Schur of Hamiltonian H."""
    n = A.shape[0]
    G = B @ sla.solve(R, B.T, assume_a="pos")
    H = np.block([[A, -G], [-Q, -A.T]])

    # Verify Hamiltonian symplectic symmetry J H + H^T J = 0
    J = np.block([[np.zeros((n, n)), np.eye(n)], [-np.eye(n), np.zeros((n, n))]])
    assert float(np.linalg.norm(J @ H + H.T @ J, ord="fro")) < 1e-13

    _, Z, sdim = sla.schur(H, output="real", sort="lhp")
    assert sdim == n, f"Expected n={n} stable Hamiltonian eigenvalues, got {sdim}"

    U1 = Z[:n, :n]
    U2 = Z[n:, :n]
    P = sla.solve(U1.T, U2.T).T
    P = 0.5 * (P + P.T)
    return P, H


def care_residual(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, P: np.ndarray) -> float:
    """Compute Frobenius residual ||A^T P + P A - P B R^{-1} B^T P + Q||_F."""
    G = B @ sla.solve(R, B.T, assume_a="pos")
    res = A.T @ P + P @ A - P @ G @ P + Q
    return float(np.linalg.norm(res, ord="fro"))


def main() -> None:
    rng = np.random.default_rng(42)
    n, m, p = 6, 2, 3

    # Construct an open-loop unstable plant (A, B) with controllable modes
    A = rng.standard_normal((n, n)) * 0.6
    A[0, 0] = 1.2
    A[1, 1] = 0.5
    B = rng.standard_normal((n, m))
    C = rng.standard_normal((p, n))

    # Open-loop instability check
    ol_max_re = float(np.max(np.linalg.eigvals(A).real))
    assert ol_max_re > 0.0, "Open-loop plant should be unstable to demonstrate LQR stabilization"

    # LQR cost weights Q > 0, R > 0
    Lq = rng.standard_normal((n, n))
    Q = (Lq @ Lq.T) / n + np.eye(n)
    Lr = rng.standard_normal((m, m))
    R = (Lr @ Lr.T) / m + 0.5 * np.eye(m)

    P_ham, H = solve_care_hamiltonian(A, B, Q, R)
    P_ref = sla.solve_continuous_are(A, B, Q, R)
    res_lqr = care_residual(A, B, Q, R, P_ham)
    diff_ref = float(np.linalg.norm(P_ham - P_ref, ord="fro"))
    lam_min_P = float(np.min(sla.eigvalsh(P_ham)))

    # Optimal LQR feedback K = R^{-1} B^T P and closed-loop stability
    K_lqr = sla.solve(R, B.T @ P_ham, assume_a="pos")
    A_cl = A - B @ K_lqr
    cl_max_re = float(np.max(np.linalg.eigvals(A_cl).real))

    # Hamiltonian eigenvalues are symmetric about the imaginary axis: eig(H) = eig(A_cl) U eig(-A_cl^T)
    eigs_H = np.linalg.eigvals(H)
    eigs_lhp = np.sort_complex(eigs_H[eigs_H.real < 0.0])
    eigs_cl = np.sort_complex(np.linalg.eigvals(A_cl))
    eig_match_err = float(np.linalg.norm(eigs_lhp - eigs_cl))

    assert res_lqr < 1e-11, f"LQR CARE residual too large: {res_lqr}"
    assert diff_ref < 1e-11, f"LQR CARE mismatch vs SciPy: {diff_ref}"
    assert lam_min_P > 0.0, f"LQR P must be SPD, got lam_min={lam_min_P}"
    assert cl_max_re < -1e-2, f"Closed-loop A - BK not Hurwitz: max Re={cl_max_re}"
    assert eig_match_err < 1e-10, f"Closed-loop eigenvalues do not match LHP Hamiltonian spectrum: {eig_match_err}"

    # Dual steady-state continuous Kalman filter: A Sigma + Sigma A^T - Sigma C^T V^{-1} C Sigma + W = 0
    Lw = rng.standard_normal((n, n))
    W = (Lw @ Lw.T) / n + 0.4 * np.eye(n)
    Lv = rng.standard_normal((p, p))
    V = (Lv @ Lv.T) / p + 0.3 * np.eye(p)

    Sigma_kf, _ = solve_care_hamiltonian(A.T, C.T, W, V)
    res_kf = care_residual(A.T, C.T, W, V, Sigma_kf)
    rel_res_kf = res_kf / max(float(np.linalg.norm(Sigma_kf, ord="fro")), 1.0)
    L_kf = sla.solve(V, C @ Sigma_kf, assume_a="pos").T
    kf_max_re = float(np.max(np.linalg.eigvals(A - L_kf @ C).real))

    assert rel_res_kf < 1e-11, f"Kalman CARE relative residual too large: {rel_res_kf}"
    assert float(np.min(sla.eigvalsh(Sigma_kf))) > 0.0
    assert kf_max_re < -1e-2, f"Kalman error dynamics A - LC not Hurwitz: max Re={kf_max_re}"

    print(f"[m22] LQR CARE: res={res_lqr:.2e}, ref_diff={diff_ref:.2e}, maxRe(A)={ol_max_re:.3f} -> maxRe(A-BK)={cl_max_re:.3f}")
    print(f"[m22] Dual Kalman CARE: res={res_kf:.2e}, maxRe(A-LC)={kf_max_re:.3f}, eig_match={eig_match_err:.2e}")
    print("[m22] PASS: Hamiltonian invariant subspace CARE verified for LQR and steady-state Kalman gain.")


if __name__ == "__main__":
    main()
