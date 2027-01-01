"""Module 24 (Chapter 11): Cayley Transform Parameterization for Orthogonal RNN Layers.

Companion executable module for Chapter 11 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Verifies the skew-symmetric Cayley map Q = (I - S)^{-1}(I + S) onto SO(n),
proving exact 1-Lipschitz isometry, invertibility, and norm-preserving deep
recurrent signal and gradient propagation vs. unconstrained Gaussian layers.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def cayley_from_skew(S: np.ndarray) -> np.ndarray:
    """Compute Q = (I - S)^{-1}(I + S) for skew-symmetric S = -S^T."""
    n = S.shape[0]
    eye = np.eye(n)
    return sla.solve(eye - S, eye + S)


def inverse_cayley(Q: np.ndarray) -> np.ndarray:
    """Recover skew-symmetric S = (Q - I)(Q + I)^{-1} when -1 is not an eigenvalue of Q."""
    n = Q.shape[0]
    eye = np.eye(n)
    return sla.solve((Q + eye).T, (Q - eye).T).T


def main() -> None:
    rng = np.random.default_rng(42)
    n = 16

    # Unconstrained parameter matrix W projected to skew-symmetric S = (W - W^T) / 2
    W = rng.standard_normal((n, n))
    S = 0.5 * (W - W.T)
    assert float(np.linalg.norm(S + S.T, ord="fro")) < 1e-15

    # Eigenvalues of real skew-symmetric S are purely imaginary
    max_real_eig_S = float(np.max(np.abs(np.linalg.eigvals(S).real)))
    assert max_real_eig_S < 1e-13

    Q = cayley_from_skew(S)
    eye = np.eye(n)

    # 1. Exact orthogonality, det(Q) = +1, singular values = 1, commutativity, inverse
    orth_err = float(np.linalg.norm(Q.T @ Q - eye, ord="fro"))
    det_Q = float(np.linalg.det(Q))
    svals = sla.svdvals(Q)
    sval_err = float(np.max(np.abs(svals - 1.0)))
    Q_alt = (eye + S) @ sla.inv(eye - S)
    comm_err = float(np.linalg.norm(Q - Q_alt, ord="fro"))
    S_rec = inverse_cayley(Q)
    inv_err = float(np.linalg.norm(S_rec - S, ord="fro"))

    assert orth_err < 1e-13, f"Orthogonality error too large: {orth_err}"
    assert abs(det_Q - 1.0) < 1e-12, f"Cayley map must land in SO(n), det={det_Q}"
    assert sval_err < 1e-13, f"Singular values deviate from 1: {sval_err}"
    assert comm_err < 1e-13, f"Commutativity failed: {comm_err}"
    assert inv_err < 1e-12, f"Inverse Cayley recovery failed: {inv_err}"

    # 2. Exact 1-Lipschitz preservation over T = 200 recurrent steps (forward & backward)
    T = 200
    h0 = rng.standard_normal(n)
    h0 /= np.linalg.norm(h0)
    gT = rng.standard_normal(n)
    gT /= np.linalg.norm(gT)

    h_orth = h0.copy()
    g_orth = gT.copy()
    for _ in range(T):
        h_orth = Q @ h_orth
        g_orth = Q.T @ g_orth

    fwd_drift = abs(float(np.linalg.norm(h_orth)) - 1.0)
    bwd_drift = abs(float(np.linalg.norm(g_orth)) - 1.0)
    assert fwd_drift < 1e-11, f"Orthogonal RNN forward norm drifted: {fwd_drift}"
    assert bwd_drift < 1e-11, f"Orthogonal RNN gradient norm drifted: {bwd_drift}"

    # 3. Contrast with unconstrained Gaussian layer scaled to spectral radius 1.08 and 0.92
    G_raw = rng.standard_normal((n, n))
    rho = float(np.max(np.abs(np.linalg.eigvals(G_raw))))
    G_exp = (1.08 / rho) * G_raw
    G_van = (0.92 / rho) * G_raw

    h_exp = np.linalg.matrix_power(G_exp, T) @ h0
    h_van = np.linalg.matrix_power(G_van, T) @ h0
    norm_exp = float(np.linalg.norm(h_exp))
    norm_van = float(np.linalg.norm(h_van))
    assert norm_exp > 1e4, f"Expected exploding norm, got {norm_exp}"
    assert norm_van < 1e-4, f"Expected vanishing norm, got {norm_van}"

    # 4. Perturbed skew-symmetric gradient update remains strictly in SO(n)
    dS = 0.5 * (rng.standard_normal((n, n)) - rng.standard_normal((n, n)))
    dS = 0.5 * (dS - dS.T)
    Q_step = cayley_from_skew(S - 0.1 * dS)
    assert float(np.linalg.norm(Q_step.T @ Q_step - eye, ord="fro")) < 1e-13

    print(f"[m24] Cayley SO({n}): orth_err={orth_err:.2e}, det={det_Q:.12f}, inv_err={inv_err:.2e}")
    print(f"[m24] Depth T={T}: orth_fwd_drift={fwd_drift:.2e}, orth_grad_drift={bwd_drift:.2e}, exp_norm={norm_exp:.2e}, van_norm={norm_van:.2e}")
    print("[m24] PASS: Cayley parameterization guarantees exact 1-Lipschitz orthogonal layers.")


if __name__ == "__main__":
    main()
