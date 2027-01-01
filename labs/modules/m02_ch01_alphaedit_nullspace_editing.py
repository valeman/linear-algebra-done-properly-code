"""Module 02: Null-Space Constrained Rank-1 Weight Editing.

Companion executable laboratory for Chapter 1 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Demonstrates projecting linear weight updates onto the orthogonal complement
N(K0^T) = R(K0)^perp so that Delta_W K0 = 0 (exact preservation of prior keys)
while achieving exact target edits (W + Delta_W) k* = v*.
"""
from __future__ import annotations

import numpy as np


def nullspace_projector(K0: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Build orthogonal projector P = I - Q Q^T onto R(K0)^perp."""
    d_in = K0.shape[0]
    U, s, _ = np.linalg.svd(K0, full_matrices=False)
    r = int(np.sum(s > tol * float(s[0]))) if s.size > 0 else 0
    Q = U[:, :r]
    return np.eye(d_in) - Q @ Q.T


def rank1_nullspace_edit(
    W: np.ndarray, K0: np.ndarray, k_star: np.ndarray, v_star: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute minimum-Frobenius-norm rank-1 edit satisfying Delta_W K0 = 0 and (W+Delta_W) k* = v*."""
    P = nullspace_projector(K0)
    pk = P @ k_star
    denom = float(pk @ pk)
    if denom <= 1e-14:
        raise ValueError("Target key k* lies in R(K0); null-space edit is infeasible.")
    residual = v_star - W @ k_star
    delta_W = np.outer(residual, pk) / denom
    return delta_W, P


def batch_nullspace_edit(
    W: np.ndarray, K0: np.ndarray, K1: np.ndarray, V1: np.ndarray
) -> np.ndarray:
    """Compute minimum-Frobenius-norm multi-fact edit with Delta_W K0 = 0 and (W+Delta_W) K1 = V1."""
    P = nullspace_projector(K0)
    PK1 = P @ K1
    residual = V1 - W @ K1
    # Since P^2 = P = P^T, (P K1)^+ K1 = ((P K1)^T (P K1))^{-1} (P K1)^T P K1 = I
    pinv_PK1 = np.linalg.pinv(PK1)
    return residual @ pinv_PK1


def main() -> None:
    rng = np.random.default_rng(42)
    d_in, d_out, p_preserved = 64, 48, 30

    W = rng.standard_normal((d_out, d_in)) / np.sqrt(d_in)
    K0 = rng.standard_normal((d_in, p_preserved))
    k_star = rng.standard_normal(d_in)
    v_star = rng.standard_normal(d_out)

    # Null-space constrained rank-1 update
    dW_null, P = rank1_nullspace_edit(W, K0, k_star, v_star)
    W_edited = W + dW_null

    # Projector invariants: P = P^T = P^2 and P K0 = 0
    assert np.linalg.norm(P - P.T, ord="fro") < 1e-14
    assert np.linalg.norm(P @ P - P, ord="fro") < 1e-13
    assert np.linalg.norm(P @ K0, ord="fro") < 1e-13

    # Rank-1 check
    sv = np.linalg.svd(dW_null, compute_uv=False)
    assert sv[0] > 0.0 and sv[1] < 1e-13 * sv[0]

    # Exact preservation of prior keys and exact target match
    drift_null = float(np.linalg.norm(W_edited @ K0 - W @ K0, ord="fro"))
    target_err = float(np.linalg.norm(W_edited @ k_star - v_star))
    assert drift_null < 1e-12
    assert target_err < 1e-12

    # Contrast with unconstrained rank-1 update
    dW_unc = np.outer(v_star - W @ k_star, k_star) / float(k_star @ k_star)
    drift_unc = float(np.linalg.norm(dW_unc @ K0, ord="fro"))
    assert drift_unc > 0.5

    # Verify batch null-space update for 3 simultaneous target facts
    K1 = rng.standard_normal((d_in, 3))
    V1 = rng.standard_normal((d_out, 3))
    dW_batch = batch_nullspace_edit(W, K0, K1, V1)
    batch_drift = float(np.linalg.norm(dW_batch @ K0, ord="fro"))
    batch_err = float(np.linalg.norm((W + dW_batch) @ K1 - V1, ord="fro"))
    assert batch_drift < 1e-12
    assert batch_err < 1e-12

    print(
        f"[m02] Rank-1 null-space edit: target_err={target_err:.2e}, "
        f"preserved_drift={drift_null:.2e} vs unconstrained_drift={drift_unc:.2e}"
    )
    print(
        f"[m02] Batch (3-fact) null-space edit: target_err={batch_err:.2e}, "
        f"preserved_drift={batch_drift:.2e}"
    )


if __name__ == "__main__":
    main()
