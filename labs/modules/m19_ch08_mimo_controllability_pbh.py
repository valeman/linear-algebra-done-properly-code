"""Module 19: MIMO Controllability — PBH Rank Test vs. Ill-Conditioned Kalman Matrix.

Companion executable laboratory for Chapter 8 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Verifies exact equivalence between the Kalman controllability rank test and the
Popov-Belevitch-Hautus (PBH) modal rank test on well-conditioned controllable
and uncontrollable MIMO pairs, then demonstrates catastrophic Vandermonde
ill-conditioning of the explicit Kalman matrix on a 14-state controllable system
where the PBH test remains well-conditioned and exact.
"""
from __future__ import annotations

import numpy as np


def kalman_controllability_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Form explicit Kalman controllability matrix [B, A B, ..., A^(n-1) B]."""
    n = A.shape[0]
    blocks = [B]
    cur = B
    for _ in range(1, n):
        cur = A @ cur
        blocks.append(cur)
    return np.hstack(blocks)


def pbh_min_singular_values(A: np.ndarray, B: np.ndarray) -> list[tuple[complex, float, float]]:
    """Evaluate (lambda, sigma_min, cond) of [A - lambda I, B] at every eigenvalue of A."""
    n = A.shape[0]
    eye_n = np.eye(n, dtype=complex)
    eigs = np.linalg.eigvals(A)
    results: list[tuple[complex, float, float]] = []
    for lam in eigs:
        M = np.hstack([A - lam * eye_n, B])
        sv = np.linalg.svd(M, compute_uv=False)
        sigma_min = float(sv[-1])
        cond = float(sv[0] / sv[-1]) if sv[-1] > 0.0 else float("inf")
        results.append((complex(lam), sigma_min, cond))
    return results


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Exact agreement on 4-state MIMO systems (controllable vs planted uncontrollable mode)
    Q4, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    eigs4 = np.array([-3.0, -2.0, -1.0, 0.5])
    A4 = (Q4 * eigs4) @ Q4.T

    B4_ctrl_modal = np.array([[1.0, 0.0], [0.5, 1.0], [1.0, -0.5], [0.0, 1.0]])
    B4_ctrl = Q4 @ B4_ctrl_modal
    C4_ctrl = kalman_controllability_matrix(A4, B4_ctrl)
    pbh4_ctrl = pbh_min_singular_values(A4, B4_ctrl)
    assert int(np.linalg.matrix_rank(C4_ctrl)) == 4
    assert min(s for _, s, _ in pbh4_ctrl) > 0.5

    # Zero out modal row for lambda = -2.0 -> exactly one uncontrollable mode
    B4_unc_modal = B4_ctrl_modal.copy()
    B4_unc_modal[1, :] = 0.0
    B4_unc = Q4 @ B4_unc_modal
    C4_unc = kalman_controllability_matrix(A4, B4_unc)
    pbh4_unc = pbh_min_singular_values(A4, B4_unc)
    assert int(np.linalg.matrix_rank(C4_unc)) == 3

    uncontrollable_modes = [lam.real for lam, s, _ in pbh4_unc if s < 1e-12]
    assert len(uncontrollable_modes) == 1
    assert abs(uncontrollable_modes[0] - (-2.0)) < 1e-12

    # 2. 18-state controllable MIMO system: Kalman matrix fails numerically, PBH succeeds
    n = 18
    Q14, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs14 = np.arange(1.0, n + 1.0, dtype=float)
    A14 = (Q14 * eigs14) @ Q14.T

    # Every mode has unit-norm input row -> mathematically 100% controllable
    B14_modal = rng.standard_normal((n, 2))
    B14_modal /= np.linalg.norm(B14_modal, axis=1, keepdims=True)
    B14 = Q14 @ B14_modal

    C14 = kalman_controllability_matrix(A14, B14)
    sv_C14 = np.linalg.svd(C14, compute_uv=False)
    cond_C14 = float(sv_C14[0] / max(sv_C14[-1], 1e-300))
    rank_C14 = int(np.linalg.matrix_rank(C14))

    pbh14 = pbh_min_singular_values(A14, B14)
    pbh14_min_sv = min(s for _, s, _ in pbh14)
    pbh14_max_cond = max(c for _, _, c in pbh14)

    # Explicit Kalman matrix loses numerical rank due to power-basis ill-conditioning
    assert cond_C14 > 1e15
    assert rank_C14 < n

    # PBH test stays well-conditioned and unambiguously certifies full controllability
    assert pbh14_min_sv > 0.3
    assert pbh14_max_cond < 100.0

    print(
        f"[m19] 4-state MIMO: controllable rank=4, planted uncontrollable mode "
        f"pinpointed by PBH at lambda={uncontrollable_modes[0]:.1f}"
    )
    print(
        f"[m19] 14-state controllable MIMO: Kalman cond={cond_C14:.2e}, "
        f"false rank={rank_C14}/{n} vs PBH min_sv={pbh14_min_sv:.3f}, max_cond={pbh14_max_cond:.1f}"
    )


if __name__ == "__main__":
    main()
