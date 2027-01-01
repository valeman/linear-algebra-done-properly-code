"""Module 33 (Chapter 14): Davis-Kahan sin(Theta) Eigenvector Subspace Perturbation Bound.

Companion executable module for Chapter 14 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Verifies the Davis-Kahan sin(Theta) theorem in both spectral and Frobenius norms
across varying spectral gaps delta, checks exact canonical-angle geometry
(sin^2 + cos^2 = 1 and projector distance identity), and demonstrates tightness
under worst-case boundary-mode coupling.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def canonical_sin_theta(V1: np.ndarray, V1_tilde: np.ndarray, V2: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Compute canonical angle sines between span(V1) and span(V1_tilde) and verify identities."""
    cos_vals = np.clip(sla.svdvals(V1.T @ V1_tilde), 0.0, 1.0)
    sin_vals = sla.svdvals(V2.T @ V1_tilde)

    # Exact Pythagorean identity: sorted cos^2 + reverse-sorted sin^2 = 1
    pyth_err = float(np.max(np.abs(np.sort(cos_vals**2) + np.sort(sin_vals**2)[::-1] - 1.0)))
    assert pyth_err < 1e-13, f"Canonical angle Pythagorean identity violated: {pyth_err}"

    # Exact projector norm identity: ||P1 - P1_tilde||_2 = ||sin Theta||_2
    P1 = V1 @ V1.T
    P1_tilde = V1_tilde @ V1_tilde.T
    proj_dist_2 = float(np.linalg.norm(P1 - P1_tilde, ord=2))
    sin_norm_2 = float(np.max(sin_vals))
    sin_norm_F = float(np.linalg.norm(sin_vals))
    assert abs(proj_dist_2 - sin_norm_2) < 1e-12, f"Projector distance mismatch: {proj_dist_2} vs {sin_norm_2}"

    return sin_vals, sin_norm_2, sin_norm_F


def main() -> None:
    rng = np.random.default_rng(42)
    n, k = 10, 3
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V1 = Q[:, :k]
    V2 = Q[:, k:]

    eps = 0.01
    gaps = [4.0, 1.0, 0.25, 0.05]
    max_ratio_random = 0.0

    # 1. Sweep spectral gaps with random symmetric perturbations of fixed spectral norm eps
    for delta in gaps:
        top_eigs = np.array([10.0, 8.5, 7.0])
        bot_eigs = 7.0 - delta - np.linspace(0.0, 3.0, n - k)
        lam = np.concatenate([top_eigs, bot_eigs])
        A = Q @ np.diag(lam) @ Q.T

        for _ in range(15):
            G = rng.standard_normal((n, n))
            E = 0.5 * (G + G.T)
            E = eps * E / float(np.linalg.norm(E, ord=2))
            A_tilde = A + E

            lam_t, Q_t = sla.eigh(A_tilde)
            lam_t = lam_t[::-1]
            Q_t = Q_t[:, ::-1]
            V1_t = Q_t[:, :k]

            _, sin_2, sin_F = canonical_sin_theta(V1, V1_t, V2)
            # Exact gap between perturbed top-k eigenvalues and unperturbed bottom eigenvalues
            delta_hat = float(np.min(lam_t[:k]) - np.max(lam[k:]))
            assert delta_hat > 0.0

            bound_2 = float(np.linalg.norm(E @ V1_t, ord=2)) / delta_hat
            bound_F = float(np.linalg.norm(E @ V1_t, ord="fro")) / delta_hat

            assert sin_2 <= bound_2 + 1e-13, f"Davis-Kahan spectral bound violated: {sin_2} > {bound_2}"
            assert sin_F <= bound_F + 1e-13, f"Davis-Kahan Frobenius bound violated: {sin_F} > {bound_F}"
            max_ratio_random = max(max_ratio_random, sin_2 / bound_2)

    # 2. Worst-case boundary-mode coupling E = eps (v_k v_{k+1}^T + v_{k+1} v_k^T) saturates the bound
    delta_tight = 0.25
    lam_tight = np.concatenate([np.array([10.0, 8.5, 7.0]), 7.0 - delta_tight - np.linspace(0.0, 3.0, n - k)])
    A_tight = Q @ np.diag(lam_tight) @ Q.T
    vk = Q[:, k - 1]
    vk1 = Q[:, k]
    E_worst = eps * (np.outer(vk, vk1) + np.outer(vk1, vk))

    lam_w, Q_w = sla.eigh(A_tight + E_worst)
    lam_w = lam_w[::-1]
    Q_w = Q_w[:, ::-1]
    V1_w = Q_w[:, :k]

    _, sin_w, _ = canonical_sin_theta(V1, V1_w, V2)
    delta_hat_w = float(np.min(lam_w[:k]) - np.max(lam_tight[k:]))
    bound_w = float(np.linalg.norm(E_worst @ V1_w, ord=2)) / delta_hat_w
    tightness = sin_w / bound_w

    assert sin_w <= bound_w + 1e-13
    assert tightness > 0.98, f"Expected near-exact bound saturation, got tightness={tightness}"

    print(f"[m33] Davis-Kahan sweep ({len(gaps)} gaps x 15 trials): 100% bounds satisfied, max_random_ratio={max_ratio_random:.4f}")
    print(f"[m33] Worst-case boundary coupling (delta={delta_tight}, eps={eps}): sin(theta)={sin_w:.5f}, bound={bound_w:.5f}, tightness={tightness:.4f}")
    print("[m33] PASS: Davis-Kahan sin(Theta) spectral/Frobenius bounds and sharpness verified.")


if __name__ == "__main__":
    main()
