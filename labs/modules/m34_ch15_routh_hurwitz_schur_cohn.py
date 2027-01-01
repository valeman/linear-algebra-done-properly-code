"""Module 34 (Chapter 15): Routh-Hurwitz & Schur-Cohn Algebraic Stability Certificates.

Companion executable module for Chapter 15 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Implements algebraic stability certificates without polynomial root-finding:
(1) Continuous-time Hurwitz leading principal minors Delta_1..Delta_n > 0
    (catching unstable polynomials whose coefficients are all positive), and
(2) Discrete-time Schur-Cohn matrix positive definiteness and reflection-
    coefficient reduction |gamma_k| < 1 for unit-disk stability.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def hurwitz_matrix(coeffs: np.ndarray) -> np.ndarray:
    """Build the n x n Hurwitz matrix for p(s) = a_0 s^n + a_1 s^{n-1} + ... + a_n."""
    a = np.asarray(coeffs, dtype=float)
    n = len(a) - 1
    H = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            idx = 2 * j + 1 - i
            if 0 <= idx <= n:
                H[i, j] = a[idx]
    return H


def is_hurwitz_stable(coeffs: np.ndarray) -> tuple[bool, np.ndarray]:
    """Certify continuous-time stability via positivity of leading principal Hurwitz minors."""
    a = np.asarray(coeffs, dtype=float)
    if a[0] <= 0.0:
        a = -a
    H = hurwitz_matrix(a)
    n = H.shape[0]
    minors = np.array([float(np.linalg.det(H[:k, :k])) for k in range(1, n + 1)])
    stable = bool(np.all(a > 0.0) and np.all(minors > 0.0))
    return stable, minors


def schur_cohn_certificate(coeffs: np.ndarray) -> tuple[bool, float, list[float]]:
    """Certify discrete-time unit-disk stability via Schur-Cohn matrix & reflection recursion."""
    c = np.asarray(coeffs, dtype=float)
    n = len(c) - 1

    # 1. Schur-Cohn matrix S = U_0^T U_0 - U_1^T U_1 (positive definite iff all |z_i| < 1)
    U0 = sla.toeplitz(np.r_[c[0], np.zeros(n - 1)], c[:-1])
    U1 = sla.toeplitz(np.r_[c[-1], np.zeros(n - 1)], c[1:][::-1])
    S = U0.T @ U0 - U1.T @ U1
    lam_min_S = float(np.min(sla.eigvalsh(0.5 * (S + S.T))))

    # 2. Schur-Cohn polynomial degree-reduction reflection coefficients |gamma_k| < 1
    p = c.copy()
    gammas: list[float] = []
    rec_ok = True
    for _ in range(n):
        if abs(p[0]) < 1e-15:
            rec_ok = False
            break
        gamma = float(p[-1] / p[0])
        gammas.append(gamma)
        if abs(gamma) >= 1.0:
            rec_ok = False
            break
        p_rev = p[::-1]
        p = (p[0] * p - p[-1] * p_rev)[:-1]

    stable = bool(lam_min_S > 1e-12 and rec_ok)
    return stable, lam_min_S, gammas


def main() -> None:
    # 1. Continuous-time Routh-Hurwitz: stable degree-5 vs deceptive positive-coeff unstable degree-5
    roots_ct_stable = np.array([-1.0, -2.0 + 2.0j, -2.0 - 2.0j, -0.5 + 3.0j, -0.5 - 3.0j])
    p_ct_stable = np.poly(roots_ct_stable).real
    ok_ct_s, minors_s = is_hurwitz_stable(p_ct_stable)
    assert ok_ct_s, f"Stable polynomial failed Hurwitz test: minors={minors_s}"
    assert float(np.max(np.roots(p_ct_stable).real)) < 0.0

    # All coefficients positive yet has RHP roots 0.2 +- 2i
    roots_ct_unstable = np.array([-3.0, -2.0, -1.0, 0.2 + 2.0j, 0.2 - 2.0j])
    p_ct_unstable = np.poly(roots_ct_unstable).real
    assert bool(np.all(p_ct_unstable > 0.0)), "Unstable test polynomial should have all positive coefficients"
    ok_ct_u, minors_u = is_hurwitz_stable(p_ct_unstable)
    assert not ok_ct_u, f"Hurwitz test failed to catch RHP roots: minors={minors_u}"
    assert float(np.min(minors_u)) < 0.0

    # 2. Discrete-time Schur-Cohn: stable (all |z| < 1) vs unstable (one root pair at |z| = 1.05)
    roots_dt_stable = np.array([0.4, -0.6, 0.7 * np.exp(1j * 0.9), 0.7 * np.exp(-1j * 0.9)])
    p_dt_stable = np.poly(roots_dt_stable).real
    ok_dt_s, lam_min_s, gammas_s = schur_cohn_certificate(p_dt_stable)
    assert ok_dt_s and lam_min_s > 0.0, f"Stable DT polynomial failed Schur-Cohn: lam_min={lam_min_s}"
    assert all(abs(g) < 1.0 for g in gammas_s)

    roots_dt_unstable = np.array([0.4, -0.5, 1.05 * np.exp(1j * 0.8), 1.05 * np.exp(-1j * 0.8)])
    p_dt_unstable = np.poly(roots_dt_unstable).real
    ok_dt_u, lam_min_u, _ = schur_cohn_certificate(p_dt_unstable)
    assert not ok_dt_u and lam_min_u < 0.0, f"Unstable DT polynomial bypassed Schur-Cohn: lam_min={lam_min_u}"

    # 3. Verify random batch of 20 polynomials against exact root locations (0 discrepancies)
    rng = np.random.default_rng(42)
    for _ in range(20):
        # Random real roots strictly bounded away from stability boundaries
        r_ct = rng.uniform(-2.5, 0.4, size=4)
        r_ct = np.where(np.abs(r_ct) < 0.05, -0.2, r_ct)
        p_ct = np.poly(r_ct).real
        pred_ct, _ = is_hurwitz_stable(p_ct)
        assert pred_ct == bool(np.all(r_ct < 0.0))

        r_dt = rng.uniform(-1.15, 1.15, size=4)
        r_dt = np.where(np.abs(np.abs(r_dt) - 1.0) < 0.04, 0.85 * np.sign(r_dt), r_dt)
        p_dt = np.poly(r_dt).real
        pred_dt, _, _ = schur_cohn_certificate(p_dt)
        assert pred_dt == bool(np.all(np.abs(r_dt) < 1.0))

    print(f"[m34] Routh-Hurwitz: stable_min_minor={float(np.min(minors_s)):.2f} > 0, deceptive_unstable_min_minor={float(np.min(minors_u)):.2f} < 0")
    print(f"[m34] Schur-Cohn: stable_lam_min={lam_min_s:.4f} > 0, unstable_lam_min={lam_min_u:.4f} < 0")
    print("[m34] PASS: Routh-Hurwitz and Schur-Cohn certificates match root stability 100%.")


if __name__ == "__main__":
    main()
