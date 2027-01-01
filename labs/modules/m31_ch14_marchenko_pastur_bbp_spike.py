"""Module 31 (Chapter 14): Marchenko-Pastur Bulk Edges & BBP Spiked Covariance Phase Transition.

Companion executable module for Chapter 14 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Verifies the Marchenko-Pastur bulk edges lambda_+- = sigma^2 (1 +- sqrt(gamma))^2
and spectral moments for high-dimensional sample covariance matrices, alongside
the Baik-Ben Arous-Peche (BBP) phase transition for supercritical vs. subcritical
rank-1 signal spikes.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def main() -> None:
    rng = np.random.default_rng(42)
    p, n = 300, 1200
    gamma = p / n  # 0.25
    sigma2 = 1.0
    lam_minus = sigma2 * (1.0 - np.sqrt(gamma)) ** 2  # 0.25
    lam_plus = sigma2 * (1.0 + np.sqrt(gamma)) ** 2   # 2.25

    # 1. Pure isotropic noise bulk: X in R^{n x p}, S = (1/n) X^T X
    X_noise = rng.standard_normal((n, p))
    svals_noise = sla.svdvals(X_noise)
    eigs_noise = (svals_noise**2) / n

    emp_min = float(eigs_noise[-1])
    emp_max = float(eigs_noise[0])
    m1 = float(np.mean(eigs_noise))
    m2 = float(np.mean(eigs_noise**2))

    assert abs(emp_min - lam_minus) < 0.08, f"Lower bulk edge mismatch: {emp_min} vs {lam_minus}"
    assert abs(emp_max - lam_plus) < 0.18, f"Upper bulk edge mismatch: {emp_max} vs {lam_plus}"
    assert abs(m1 - sigma2) < 0.04, f"First MP moment mismatch: {m1}"
    assert abs(m2 - sigma2**2 * (1.0 + gamma)) < 0.08, f"Second MP moment mismatch: {m2}"

    # 2. Supercritical BBP spike: ell = 2.0 > ell_c = sqrt(gamma) = 0.5
    ell_c = float(np.sqrt(gamma))
    ell_sup = 2.0
    u = rng.standard_normal(p)
    u /= np.linalg.norm(u)

    # Generate X_sup with population covariance I + ell_sup * u u^T
    # Factor: (I + ell u u^T)^{1/2} = I + (sqrt(1 + ell) - 1) u u^T
    Z = rng.standard_normal((n, p))
    X_sup = Z + (np.sqrt(1.0 + ell_sup) - 1.0) * np.outer(Z @ u, u)
    _, s_sup, Vt_sup = sla.svd(X_sup, full_matrices=False)
    eigs_sup = (s_sup**2) / n
    v1_sup = Vt_sup[0]

    lam_bbp_theory = (1.0 + ell_sup) * (1.0 + gamma / ell_sup)  # 3.375
    align_theory = (1.0 - gamma / (ell_sup**2)) / (1.0 + gamma / ell_sup)  # 5/6 = 0.8333
    emp_align_sup = float((v1_sup @ u) ** 2)

    assert eigs_sup[0] > 1.0 + ell_sup, "Supercritical sample spike must be inflated above population 1 + ell"
    assert abs(eigs_sup[0] - lam_bbp_theory) < 0.25, f"BBP spike {eigs_sup[0]:.3f} vs theory {lam_bbp_theory:.3f}"
    assert abs(eigs_sup[1] - lam_plus) < 0.20, f"Second eigenvalue should sit near bulk edge {lam_plus}: {eigs_sup[1]}"
    assert abs(emp_align_sup - align_theory) < 0.08, f"BBP alignment {emp_align_sup:.3f} vs theory {align_theory:.3f}"

    # 3. Subcritical spike: ell_sub = 0.25 < ell_c = 0.5 (buried in MP bulk)
    ell_sub = 0.25
    X_sub = Z + (np.sqrt(1.0 + ell_sub) - 1.0) * np.outer(Z @ u, u)
    _, s_sub, Vt_sub = sla.svd(X_sub, full_matrices=False)
    eigs_sub = (s_sub**2) / n
    emp_align_sub = float((Vt_sub[0] @ u) ** 2)

    assert abs(eigs_sub[0] - lam_plus) < 0.25, f"Subcritical spike should remain near bulk edge: {eigs_sub[0]}"
    assert emp_align_sub < 0.15, f"Subcritical eigenvector should have near-zero overlap, got {emp_align_sub}"

    print(f"[m31] MP bulk (gamma={gamma:.2f}): edges=[{emp_min:.3f}, {emp_max:.3f}] vs theory [{lam_minus:.3f}, {lam_plus:.3f}]")
    print(f"[m31] Supercritical BBP (ell={ell_sup}>ell_c={ell_c:.2f}): lam1={eigs_sup[0]:.3f} (theory {lam_bbp_theory:.3f}), |<v1,u>|^2={emp_align_sup:.3f} (theory {align_theory:.3f})")
    print(f"[m31] Subcritical (ell={ell_sub}<ell_c): lam1={eigs_sub[0]:.3f}, |<v1,u>|^2={emp_align_sub:.4f} -> PASS.")


if __name__ == "__main__":
    main()
