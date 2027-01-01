"""Module 01: Four Fundamental Subspaces & Numerical SVD Rank.

Companion executable laboratory for Chapter 1 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Verifies exact orthogonality R(A^T) perp N(A) and R(A) perp N(A^T),
complementary orthogonal projector identities, and the contrast between
machine-precision rank and noise-aware numerical SVD rank under perturbation.
"""
from __future__ import annotations

import numpy as np


def analyze_fundamental_subspaces(
    A: np.ndarray, tol: float | None = None
) -> dict[str, int | float]:
    """Compute SVD bases for all four fundamental subspaces and check invariants."""
    m, n = A.shape
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    V = Vt.T
    eps = float(np.finfo(A.dtype).eps)
    if tol is None:
        tol = max(m, n) * eps * float(s[0]) if s.size > 0 else 0.0

    r = int(np.sum(s > tol))
    col_basis = U[:, :r]
    left_null_basis = U[:, r:]
    row_basis = V[:, :r]
    null_basis = V[:, r:]

    row_null_orth = float(np.linalg.norm(row_basis.T @ null_basis, ord="fro"))
    col_lnull_orth = float(np.linalg.norm(col_basis.T @ left_null_basis, ord="fro"))
    right_null_res = float(np.linalg.norm(A @ null_basis, ord="fro"))
    left_null_res = float(np.linalg.norm(A.T @ left_null_basis, ord="fro"))

    proj_domain_err = float(
        np.linalg.norm(
            row_basis @ row_basis.T + null_basis @ null_basis.T - np.eye(n), ord="fro"
        )
    )
    proj_codomain_err = float(
        np.linalg.norm(
            col_basis @ col_basis.T + left_null_basis @ left_null_basis.T - np.eye(m),
            ord="fro",
        )
    )

    return {
        "m": m,
        "n": n,
        "rank": r,
        "nullity": n - r,
        "left_nullity": m - r,
        "row_null_orth": row_null_orth,
        "col_lnull_orth": col_lnull_orth,
        "right_null_res": right_null_res,
        "left_null_res": left_null_res,
        "proj_domain_err": proj_domain_err,
        "proj_codomain_err": proj_codomain_err,
    }


def main() -> None:
    rng = np.random.default_rng(42)
    m, n, r_true = 12, 9, 5

    # Construct an exact rank-5 matrix via orthogonal factors
    Q_u, _ = np.linalg.qr(rng.standard_normal((m, m)))
    Q_v, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sigma_true = np.array([10.0, 5.0, 2.0, 1.0, 0.5])
    A0 = (Q_u[:, :r_true] * sigma_true) @ Q_v[:, :r_true].T

    exact = analyze_fundamental_subspaces(A0)
    assert exact["rank"] == r_true
    assert exact["rank"] + exact["nullity"] == n
    assert exact["rank"] + exact["left_nullity"] == m
    assert exact["row_null_orth"] < 1e-14
    assert exact["col_lnull_orth"] < 1e-14
    assert exact["right_null_res"] < 1e-13
    assert exact["left_null_res"] < 1e-13
    assert exact["proj_domain_err"] < 1e-13
    assert exact["proj_codomain_err"] < 1e-13

    # Perturb A0 by spectral-norm-normalized noise of amplitude 1e-6
    E = rng.standard_normal((m, n))
    E = E / np.linalg.norm(E, ord=2)
    noise_level = 1e-6
    A_pert = A0 + noise_level * E

    s0 = np.linalg.svd(A0, compute_uv=False)
    s_pert = np.linalg.svd(A_pert, compute_uv=False)

    # Weyl singular value perturbation bound: |s_i(A_pert) - s_i(A0)| <= ||delta A||_2
    weyl_gap = float(np.max(np.abs(s_pert - s0)))
    assert weyl_gap <= noise_level + 1e-14

    # Machine-precision rank jumps to full rank; noise-aware rank recovers r_true
    mach_res = analyze_fundamental_subspaces(A_pert)
    noise_res = analyze_fundamental_subspaces(A_pert, tol=1e-4 * float(s_pert[0]))
    assert mach_res["rank"] == min(m, n)
    assert noise_res["rank"] == r_true
    assert float(s_pert[r_true]) <= noise_level + 1e-14

    print(
        f"[m01] Exact rank={exact['rank']} (nullity={exact['nullity']}, "
        f"left_nullity={exact['left_nullity']}), "
        f"orth_err=({exact['row_null_orth']:.2e}, {exact['col_lnull_orth']:.2e})"
    )
    print(
        f"[m01] Perturbed (eps={noise_level:.0e}): machine_rank={mach_res['rank']}, "
        f"noise_aware_rank={noise_res['rank']}, "
        f"Weyl max |ds|={weyl_gap:.2e}, sigma_6={s_pert[r_true]:.2e}"
    )


if __name__ == "__main__":
    main()
