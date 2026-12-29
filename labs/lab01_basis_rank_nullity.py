"""Lab 01: Basis Changes, Coordinate Isomorphism & Rank-Nullity Verification.

Companion executable laboratory for Chapter 1 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import numpy as np
import sympy as sp


def change_of_basis_matrix(A_std: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Compute [T]_B = P^{-1} A_std P using a linear solve (never explicit inv)."""
    return np.linalg.solve(P, A_std @ P)


def verify_functoriality_symbolic() -> dict[str, bool]:
    """Symbolically verify [S o T] = [S][T] and similarity [T]_B' = P^{-1}[T]_B P."""
    S = sp.Matrix([[2, -1, 3], [0, 4, 1], [-1, 2, 5]])
    T = sp.Matrix([[1, 2, 0], [-2, 1, 3], [4, 0, -1]])
    P = sp.Matrix([[1, 1, 0], [0, 1, 1], [1, 0, 2]])
    x = sp.Matrix([sp.Symbol("x1"), sp.Symbol("x2"), sp.Symbol("x3")])

    # Composition: (S @ T) * x == S * (T * x)
    comp_ok = sp.simplify((S * T) * x - S * (T * x)) == sp.zeros(3, 1)

    # Coordinate diagram commutativity: P * ([T]_B * coords) == T * (P * coords)
    T_B = P.inv() * T * P
    coords = P.inv() * x
    commute_ok = sp.simplify(P * (T_B * coords) - T * x) == sp.zeros(3, 1)

    # Similarity preserves trace and determinant identically
    inv_ok = (T.trace() == T_B.trace()) and (T.det() == T_B.det())

    return {
        "composition": bool(comp_ok),
        "diagram_commutes": bool(commute_ok),
        "invariants_preserved": bool(inv_ok),
    }


def adapted_basis_example() -> dict[str, np.ndarray | float]:
    """Demonstrate how an adapted basis reveals invariant-subspace structure.

    Constructs an exact operator A_std = P B_adapted P^{-1} on R^3 with
    P = [[1, 1, 0], [0, 1, 1], [1, 0, 2]] and block-diagonal
    B_adapted = diag(3, [[2, 1], [0, 2]]).
    """
    P = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 2.0]])
    B_adapted = np.array([[3.0, 0.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 2.0]])
    A_std = P @ B_adapted @ np.linalg.inv(P)
    B_recovered = change_of_basis_matrix(A_std, P)
    err = float(np.linalg.norm(B_recovered - B_adapted, ord=np.inf))
    return {
        "P": P,
        "A_std": A_std,
        "B_adapted": B_adapted,
        "B_recovered": B_recovered,
        "max_error": err,
    }


def verify_fundamental_subspaces(A: np.ndarray, tol: float | None = None) -> dict[str, int | float | bool]:
    """Compute numerical dimensions and verify orthogonality of the four subspaces (real or complex A).

    Uses the working precision of the returned singular values (e.g., binary32 for float32/complex64,
    binary64 for float64/complex128) for the default rank threshold. Reports both original-matrix
    null residuals (against A) and truncated rank-r model null residuals (against A_r) separately
    from the basis dimension-count identity.
    """
    m, n = A.shape
    U, s, Vh = np.linalg.svd(A, full_matrices=True)
    eps = float(np.finfo(s.dtype).eps)
    s0 = float(s[0]) if len(s) > 0 else 0.0
    if tol is None:
        tol = max(m, n) * eps * s0
    r = int(np.sum(s > tol))

    col_basis = U[:, :r]
    left_null_basis = U[:, r:]
    row_basis = Vh[:r, :].conj().T
    null_basis = Vh[r:, :].conj().T

    # Orthogonality checks: im(A^H) perp N(A), C(A) perp N(A^H)
    orth_domain = (
        float(np.linalg.norm(row_basis.conj().T @ null_basis, ord=np.inf))
        if (r > 0 and n - r > 0)
        else 0.0
    )
    orth_codomain = (
        float(np.linalg.norm(col_basis.conj().T @ left_null_basis, ord=np.inf))
        if (r > 0 and m - r > 0)
        else 0.0
    )
    # Residuals against the original matrix A (can reach O(tol) if tol discards nonzero modes)
    null_residual = (
        float(np.linalg.norm(A @ null_basis, ord=np.inf)) if (n - r > 0) else 0.0
    )
    left_null_residual = (
        float(np.linalg.norm(A.conj().T @ left_null_basis, ord=np.inf)) if (m - r > 0) else 0.0
    )
    # Residuals against the chosen rank-r truncated model A_r = U[:, :r] diag(s[:r]) Vh[:r, :]
    A_r = (col_basis * s[:r]) @ Vh[:r, :] if r > 0 else np.zeros((m, n), dtype=U.dtype)
    truncated_null_residual = (
        float(np.linalg.norm(A_r @ null_basis, ord=np.inf)) if (n - r > 0) else 0.0
    )
    truncated_left_null_residual = (
        float(np.linalg.norm(A_r.conj().T @ left_null_basis, ord=np.inf)) if (m - r > 0) else 0.0
    )
    dim_identity = (
        (row_basis.shape[1] + null_basis.shape[1] == n)
        and (col_basis.shape[1] + left_null_basis.shape[1] == m)
    )
    if s0 == 0.0:
        rel_null_residual = 0.0 if null_residual == 0.0 else float("inf")
        rel_left_null_residual = 0.0 if left_null_residual == 0.0 else float("inf")
        residuals_ok = (null_residual == 0.0) and (left_null_residual == 0.0)
    else:
        rel_null_residual = null_residual / s0
        rel_left_null_residual = left_null_residual / s0
        rel_thresh = 100.0 * max(m, n) * eps
        residuals_ok = (rel_null_residual <= rel_thresh) and (rel_left_null_residual <= rel_thresh)
    rank_nullity_holds = dim_identity and residuals_ok

    return {
        "m": m,
        "n": n,
        "rank": r,
        "nullity": n - r,
        "left_nullity": m - r,
        "dimension_identity_holds": dim_identity,
        "rank_nullity_holds": rank_nullity_holds,
        "orth_domain_err": orth_domain,
        "orth_codomain_err": orth_codomain,
        "null_residual": null_residual,
        "left_null_residual": left_null_residual,
        "rel_null_residual": rel_null_residual,
        "rel_left_null_residual": rel_left_null_residual,
        "truncated_null_residual": truncated_null_residual,
        "truncated_left_null_residual": truncated_left_null_residual,
    }


def symbolic_rank_nullity_exact() -> dict[str, int | bool]:
    """Verify rank-nullity over exact rationals Q via SymPy RREF."""
    A = sp.Matrix(
        [
            [1, 2, -1, 3, 2],
            [2, 4, 1, 0, 7],
            [3, 6, 0, 3, 9],
            [-1, -2, 4, -9, 1],
        ]
    )
    rref_mat, pivots = A.rref()
    null_vecs = A.nullspace()
    col_vecs = A.columnspace()
    r = len(pivots)
    nullity = len(null_vecs)
    n = A.cols
    all_zero = all(A * v == sp.zeros(A.rows, 1) for v in null_vecs)
    return {
        "rows": A.rows,
        "cols": n,
        "rank": r,
        "nullity": nullity,
        "colspace_dim": len(col_vecs),
        "rank_nullity_exact": (r + nullity == n) and (len(col_vecs) == r) and all_zero,
    }


def numerical_rank_perturbation_study(
    m: int = 20, n: int = 15, true_rank: int = 6, seed: int = 42
) -> dict[str, object]:
    """Measure singular value spectra under controlled perturbations delta."""
    rng = np.random.default_rng(seed)
    U_raw, _ = np.linalg.qr(rng.standard_normal((m, true_rank)))
    V_raw, _ = np.linalg.qr(rng.standard_normal((n, true_rank)))
    sigmas = np.geomspace(10.0, 0.5, true_rank)
    A0 = (U_raw * sigmas) @ V_raw.T
    E = rng.standard_normal((m, n))
    E /= np.linalg.norm(E, 2)

    deltas = [0.0, 1e-14, 1e-13, 1e-8, 1e-3]
    spectra: dict[float, np.ndarray] = {}
    ranks_std_tol: dict[float, int] = {}
    for delta in deltas:
        A_pert = A0 + delta * E
        s = np.linalg.svd(A_pert, compute_uv=False)
        tol = max(m, n) * np.finfo(float).eps * s[0]
        spectra[delta] = s
        ranks_std_tol[delta] = int(np.sum(s > tol))
    return {"true_rank": true_rank, "spectra": spectra, "ranks_std_tol": ranks_std_tol}


def transformer_attention_head_rank_study(
    d_model: int = 128, d_head: int = 16, n_heads: int = 8, seed: int = 7
) -> dict[str, int | float | bool]:
    """Verify the low-rank attention bottleneck rank(W_Q W_K^T) <= d_head and multi-head sum rank.

    In a Transformer layer with embedding dimension d_model and head dimension d_head << d_model,
    each attention head computes a bilinear scoring operator W_Q W_K^T in R^{d_model x d_model}
    whose rank is strictly capped at d_head by Sylvester's rank inequality. Summing across
    h = d_model / d_head heads with generically independent query and key projections can attain
    full aggregate rank d_model (whereas aligned query or key subspaces can still collapse the sum
    to lower rank). The sequence-length logit-matrix bottleneck check evaluates a fresh single head.
    """
    rng = np.random.default_rng(seed)
    single_head_ranks: list[int] = []
    combined = np.zeros((d_model, d_model), dtype=float)
    for _ in range(n_heads):
        W_Q = rng.standard_normal((d_model, d_head)) / np.sqrt(d_model)
        W_K = rng.standard_normal((d_model, d_head)) / np.sqrt(d_model)
        B_h = W_Q @ W_K.T
        single_head_ranks.append(int(np.linalg.matrix_rank(B_h)))
        combined += B_h

    combined_rank = int(np.linalg.matrix_rank(combined))
    # Sequence-length L > d_head logit-matrix rank bottleneck: S = X W_Q W_K^T X^T / sqrt(d_head)
    seq_len = 64
    X_seq = rng.standard_normal((seq_len, d_model)) / np.sqrt(d_model)
    W_Q0 = rng.standard_normal((d_model, d_head)) / np.sqrt(d_model)
    W_K0 = rng.standard_normal((d_model, d_head)) / np.sqrt(d_model)
    S_logits = (X_seq @ W_Q0) @ (X_seq @ W_K0).T / np.sqrt(d_head)
    logit_rank = int(np.linalg.matrix_rank(S_logits))
    return {
        "d_model": d_model,
        "d_head": d_head,
        "n_heads": n_heads,
        "max_single_head_rank": max(single_head_ranks),
        "combined_rank": combined_rank,
        "bottleneck_bound_holds": all(r <= d_head for r in single_head_ranks),
        "seq_len": seq_len,
        "logit_matrix_rank": logit_rank,
        "logit_bottleneck_holds": logit_rank <= d_head,
    }


def verify_affine_barycentric_and_fredholm() -> dict[str, float]:
    """Verify homogeneous affine lifting, barycentric equivariance, and Kronecker-Capelli / Fredholm."""
    rng = np.random.default_rng(101)
    A = rng.normal(size=(4, 3))
    b_shift = rng.normal(size=(4,))
    # Homogeneous lifting of T(x) = A x + b_shift
    H = np.block([[A, b_shift[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
    verts = rng.normal(size=(3, 4))  # 4 points in R^3
    lam = np.array([0.15, 0.35, 0.30, 0.20])  # barycentric weights summing to 1
    x_bary = verts @ lam
    t_direct = A @ x_bary + b_shift
    t_homog = (H @ np.append(x_bary, 1.0))[:4]
    t_bary_img = (A @ verts + b_shift[:, None]) @ lam
    affine_lift_err = float(np.linalg.norm(t_direct - t_homog))
    bary_equiv_err = float(np.linalg.norm(t_direct - t_bary_img))

    # Kronecker-Capelli & Fredholm alternative on rank-2 4x3 matrix
    M = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 2.0], [1.0, 3.0, 5.0]])
    y_in = M @ np.array([1.0, -2.0, 0.5])
    U, s, _ = np.linalg.svd(M, full_matrices=True)
    r = int(np.sum(s > 1e-12))
    U_null_T = U[:, r:]  # basis of N(M^T)
    y_out = y_in + U_null_T[:, 0]  # nonzero component in N(M^T)
    rank_M = int(np.linalg.matrix_rank(M))
    rank_in = int(np.linalg.matrix_rank(np.column_stack([M, y_in])))
    rank_out = int(np.linalg.matrix_rank(np.column_stack([M, y_out])))
    fredholm_in_orth = float(np.linalg.norm(U_null_T.T @ y_in))
    fredholm_out_proj = float(np.linalg.norm(U_null_T.T @ y_out))
    return {
        "affine_lift_err": affine_lift_err,
        "bary_equiv_err": bary_equiv_err,
        "rank_M": float(rank_M),
        "rank_aug_consistent": float(rank_in),
        "rank_aug_inconsistent": float(rank_out),
        "fredholm_in_orth": fredholm_in_orth,
        "fredholm_out_proj": fredholm_out_proj,
    }


if __name__ == "__main__":
    print("=== Lab 01: Basis Changes & Rank-Nullity ===")
    print("Symbolic functoriality:", verify_functoriality_symbolic())
    ex = adapted_basis_example()
    print(f"Adapted basis recovery max error: {ex['max_error']:.2e}")
    print("Symbolic exact rank-nullity:", symbolic_rank_nullity_exact())
    A_num = np.array(
        [
            [1.0, 2.0, -1.0, 3.0, 2.0],
            [2.0, 4.0, 1.0, 0.0, 7.0],
            [3.0, 6.0, 0.0, 3.0, 9.0],
            [-1.0, -2.0, 4.0, -9.0, 1.0],
        ]
    )
    print("Fundamental subspaces:", verify_fundamental_subspaces(A_num))
    pert = numerical_rank_perturbation_study()
    print("Perturbed numerical ranks (std tol):", pert["ranks_std_tol"])
    print("Transformer attention head rank:", transformer_attention_head_rank_study())
    print("Affine/Barycentric & Fredholm:", verify_affine_barycentric_and_fredholm())
