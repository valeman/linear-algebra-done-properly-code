"""Module 11: Graph Laplacian Propagation & GNN Dirichlet Energy Oversmoothing.

Companion executable laboratory for Chapter 4 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Compares unnormalized and symmetric normalized graph Laplacians, verifies the
exact quadratic-form Dirichlet energy identities, and proves exponential
oversmoothing decay of Dirichlet energy under repeated normalized GCN
propagation X^(t+1) = A_tilde X^(t).
"""
from __future__ import annotations

import numpy as np


def build_irregular_connected_graph(n: int = 24) -> np.ndarray:
    """Build a deterministic connected, non-bipartite, non-regular undirected graph."""
    A = np.zeros((n, n), dtype=float)
    # 6-regular circulant base with triangles (guarantees connectivity & non-bipartiteness)
    for i in range(n):
        for step in (1, 2, 5):
            j = (i + step) % n
            A[i, j] = 1.0
            A[j, i] = 1.0
    # Add irregular chords so node degrees vary (distinguishing L from L_sym)
    for u, v in ((0, 8), (0, 12), (3, 14), (7, 19), (11, 21), (15, 23)):
        A[u, v] = 1.0
        A[v, u] = 1.0
    np.fill_diagonal(A, 0.0)
    return A


def edge_dirichlet_unnormalized(A: np.ndarray, X: np.ndarray) -> float:
    """Compute (1/2) sum_{i,j} A_ij ||x_i - x_j||_2^2 directly over edges."""
    n = A.shape[0]
    total = 0.0
    for i in range(n):
        for j in range(n):
            if A[i, j] != 0.0:
                diff = X[i] - X[j]
                total += A[i, j] * float(diff @ diff)
    return 0.5 * total


def edge_dirichlet_normalized(A: np.ndarray, deg: np.ndarray, X: np.ndarray) -> float:
    """Compute (1/2) sum_{i,j} A_ij ||x_i/sqrt(d_i) - x_j/sqrt(d_j)||_2^2 over edges."""
    n = A.shape[0]
    inv_sqrt_d = 1.0 / np.sqrt(deg)
    total = 0.0
    for i in range(n):
        for j in range(n):
            if A[i, j] != 0.0:
                diff = X[i] * inv_sqrt_d[i] - X[j] * inv_sqrt_d[j]
                total += A[i, j] * float(diff @ diff)
    return 0.5 * total


def main() -> None:
    rng = np.random.default_rng(42)
    n, feat_dim = 24, 4
    A = build_irregular_connected_graph(n)
    deg = np.sum(A, axis=1)
    assert np.std(deg) > 0.0  # Non-regular graph

    D = np.diag(deg)
    L = D - A
    inv_sqrt_deg = 1.0 / np.sqrt(deg)
    L_sym = np.eye(n) - (inv_sqrt_deg[:, None] * A) * inv_sqrt_deg[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)

    # 1. Spectral checks on L and L_sym
    eigs_L, U_L = np.linalg.eigh(L)
    eigs_Lsym, U_Lsym = np.linalg.eigh(L_sym)
    assert abs(eigs_L[0]) < 1e-13 and eigs_L[1] > 0.0
    assert abs(eigs_Lsym[0]) < 1e-13 and eigs_Lsym[1] > 0.0 and eigs_Lsym[-1] <= 2.0 + 1e-13

    # Nullspace eigenvectors differ: 1 for L vs D^{1/2} 1 for L_sym
    v_const = np.ones(n) / np.sqrt(n)
    v_deg = np.sqrt(deg) / np.linalg.norm(np.sqrt(deg))
    assert abs(abs(float(U_L[:, 0] @ v_const)) - 1.0) < 1e-13
    assert abs(abs(float(U_Lsym[:, 0] @ v_deg)) - 1.0) < 1e-13
    assert abs(float(v_const @ v_deg)) < 1.0 - 1e-4

    # 2. Exact Dirichlet energy quadratic-form identities
    X0 = rng.standard_normal((n, feat_dim))
    e_unnorm_quad = float(np.trace(X0.T @ L @ X0))
    e_unnorm_edge = edge_dirichlet_unnormalized(A, X0)
    e_norm_quad = float(np.trace(X0.T @ L_sym @ X0))
    e_norm_edge = edge_dirichlet_normalized(A, deg, X0)
    assert abs(e_unnorm_quad - e_unnorm_edge) < 1e-11
    assert abs(e_norm_quad - e_norm_edge) < 1e-11

    # 3. Self-loop GCN propagation A_tilde = D_tilde^{-1/2} (A + I) D_tilde^{-1/2}
    A_sl = A + np.eye(n)
    deg_sl = np.sum(A_sl, axis=1)
    inv_sqrt_sl = 1.0 / np.sqrt(deg_sl)
    A_tilde = (inv_sqrt_sl[:, None] * A_sl) * inv_sqrt_sl[None, :]
    A_tilde = 0.5 * (A_tilde + A_tilde.T)
    L_tilde = np.eye(n) - A_tilde

    mu = np.linalg.eigvalsh(A_tilde)
    # Unique dominant eigenvalue 1; spectral contraction factor gamma < 1
    assert abs(mu[-1] - 1.0) < 1e-13
    gamma = float(np.max(np.abs(mu[:-1])))
    assert gamma < 0.85

    layers = 40
    X = X0.copy()
    energies = [float(np.trace(X.T @ L_tilde @ X))]
    for _ in range(layers):
        X = A_tilde @ X
        energies.append(float(np.trace(X.T @ L_tilde @ X)))

    # Strict layerwise contraction bound: E(t+1) <= gamma^2 E(t)
    for t in range(layers):
        assert energies[t + 1] <= (gamma**2) * energies[t] + 1e-13

    decay_factor = energies[0] / max(energies[-1], 1e-30)
    assert decay_factor > 1e5

    print(
        f"[m11] Graph n={n}: lambda_2(L)={eigs_L[1]:.4f}, lambda_2(L_sym)={eigs_Lsym[1]:.4f}, "
        f"Dirichlet identity err={abs(e_norm_quad - e_norm_edge):.2e}"
    )
    print(
        f"[m11] GCN oversmoothing (gamma={gamma:.4f}): E(0)={energies[0]:.3f} -> "
        f"E({layers})={energies[-1]:.2e} ({decay_factor:.1e}x decay)"
    )


if __name__ == "__main__":
    main()
