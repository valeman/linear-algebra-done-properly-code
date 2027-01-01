"""Module 29 (Chapter 13): Perron-Frobenius Spectral Gap & PageRank Power-Method Convergence.

Companion executable module for Chapter 13 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Constructs a strictly positive column-stochastic Google Markov operator (with
dangling-node correction and teleportation damping alpha = 0.85), verifying the
unique positive Perron vector, the bound |lambda_2| <= alpha, and the exact
geometric convergence rate of power iteration governed by |lambda_2|.
"""
from __future__ import annotations

import numpy as np


def build_google_matrix(adj: np.ndarray, alpha: float = 0.85) -> np.ndarray:
    """Build strictly positive column-stochastic Google matrix from adjacency matrix (j -> i)."""
    n = adj.shape[0]
    out_deg = np.sum(adj, axis=0)
    P = np.zeros((n, n), dtype=float)
    d = np.zeros(n, dtype=float)
    for j in range(n):
        if out_deg[j] > 0:
            P[:, j] = adj[:, j] / out_deg[j]
        else:
            d[j] = 1.0  # dangling node
    ones = np.ones((n, 1))
    S = P + (ones @ d.reshape(1, -1)) / n
    G = alpha * S + ((1.0 - alpha) / n) * (ones @ ones.T)
    return G


def main() -> None:
    rng = np.random.default_rng(42)
    n = 25
    alpha = 0.85

    # Directed graph with two loosely coupled clusters + 2 dangling nodes (indices 23, 24)
    adj = np.zeros((n, n), dtype=float)
    for j in range(12):
        targets = rng.choice(12, size=3, replace=False)
        adj[targets, j] = 1.0
    for j in range(12, 23):
        targets = rng.choice(np.arange(12, 25), size=3, replace=False)
        adj[targets, j] = 1.0
    # Weak bridge edges between clusters so |lambda_2| is nontrivial and close to alpha
    adj[12, 0] = 1.0
    adj[0, 12] = 1.0
    np.fill_diagonal(adj, 0.0)
    adj[:, 23] = 0.0
    adj[:, 24] = 0.0

    G = build_google_matrix(adj, alpha=alpha)

    # 1. Positivity & exact column-stochasticity
    min_entry = float(np.min(G))
    col_sum_err = float(np.max(np.abs(np.sum(G, axis=0) - 1.0)))
    assert min_entry >= (1.0 - alpha) / n - 1e-15, f"Google matrix not strictly positive: {min_entry}"
    assert col_sum_err < 1e-14, f"Columns do not sum to 1: {col_sum_err}"

    # 2. Perron-Frobenius spectrum: simple lambda_1 = 1, |lambda_2| <= alpha < 1, pi > 0
    eigvals, eigvecs = np.linalg.eig(G)
    order = np.argsort(np.abs(eigvals))[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    lam1 = eigvals[0]
    lam2_abs = float(np.abs(eigvals[1]))
    assert abs(lam1 - 1.0) < 1e-13, f"Dominant eigenvalue must be 1, got {lam1}"
    assert lam2_abs <= alpha + 1e-12, f"Subdominant eigenvalue violated |lam2| <= alpha: {lam2_abs}"
    assert lam2_abs > 0.3, f"Expected nontrivial spectral gap structure, got |lam2|={lam2_abs}"

    pi = eigvecs[:, 0].real
    if pi[0] < 0.0:
        pi = -pi
    pi /= np.sum(pi)
    assert float(np.min(pi)) > 0.0, "Perron vector must be strictly positive"
    assert float(np.linalg.norm(G @ pi - pi, ord=1)) < 1e-13

    # 3. Power iteration from a localized node e_0 (maximizes projection onto cluster-2 mode)
    x = np.zeros(n)
    x[0] = 1.0
    errs: list[float] = []
    for _ in range(180):
        x = G @ x
        errs.append(float(np.linalg.norm(x - pi, ord=1)))

    final_err = errs[-1]
    assert final_err < 1e-12, f"Power iteration failed to converge: {final_err}"

    # Empirical geometric contraction rate over asymptotic window k in [20, 60]
    k1, k2 = 20, 60
    emp_rate = float((errs[k2] / errs[k1]) ** (1.0 / (k2 - k1)))
    rate_gap = abs(emp_rate - lam2_abs)
    assert rate_gap < 0.02, f"Empirical rate {emp_rate:.4f} did not match |lam2|={lam2_abs:.4f}"

    print(f"[m29] Google matrix (n={n}, alpha={alpha}): min(G)={min_entry:.4f}, |lam2|={lam2_abs:.5f} <= {alpha}")
    print(f"[m29] Power iteration: empirical_rate={emp_rate:.5f} (gap={rate_gap:.2e}), err(180)={final_err:.2e}")
    print("[m29] PASS: Perron-Frobenius positivity, spectral gap, and PageRank convergence rate verified.")


if __name__ == "__main__":
    main()
