"""Lab 13: Nonnegative Matrices, Perron-Frobenius, Attention Rank Collapse, MDP & Sinkhorn OT.

Companion executable laboratory for Chapter 13 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import sympy as sp


def verify_perron_frobenius_symbolic() -> dict[str, object]:
    """Symbolically verify Perron-Frobenius theorem on a positive 2x2 matrix and a
    3x3 primitive stochastic matrix (exact Perron root, positive eigenvector, stationary law).
    """
    # Positive symmetric-asymmetric 2x2 matrix A = [[3, 2], [1, 4]]
    # Characteristic poly: (3-lam)(4-lam) - 2 = lam^2 - 7 lam + 10 = (lam - 5)(lam - 2)
    A = sp.Matrix([[3, 2], [1, 4]])
    eigs = A.eigenvals()
    r_pf = 5
    v_pf = sp.Matrix([1, 1])  # A * [1, 1]^T = [5, 5]^T
    pf_ok = (A * v_pf == r_pf * v_pf)

    # Exact 3x3 irreducible row-stochastic Markov matrix P with P^2 > 0 (primitive)
    P = sp.Matrix(
        [
            [sp.Rational(1, 2), sp.Rational(1, 2), sp.Integer(0)],
            [sp.Rational(1, 4), sp.Rational(1, 2), sp.Rational(1, 4)],
            [sp.Integer(0), sp.Rational(1, 2), sp.Rational(1, 2)],
        ]
    )
    P2_positive = all(P[i, j] >= 0 for i in range(3) for j in range(3)) and all(
        (P * P)[i, j] > 0 for i in range(3) for j in range(3)
    )
    # Exact stationary distribution pi^T P = pi^T: pi = [1/4, 1/2, 1/4]^T
    pi = sp.Matrix([sp.Rational(1, 4), sp.Rational(1, 2), sp.Rational(1, 4)])
    stat_ok = (pi.T * P == pi.T) and (sum(pi) == 1)

    return {
        "eigs_A": sorted(int(k) for k in eigs.keys()),
        "r_pf": r_pf,
        "pf_ok": bool(pf_ok),
        "P2_positive": bool(P2_positive),
        "stat_ok": bool(stat_ok),
    }


def dobru_ergodicity_coeff(P: np.ndarray) -> float:
    """Compute Dobrushin's ergodicity coefficient tau_1(P) = 0.5 * max_{i,j} ||P_{i,:} - P_{j,:}||_1."""
    n = P.shape[0]
    tau = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = 0.5 * float(np.sum(np.abs(P[i] - P[j])))
            if d > tau:
                tau = d
    return tau


def transformer_attention_rank_collapse_study(
    n_tokens: int = 24, d_model: int = 16, n_layers: int = 30, seed: int = 42
) -> dict[str, object]:
    """Compare pure repeated self-attention (row-stochastic Markov mixing -> rank-1 collapse)
    against residual-connected attention (X <- normalize(X + 0.35 * A X)) across 30 layers.
    """
    rng = np.random.default_rng(seed)
    X0 = rng.standard_normal((n_tokens, d_model))
    X0 -= X0.mean(axis=0, keepdims=True)
    X0 /= np.linalg.norm(X0, "fro")

    def res_norm(X: np.ndarray) -> float:
        # Distance to the rank-1 token-consensus subspace 1 * mean(X)
        return float(np.linalg.norm(X - X.mean(axis=0, keepdims=True), "fro"))

    X_pure = X0.copy()
    X_res = X0.copy()
    pure_res = [res_norm(X_pure)]
    res_res = [res_norm(X_res)]
    taus: list[float] = []
    lam2s: list[float] = []

    for _ in range(n_layers):
        # Fixed-scale random Q, K projections + orthogonal value projection Wv (||Wv||_2 = 1)
        Wq = rng.standard_normal((d_model, d_model)) * 1.4
        Wk = rng.standard_normal((d_model, d_model)) * 1.4
        Wv, _ = np.linalg.qr(rng.standard_normal((d_model, d_model)))

        # Pure self-attention (A X Wv, no skip connection): row-stochastic A contracts token rows
        X_p_norm = X_pure / max(np.linalg.norm(X_pure, "fro"), 1e-12) * np.sqrt(n_tokens)
        logits = (X_p_norm @ Wq @ (X_p_norm @ Wk).T) / np.sqrt(d_model)
        logits -= logits.max(axis=1, keepdims=True)
        A = np.exp(logits)
        A /= A.sum(axis=1, keepdims=True)

        taus.append(dobru_ergodicity_coeff(A))
        ev = np.sort(np.abs(np.linalg.eigvals(A)))[::-1]
        lam2s.append(float(ev[1]))

        X_pure = A @ X_pure @ Wv
        pure_res.append(res_norm(X_pure))

        # Residual attention block (X + 0.35 A X Wv) with norm preservation: avoids rank-1 collapse
        X_r_norm = X_res / max(np.linalg.norm(X_res, "fro"), 1e-12) * np.sqrt(n_tokens)
        logits_r = (X_r_norm @ Wq @ (X_r_norm @ Wk).T) / np.sqrt(d_model)
        logits_r -= logits_r.max(axis=1, keepdims=True)
        A_r = np.exp(logits_r)
        A_r /= A_r.sum(axis=1, keepdims=True)
        X_res = X_res + 0.35 * (A_r @ X_res @ Wv)
        X_res /= np.linalg.norm(X_res, "fro")
        res_res.append(res_norm(X_res))

    return {
        "layers": list(range(n_layers + 1)),
        "pure_residual": pure_res,
        "skip_residual": res_res,
        "mean_dobrushin": float(np.mean(taus)),
        "mean_lam2": float(np.mean(lam2s)),
        "pure_final": pure_res[-1],
        "skip_final": res_res[-1],
    }


def mdp_bellman_contraction_study(n_states: int = 12, n_iters: int = 60, seed: int = 11) -> dict[str, object]:
    """Verify exact RL Bellman policy evaluation (I - gamma P) V* = r and geometric
    sup-norm contraction ||V_k - V*||_inf <= gamma^k ||V_0 - V*||_inf for gamma in {0.7, 0.9, 0.95}.
    """
    rng = np.random.default_rng(seed)
    raw = rng.exponential(scale=1.0, size=(n_states, n_states))
    P = raw / raw.sum(axis=1, keepdims=True)
    r = rng.standard_normal(n_states) + 1.0

    curves: dict[float, list[float]] = {}
    neumann_errs: dict[float, float] = {}
    for gamma in (0.7, 0.9, 0.95):
        V_star = sla.solve(np.eye(n_states) - gamma * P, r)
        V = np.zeros(n_states)
        errs = [float(np.max(np.abs(V - V_star)))]
        for _ in range(n_iters):
            V = r + gamma * (P @ V)
            errs.append(float(np.max(np.abs(V - V_star))))
        curves[gamma] = errs
        neumann_errs[gamma] = errs[-1]

    return {
        "iters": list(range(n_iters + 1)),
        "curves": curves,
        "final_errs": neumann_errs,
    }


def sinkhorn_optimal_transport_and_pagerank_study(seed: int = 7) -> dict[str, object]:
    """Verify (1) Sinkhorn-Knopp entropic OT diagonal scaling P = diag(u) K diag(v) across
    regularization eps in {0.05, 0.15, 0.5} and (2) PageRank / APPNP power iteration convergence.
    """
    rng = np.random.default_rng(seed)
    # 1) Entropic OT on 1D discrete grid (n=16 source -> m=16 target)
    n = 16
    grid = np.linspace(0.0, 1.0, n)
    C = (grid[:, None] - grid[None, :]) ** 2
    p = np.exp(-((grid - 0.3) ** 2) / 0.04)
    p /= p.sum()
    q = np.exp(-((grid - 0.72) ** 2) / 0.05)
    q /= q.sum()

    sinkhorn_curves: dict[float, list[float]] = {}
    ot_costs: dict[float, float] = {}
    n_sink = 80
    for eps in (0.05, 0.15, 0.5):
        K = np.exp(-C / eps)
        u = np.ones(n)
        v = np.ones(n)
        marg_errs: list[float] = []
        for _ in range(n_sink):
            u = p / (K @ v)
            v = q / (K.T @ u)
            P_cur = (u[:, None] * K) * v[None, :]
            err = float(np.sum(np.abs(P_cur.sum(axis=1) - p)) + np.sum(np.abs(P_cur.sum(axis=0) - q)))
            marg_errs.append(max(err, 1e-16))
        sinkhorn_curves[eps] = marg_errs
        ot_costs[eps] = float(np.sum(P_cur * C))

    # 2) PageRank / APPNP power iteration on a 25-node directed graph (with dangling node)
    m = 25
    adj = (rng.random((m, m)) < 0.18).astype(float)
    np.fill_diagonal(adj, 0.0)
    adj[-1, :] = 0.0  # deliberate dangling node
    for i in range(m):
        s = adj[i].sum()
        if s > 0:
            adj[i] /= s
        else:
            adj[i] = 1.0 / m

    alpha = 0.85
    G = alpha * adj + (1.0 - alpha) * np.full((m, m), 1.0 / m)
    # Exact stationary vector: left eigenvector for lambda = 1 via linear solve (I - alpha P^T) pi = (1-alpha)/m * 1
    pi_exact = sla.solve(np.eye(m) - alpha * adj.T, np.full(m, (1.0 - alpha) / m))
    pi_exact /= pi_exact.sum()
    evals_G = np.sort(np.abs(np.linalg.eigvals(G)))[::-1]
    lam2_G = float(evals_G[1])

    pi = np.full(m, 1.0 / m)
    pr_errs = [float(np.sum(np.abs(pi - pi_exact)))]
    for _ in range(50):
        pi = G.T @ pi
        pr_errs.append(float(np.sum(np.abs(pi - pi_exact))))

    return {
        "sinkhorn_iters": list(range(1, n_sink + 1)),
        "sinkhorn_curves": sinkhorn_curves,
        "ot_costs": ot_costs,
        "pagerank_iters": list(range(51)),
        "pagerank_errs": pr_errs,
        "pagerank_lam2": lam2_G,
        "pagerank_alpha": alpha,
    }


def verify_oscillatory_gantmacher_krein_and_farkas() -> dict[str, float]:
    """Verify Gantmacher-Krein oscillatory spectrum/sign changes & constructive Farkas certificate."""
    # 1. Strictly totally positive Cauchy matrix C_ij = 1 / (x_i + y_j)
    n = 5
    xs = np.arange(1.0, n + 1.0)
    ys = np.arange(1.0, n + 1.0)
    C = 1.0 / (xs[:, None] + ys[None, :])
    evals, evecs = np.linalg.eigh(C)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    min_gap = float(np.min(np.diff(-evals)))
    min_eval = float(evals[-1])
    sign_changes = [int(np.sum(np.diff(np.sign(evecs[:, k])) != 0)) for k in range(n)]
    sign_changes_exact = float(sign_changes == list(range(n)))

    # 2. Constructive Farkas' Lemma via closest-point projection onto cone {A x : x >= 0}
    from scipy.optimize import nnls

    A = np.array([[1.0, 2.0, 0.5], [0.5, 1.0, 1.5], [1.0, 0.5, 2.0]])
    b_out = np.array([-1.0, 2.0, -0.5])
    x_star, res_norm = nnls(A, b_out)
    p = A @ x_star
    y_cert = p - b_out
    farkas_dual_min = float(np.min(A.T @ y_cert))
    farkas_sep_val = float(b_out @ y_cert)
    return {
        "oscillatory_min_eval": min_eval,
        "oscillatory_min_gap": min_gap,
        "oscillatory_sign_changes_exact": sign_changes_exact,
        "farkas_dist": float(res_norm),
        "farkas_ATy_min": farkas_dual_min,
        "farkas_bTy": farkas_sep_val,
    }


def main() -> None:
    sym = verify_perron_frobenius_symbolic()
    print("Symbolic PF:", sym)
    attn = transformer_attention_rank_collapse_study()
    print(
        f"Attention collapse: pure_final={attn['pure_final']:.3e}, skip_final={attn['skip_final']:.4f}, "
        f"mean_tau={attn['mean_dobrushin']:.4f}, mean_lam2={attn['mean_lam2']:.4f}"
    )
    mdp = mdp_bellman_contraction_study()
    print("MDP final errs:", {g: f"{v:.3e}" for g, v in mdp["final_errs"].items()})
    ot_pr = sinkhorn_optimal_transport_and_pagerank_study()
    print(
        "Sinkhorn final errs:",
        {e: f"{c[-1]:.3e}" for e, c in ot_pr["sinkhorn_curves"].items()},
        "OT costs:",
        {e: f"{v:.4f}" for e, v in ot_pr["ot_costs"].items()},
    )
    print(
        f"PageRank: lam2={ot_pr['pagerank_lam2']:.4f} (<= alpha={ot_pr['pagerank_alpha']}), "
        f"final_L1_err={ot_pr['pagerank_errs'][-1]:.3e}"
    )
    print("Oscillatory & Farkas:", verify_oscillatory_gantmacher_krein_and_farkas())


if __name__ == "__main__":
    main()
