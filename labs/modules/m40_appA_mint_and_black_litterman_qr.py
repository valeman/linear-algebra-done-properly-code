"""Module 40 (Appendix A): Whitened-QR MinT Reconciliation & Stacked-QR Black-Litterman.

Companion executable module for Appendix A of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Verifies two cancellation-free QR factorizations for generalized least squares
across forecasting and quantitative finance:
(1) Block-whitened QR Minimum Trace (MinT) optimal hierarchical forecast
    reconciliation (exact coherence, unbiasedness G S = I, trace variance drop),
(2) Stacked-QR Black-Litterman Bayesian posterior avoiding normal-equation
    condition-number squaring.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def verify_mint_whitened_qr(rng: np.random.Generator) -> dict[str, float]:
    """Verify whitened-QR MinT reconciliation on a 3-level (1+2+4 = 7) hierarchy."""
    S = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    n, m = S.shape

    # Correlated base forecast error covariance W > 0
    A = rng.standard_normal((n, n))
    W = (A @ A.T) / n + 0.6 * np.eye(n)
    L = sla.cholesky(W, lower=True)

    # Incoherent base forecasts y_hat = S * b_true + noise
    b_true = np.array([12.0, 18.0, 25.0, 15.0])
    y_hat = S @ b_true + rng.standard_normal(n) * 1.5

    # 1. Whitened-QR MinT: solve min_b ||L^{-1}(y_hat - S b)||_2 via QR(L^{-1} S)
    Sw = sla.solve_triangular(L, S, lower=True)
    yw = sla.solve_triangular(L, y_hat, lower=True)
    Q, R = np.linalg.qr(Sw, mode="reduced")
    b_qr = sla.solve_triangular(R, Q.T @ yw, lower=False)
    y_mint_qr = S @ b_qr

    # 2. Normal-equation MinT reference: y_tilde = S (S^T W^{-1} S)^{-1} S^T W^{-1} y_hat
    W_inv_S = sla.solve(W, S, assume_a="pos")
    G = sla.solve(S.T @ W_inv_S, W_inv_S.T, assume_a="pos")
    P_mint = S @ G
    y_mint_ne = P_mint @ y_hat

    qr_vs_ne = float(np.linalg.norm(y_mint_qr - y_mint_ne))
    coherence_err = float(
        abs(y_mint_qr[0] - (y_mint_qr[1] + y_mint_qr[2]))
        + abs(y_mint_qr[1] - (y_mint_qr[3] + y_mint_qr[4]))
        + abs(y_mint_qr[2] - (y_mint_qr[5] + y_mint_qr[6]))
    )
    unbiased_err = float(np.linalg.norm(G @ S - np.eye(m), ord="fro"))
    idemp_err = float(np.linalg.norm(P_mint @ P_mint - P_mint, ord="fro"))

    tr_base = float(np.trace(W))
    tr_mint = float(np.trace(P_mint @ W @ P_mint.T))

    assert qr_vs_ne < 1e-12, f"Whitened-QR MinT != normal-equation MinT: {qr_vs_ne}"
    assert coherence_err < 1e-13, f"Reconciled forecasts incoherent: {coherence_err}"
    assert unbiased_err < 1e-13 and idemp_err < 1e-13
    assert tr_mint < tr_base, f"MinT must strictly reduce trace variance: {tr_mint} vs {tr_base}"

    return {
        "mint_diff": qr_vs_ne,
        "mint_coherence": coherence_err,
        "mint_tr_base": tr_base,
        "mint_tr_rec": tr_mint,
    }


def verify_black_litterman_stacked_qr(rng: np.random.Generator) -> dict[str, float]:
    """Verify stacked-QR Black-Litterman posterior against classical normal equations."""
    n, k = 6, 3
    B = rng.standard_normal((n, n))
    Sigma = (B @ B.T) / n + 0.25 * np.eye(n)
    tau = 0.05
    prior_cov = tau * Sigma
    pi = rng.uniform(0.03, 0.12, size=n)

    # Investor views P mu = q + eps, eps ~ N(0, Omega)
    P = np.array(
        [
            [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        ]
    )
    q = np.array([0.02, -0.015, 0.09])
    Omega = np.diag([0.0004, 0.0006, 0.0005])

    # 1. Stacked-QR Black-Litterman (square-root information filter)
    L_prior = sla.cholesky(prior_cov, lower=True)
    L_omega = sla.cholesky(Omega, lower=True)

    A_stack = np.vstack(
        [
            sla.solve_triangular(L_prior, np.eye(n), lower=True),
            sla.solve_triangular(L_omega, P, lower=True),
        ]
    )
    b_stack = np.concatenate(
        [
            sla.solve_triangular(L_prior, pi, lower=True),
            sla.solve_triangular(L_omega, q, lower=True),
        ]
    )

    Q, R = np.linalg.qr(A_stack, mode="reduced")
    mu_qr = sla.solve_triangular(R, Q.T @ b_stack, lower=False)
    R_inv = sla.solve_triangular(R, np.eye(n), lower=False)
    Sigma_qr = R_inv @ R_inv.T

    # 2. Classical normal-equation Black-Litterman
    prec_prior = sla.inv(prior_cov)
    prec_views = P.T @ sla.solve(Omega, P, assume_a="pos")
    prec_post = prec_prior + prec_views
    Sigma_ne = sla.inv(prec_post)
    mu_ne = Sigma_ne @ (prec_prior @ pi + P.T @ sla.solve(Omega, q, assume_a="pos"))

    mu_diff = float(np.linalg.norm(mu_qr - mu_ne))
    cov_diff = float(np.linalg.norm(Sigma_qr - Sigma_ne, ord="fro"))

    # Conditioning advantage: cond(A_stack) == sqrt(cond(A_stack^T A_stack))
    cond_stack = float(np.linalg.cond(A_stack))
    cond_ne = float(np.linalg.cond(prec_post))
    cond_rel_err = abs(cond_stack**2 - cond_ne) / cond_ne

    # Loewner order: prior_cov - Sigma_post >= 0 (views strictly shrink posterior uncertainty)
    min_eig_drop = float(np.min(sla.eigvalsh(prior_cov - Sigma_qr)))

    assert mu_diff < 1e-12, f"BL posterior mean mismatch: {mu_diff}"
    assert cov_diff < 1e-12, f"BL posterior covariance mismatch: {cov_diff}"
    assert cond_rel_err < 1e-9, f"Expected cond(A_stack)^2 == cond(prec_post), rel_err={cond_rel_err}"
    assert min_eig_drop >= -1e-13 and float(np.trace(Sigma_qr)) < float(np.trace(prior_cov))

    # High-confidence view limit (Omega = 1e-10 I): stacked-QR enforces P mu = q cleanly
    L_tight = np.sqrt(1e-10) * np.eye(k)
    A_tight = np.vstack(
        [
            sla.solve_triangular(L_prior, np.eye(n), lower=True),
            sla.solve_triangular(L_tight, P, lower=True),
        ]
    )
    b_tight = np.concatenate(
        [
            sla.solve_triangular(L_prior, pi, lower=True),
            sla.solve_triangular(L_tight, q, lower=True),
        ]
    )
    Qt, Rt = np.linalg.qr(A_tight, mode="reduced")
    mu_tight = sla.solve_triangular(Rt, Qt.T @ b_tight, lower=False)
    view_res = float(np.linalg.norm(P @ mu_tight - q))
    assert view_res < 1e-6, f"High-confidence views not satisfied: {view_res}"

    return {
        "bl_mu_diff": mu_diff,
        "bl_cov_diff": cov_diff,
        "bl_cond_stack": cond_stack,
        "bl_cond_ne": cond_ne,
        "bl_tight_view_res": view_res,
    }


def main() -> None:
    rng = np.random.default_rng(42)
    mint = verify_mint_whitened_qr(rng)
    bl = verify_black_litterman_stacked_qr(rng)

    print(f"[m40] Whitened-QR MinT: diff={mint['mint_diff']:.2e}, coherence={mint['mint_coherence']:.2e}, tr(W) {mint['mint_tr_base']:.3f} -> {mint['mint_tr_rec']:.3f}")
    print(f"[m40] Stacked-QR Black-Litterman: mu_diff={bl['bl_mu_diff']:.2e}, cov_diff={bl['bl_cov_diff']:.2e}, cond {bl['bl_cond_ne']:.1f} -> {bl['bl_cond_stack']:.1f}, tight_view_res={bl['bl_tight_view_res']:.2e}")
    print("[m40] PASS: Whitened-QR MinT and cancellation-free stacked-QR Black-Litterman verified.")


if __name__ == "__main__":
    main()
