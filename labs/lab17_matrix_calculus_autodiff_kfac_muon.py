"""Lab 17: Matrix Calculus, Reverse-Mode VJP & Forward-Mode JVP, K-FAC, Stiefel & Muon.

Companion executable laboratory for Chapter 17 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def verify_autodiff_vjp_jvp_against_fd(seed: int = 7) -> dict[str, float]:
    """Verify exact analytical reverse-mode VJP (pullback) against central finite differences
    across 5 core ML matrix operators: MatMul, Softmax, LayerNorm, Attention, and log det(SPD).
    """
    rng = np.random.default_rng(seed)
    eps = 1e-6

    def fd_check(fn, X: np.ndarray, grad_analytic: np.ndarray) -> float:
        grad_fd = np.zeros_like(X)
        for idx in np.ndindex(X.shape):
            Xp = X.copy()
            Xm = X.copy()
            Xp[idx] += eps
            Xm[idx] -= eps
            grad_fd[idx] = (fn(Xp) - fn(Xm)) / (2.0 * eps)
        return float(np.linalg.norm(grad_analytic - grad_fd) / max(np.linalg.norm(grad_fd), 1.0))

    # 1) MatMul: L(W) = <G, X W> => dL/dW = X^T G
    X = rng.standard_normal((6, 5))
    W = rng.standard_normal((5, 4))
    G_mm = rng.standard_normal((6, 4))
    err_matmul = fd_check(lambda w: float(np.sum(G_mm * (X @ w))), W, X.T @ G_mm)

    # 2) Row-wise Softmax: P = softmax(Z), VJP: dL/dZ = P * (G - sum(G*P, axis=1, keepdims=True))
    Z = rng.standard_normal((5, 6))
    G_sm = rng.standard_normal((5, 6))

    def softmax(M: np.ndarray) -> np.ndarray:
        E = np.exp(M - M.max(axis=1, keepdims=True))
        return E / E.sum(axis=1, keepdims=True)

    P = softmax(Z)
    grad_sm = P * (G_sm - np.sum(G_sm * P, axis=1, keepdims=True))
    err_softmax = fd_check(lambda z: float(np.sum(G_sm * softmax(z))), Z, grad_sm)

    # 3) Row-wise LayerNorm: Y = (X - mu) / sigma (no affine params)
    X_ln = rng.standard_normal((4, 6))
    G_ln = rng.standard_normal((4, 6))

    def layernorm(M: np.ndarray) -> np.ndarray:
        mu = M.mean(axis=1, keepdims=True)
        var = np.mean((M - mu) ** 2, axis=1, keepdims=True) + 1e-5
        return (M - mu) / np.sqrt(var)

    mu = X_ln.mean(axis=1, keepdims=True)
    var = np.mean((X_ln - mu) ** 2, axis=1, keepdims=True) + 1e-5
    inv_std = 1.0 / np.sqrt(var)
    Y_ln = (X_ln - mu) * inv_std
    # Exact VJP of LayerNorm: inv_std * (G - mean(G) - Y * mean(G * Y))
    grad_ln = inv_std * (
        G_ln - G_ln.mean(axis=1, keepdims=True) - Y_ln * np.mean(G_ln * Y_ln, axis=1, keepdims=True)
    )
    err_layernorm = fd_check(lambda m: float(np.sum(G_ln * layernorm(m))), X_ln, grad_ln)

    # 4) Scaled Dot-Product Attention: O = softmax(Q K^T / sqrt(d)) V -> VJP wrt Q
    Q = rng.standard_normal((5, 4))
    K = rng.standard_normal((5, 4))
    V = rng.standard_normal((5, 4))
    G_att = rng.standard_normal((5, 4))
    inv_sq = 1.0 / np.sqrt(4.0)

    def attn_loss(q_mat: np.ndarray) -> float:
        A_w = softmax((q_mat @ K.T) * inv_sq)
        return float(np.sum(G_att * (A_w @ V)))

    A_w = softmax((Q @ K.T) * inv_sq)
    G_A = G_att @ V.T
    G_S = A_w * (G_A - np.sum(G_A * A_w, axis=1, keepdims=True))
    grad_Q = (G_S @ K) * inv_sq
    err_attention = fd_check(attn_loss, Q, grad_Q)

    # 5) Log-determinant on SPD matrix: d(log det A) = tr(A^{-1} dA) => grad = A^{-1}
    R = rng.standard_normal((5, 5))
    A_spd = R @ R.T + 1.5 * np.eye(5)
    # Note: for general (non-symmetric) entry perturbation, d/dA log det A = A^{-T} (= A^{-1} for symmetric A)
    grad_logdet = sla.inv(A_spd).T
    err_logdet = fd_check(lambda m: float(np.linalg.slogdet(m)[1]), A_spd, grad_logdet)

    # 6) Forward-mode JVP vs Reverse-mode VJP adjoint identity <G, Df(X)[H]>_F == <Df(X)^*[G], H>_F on Softmax
    H_tan = rng.standard_normal(Z.shape)
    jvp_sm = P * (H_tan - np.sum(P * H_tan, axis=1, keepdims=True))
    lhs_adj = float(np.sum(G_sm * jvp_sm))
    rhs_adj = float(np.sum(grad_sm * H_tan))
    err_jvp_adjoint = abs(lhs_adj - rhs_adj) / max(abs(lhs_adj), 1.0)

    return {
        "matmul": err_matmul,
        "softmax": err_softmax,
        "layernorm": err_layernorm,
        "attention": err_attention,
        "logdet": err_logdet,
        "jvp_adjoint": err_jvp_adjoint,
    }


def kfac_natural_gradient_study(n_samples: int = 256, d_in: int = 12, d_out: int = 8, seed: int = 11) -> dict[str, object]:
    """Compare Euclidean SGD vs K-FAC (Kronecker-Factored Natural Gradient) on an ill-conditioned
    matrix regression problem min_W 0.5/N ||X W - Y||_F^2 with anisotropic inputs & output metric G.
    """
    rng = np.random.default_rng(seed)
    # Anisotropic input covariance A_cov (kappa ~ 126) and output metric G_cov (kappa = 5)
    Qa, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    Qg, _ = np.linalg.qr(rng.standard_normal((d_out, d_out)))
    X = rng.standard_normal((n_samples, d_in)) @ np.diag(np.geomspace(1.0, 10.0, d_in)) @ Qa.T
    W_true = rng.standard_normal((d_in, d_out)) * 0.5
    G_metric = Qg @ np.diag(np.geomspace(1.0, 5.0, d_out)) @ Qg.T
    Y = X @ W_true

    # Exact Kronecker Fisher factors: A_cov = X^T X / N, G_cov = G_metric
    A_cov = (X.T @ X) / n_samples
    damping = 1e-4
    A_inv = sla.inv(A_cov + damping * np.eye(d_in))
    G_inv = sla.inv(G_metric + damping * np.eye(d_out))

    def loss_and_grad(W: np.ndarray) -> tuple[float, np.ndarray]:
        R = X @ W - Y
        val = 0.5 * float(np.sum((R @ G_metric) * R)) / n_samples
        grad = (X.T @ R @ G_metric) / n_samples
        return val, grad

    W_sgd = np.zeros((d_in, d_out))
    W_kfac = np.zeros((d_in, d_out))
    # Largest curvature of Kronecker Fisher is lambda_max(A_cov) * lambda_max(G_metric)
    L_max = float(np.linalg.norm(A_cov, 2) * np.linalg.norm(G_metric, 2))
    lr_sgd = 1.6 / L_max

    loss_sgd: list[float] = []
    loss_kfac: list[float] = []
    n_steps = 40
    for _ in range(n_steps + 1):
        ls, gs = loss_and_grad(W_sgd)
        lk, gk = loss_and_grad(W_kfac)
        loss_sgd.append(max(ls, 1e-16))
        loss_kfac.append(max(lk, 1e-16))
        W_sgd = W_sgd - lr_sgd * gs
        # K-FAC natural gradient step: (G^{-1} \otimes A^{-1}) vec(grad) = vec(A^{-1} grad G^{-1})
        W_kfac = W_kfac - 0.85 * (A_inv @ gk @ G_inv)

    return {
        "steps": list(range(n_steps + 1)),
        "loss_sgd": loss_sgd,
        "loss_kfac": loss_kfac,
        "sgd_final": loss_sgd[-1],
        "kfac_final": loss_kfac[-1],
    }


def stiefel_riemannian_and_muon_study(seed: int = 19) -> dict[str, object]:
    """Verify (1) Riemannian gradient ascent on the Stiefel manifold St(16, 3) maximizing tr(X^T M X)
    with Cayley/QR retraction and (2) Muon spectral-norm steepest descent (-polar(G) via 5-step
    quintic Newton-Schulz) vs Euclidean SGD on an anisotropic matrix loss.
    """
    rng = np.random.default_rng(seed)
    # 1) Stiefel manifold St(n=16, p=3): max tr(X^T M X) -> exact max = sum of top-3 eigenvalues
    n, p = 16, 3
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs_M = np.concatenate([[6.0, 4.5, 3.2], np.linspace(1.5, 0.2, n - 3)])
    M = Q @ np.diag(eigs_M) @ Q.T
    opt_val = float(np.sum(eigs_M[:p]))

    X, _ = np.linalg.qr(rng.standard_normal((n, p)))
    stiefel_gap: list[float] = []
    stiefel_orth: list[float] = []
    for _ in range(45):
        val = float(np.trace(X.T @ M @ X))
        stiefel_gap.append(max(opt_val - val, 1e-16))
        stiefel_orth.append(float(np.linalg.norm(X.T @ X - np.eye(p), 2)))
        # Euclidean gradient of 0.5 tr(X^T M X) is M X; Riemannian tangent projection on St(n,p):
        G_euc = M @ X
        G_riem = G_euc - 0.5 * X @ (X.T @ G_euc + G_euc.T @ X)
        # QR retraction back onto St(n, p)
        X, _ = np.linalg.qr(X + 0.14 * G_riem)

    # 2) Muon spectral-norm steepest descent (-||G||_* / L_op * polar(G) via 5-step quintic Newton-Schulz)
    # vs Euclidean SGD (-1 / L_2 * G) on a spiked-curvature matrix loss 0.5 ||S W - B||_F^2
    d = 16
    s_diag = np.array([20.0] + [1.0] * (d - 1), dtype=float)
    S_mat = np.diag(s_diag)
    W_star = rng.standard_normal((d, d)) * 0.8
    B_mat = S_mat @ W_star

    def quintic_polar(G: np.ndarray, steps: int = 5) -> np.ndarray:
        a, b, c = 3.4445, -4.7750, 2.0315
        gn = float(np.linalg.norm(G, "fro"))
        if gn < 1e-14:
            return np.zeros_like(G)
        X_ns = G / gn
        for _ in range(steps):
            A_ns = X_ns @ X_ns.T
            X_ns = a * X_ns + (b * A_ns + c * (A_ns @ A_ns)) @ X_ns
        return X_ns

    W_euc = np.zeros((d, d))
    W_muon = np.zeros((d, d))
    # Exact smoothness constants: Euclidean L_2 = ||S||_2^2 = 400; Spectral L_op = ||S||_F^2 = 415
    L_euc = float(np.max(s_diag) ** 2)
    L_op = float(np.sum(s_diag**2))
    muon_losses: list[float] = []
    euc_losses: list[float] = []
    for _ in range(61):
        le = 0.5 * float(np.linalg.norm(S_mat @ W_euc - B_mat, "fro") ** 2)
        lm = 0.5 * float(np.linalg.norm(S_mat @ W_muon - B_mat, "fro") ** 2)
        euc_losses.append(max(le, 1e-12))
        muon_losses.append(max(lm, 1e-12))
        ge = S_mat.T @ (S_mat @ W_euc - B_mat)
        gm = S_mat.T @ (S_mat @ W_muon - B_mat)
        W_euc = W_euc - (1.0 / L_euc) * ge
        nuc_gm = float(np.sum(np.linalg.svd(gm, compute_uv=False)))
        W_muon = W_muon - (nuc_gm / L_op) * quintic_polar(gm, steps=5)

    return {
        "stiefel_steps": list(range(len(stiefel_gap))),
        "stiefel_gap": stiefel_gap,
        "stiefel_max_orth_err": max(stiefel_orth),
        "stiefel_final_gap": stiefel_gap[-1],
        "muon_steps": list(range(len(muon_losses))),
        "euc_losses": euc_losses,
        "muon_losses": muon_losses,
        "euc_final": euc_losses[-1],
        "muon_final": muon_losses[-1],
    }


def main() -> None:
    vjp = verify_autodiff_vjp_jvp_against_fd()
    print("Autodiff VJP FD errs:", {k: f"{v:.2e}" for k, v in vjp.items()})
    kf = kfac_natural_gradient_study()
    print(f"K-FAC: sgd_final={kf['sgd_final']:.3e} vs kfac_final={kf['kfac_final']:.3e}")
    sm = stiefel_riemannian_and_muon_study()
    print(
        f"Stiefel: final_gap={sm['stiefel_final_gap']:.3e}, max_orth_err={sm['stiefel_max_orth_err']:.3e} | "
        f"Muon: euc_final={sm['euc_final']:.3e} vs muon_final={sm['muon_final']:.3e}"
    )


if __name__ == "__main__":
    main()
