"""Module 14: LoRA Adapter Initialization, Gradient Flow & Zero-Overhead Merge.

Companion executable laboratory for Chapter 5 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Verifies Low-Rank Adaptation (LoRA) W = W_0 + (alpha/r) B A with B = 0 and
A ~ N(0, 1/d): exact step-0 identity preservation, non-zero gradient flow into
B (contrasted with dead-saddle A=B=0 initialization), finite-difference gradient
verification, convergence under frozen W_0, and exact zero-overhead weight merge.
"""
from __future__ import annotations

import numpy as np


def lora_loss_and_grads(
    W0: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    scale: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute MSE loss (1/(2N)) ||(W0 + scale * B A) X - Y||_F^2 and gradients wrt A, B."""
    n_samples = X.shape[1]
    AX = A @ X
    pred = W0 @ X + scale * (B @ AX)
    diff = pred - Y
    loss = 0.5 * float(np.sum(diff**2)) / n_samples
    R = diff / n_samples
    grad_B = scale * (R @ AX.T)
    grad_A = scale * (B.T @ (R @ X.T))
    return loss, grad_A, grad_B


def finite_diff_check(
    W0: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    scale: float,
    eps: float = 1e-6,
) -> tuple[float, float]:
    """Verify analytical gradients against central finite differences on sampled entries."""
    _, gA, gB = lora_loss_and_grads(W0, A, B, X, Y, scale)
    err_A = 0.0
    for i in range(A.shape[0]):
        for j in range(0, A.shape[1], 8):
            Ap = A.copy()
            Am = A.copy()
            Ap[i, j] += eps
            Am[i, j] -= eps
            lp, _, _ = lora_loss_and_grads(W0, Ap, B, X, Y, scale)
            lm, _, _ = lora_loss_and_grads(W0, Am, B, X, Y, scale)
            err_A = max(err_A, abs(gA[i, j] - (lp - lm) / (2.0 * eps)))

    err_B = 0.0
    for i in range(0, B.shape[0], 6):
        for j in range(B.shape[1]):
            Bp = B.copy()
            Bm = B.copy()
            Bp[i, j] += eps
            Bm[i, j] -= eps
            lp, _, _ = lora_loss_and_grads(W0, A, Bp, X, Y, scale)
            lm, _, _ = lora_loss_and_grads(W0, A, Bm, X, Y, scale)
            err_B = max(err_B, abs(gB[i, j] - (lp - lm) / (2.0 * eps)))
    return err_A, err_B


def main() -> None:
    rng = np.random.default_rng(42)
    d_in, d_out, r = 64, 48, 4
    alpha = 8.0
    scale = alpha / r
    n_train, n_test = 128, 32

    W0 = rng.standard_normal((d_out, d_in)) / np.sqrt(d_in)
    # Plant a well-scaled rank-r adaptation target Delta_W_star with known singular values
    U_t, _ = np.linalg.qr(rng.standard_normal((d_out, r)))
    V_t, _ = np.linalg.qr(rng.standard_normal((d_in, r)))
    s_t = np.array([1.5, 1.2, 1.0, 0.8])
    W_target = W0 + (U_t * s_t) @ V_t.T

    X_train = rng.standard_normal((d_in, n_train))
    Y_train = W_target @ X_train
    X_test = rng.standard_normal((d_in, n_test))

    # 1. Proper LoRA initialization: A ~ N(0, 1/d_in), B = 0
    A = rng.standard_normal((r, d_in)) / np.sqrt(d_in)
    B = np.zeros((d_out, r), dtype=float)

    # Exact identity preservation at step 0
    out_step0 = W0 @ X_test + scale * (B @ (A @ X_test))
    assert float(np.linalg.norm(out_step0 - W0 @ X_test, ord="fro")) == 0.0

    # Step-0 gradient flow: grad_B != 0 while grad_A == 0
    loss0, gA0, gB0 = lora_loss_and_grads(W0, A, B, X_train, Y_train, scale)
    assert float(np.linalg.norm(gA0, ord="fro")) == 0.0
    assert float(np.linalg.norm(gB0, ord="fro")) > 1e-2

    # Contrast with dead-saddle A=0, B=0 initialization
    _, gA_zero, gB_zero = lora_loss_and_grads(
        W0, np.zeros_like(A), np.zeros_like(B), X_train, Y_train, scale
    )
    assert float(np.linalg.norm(gA_zero)) == 0.0 and float(np.linalg.norm(gB_zero)) == 0.0

    # 2. Gradient descent updating only (A, B) with W0 frozen
    lr = 0.05
    n_steps = 250
    prev_loss = loss0
    fd_err_A = fd_err_B = 0.0
    for step in range(n_steps):
        loss, gA, gB = lora_loss_and_grads(W0, A, B, X_train, Y_train, scale)
        if step == 1:
            assert float(np.linalg.norm(gA, ord="fro")) > 1e-3
            fd_err_A, fd_err_B = finite_diff_check(W0, A, B, X_train, Y_train, scale)
            assert fd_err_A < 1e-7 and fd_err_B < 1e-7
        A -= lr * gA
        B -= lr * gB
        prev_loss = loss

    loss_final, _, _ = lora_loss_and_grads(W0, A, B, X_train, Y_train, scale)
    assert loss_final < 0.05 * loss0 and loss_final <= prev_loss

    # 3. Zero-overhead weight merge: W_merged = W0 + (alpha/r) B A
    W_merged = W0 + scale * (B @ A)
    out_adapter = W0 @ X_test + scale * (B @ (A @ X_test))
    out_merged = W_merged @ X_test
    merge_err = float(np.linalg.norm(out_merged - out_adapter, ord="fro"))
    assert merge_err < 1e-13

    param_pct = 100.0 * (r * (d_in + d_out)) / float(d_in * d_out)
    print(
        f"[m14] LoRA (r={r}, {param_pct:.1f}% params): step-0 ||gB||_F={np.linalg.norm(gB0):.3f}, "
        f"FD grad errs=({fd_err_A:.2e}, {fd_err_B:.2e})"
    )
    print(
        f"[m14] Loss {loss0:.4f} -> {loss_final:.4e} ({n_steps} steps), "
        f"zero-overhead merge_err={merge_err:.2e}"
    )


if __name__ == "__main__":
    main()
