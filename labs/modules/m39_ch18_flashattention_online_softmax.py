"""Module 39 (Chapter 18): Exact Tiled Online-Softmax FlashAttention.

Companion executable module for Chapter 18 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Implements block-tiled online log-sum-exp FlashAttention (both full and causal-
masked) without ever materializing the N x N attention matrix, verifying exact
machine-precision equivalence with full dense scaled dot-product attention for
both outputs O and backward-pass log-sum-exp statistics L.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def dense_attention(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, causal: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Reference O(N^2) dense scaled dot-product attention and row log-sum-exp."""
    N, d = Q.shape
    scale = 1.0 / np.sqrt(float(d))
    S = (Q @ K.T) * scale
    if causal:
        mask = np.triu(np.ones((N, N), dtype=bool), k=1)
        S = np.where(mask, -np.inf, S)
    L = logsumexp(S, axis=1)
    P = np.exp(S - L[:, None])
    O = P @ V
    return O, L


def flash_attention_tiled(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    B_r: int = 16,
    B_c: int = 24,
    causal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Block-tiled online-softmax FlashAttention using only O(B_r * B_c) score tiles."""
    N, d = Q.shape
    scale = 1.0 / np.sqrt(float(d))
    O = np.zeros((N, d), dtype=float)
    L = np.zeros(N, dtype=float)

    for i_start in range(0, N, B_r):
        i_end = min(i_start + B_r, N)
        q_blk = Q[i_start:i_end]
        br = i_end - i_start

        m_i = np.full(br, -np.inf, dtype=float)
        ell_i = np.zeros(br, dtype=float)
        acc_i = np.zeros((br, d), dtype=float)

        j_limit = i_end if causal else N
        for j_start in range(0, j_limit, B_c):
            j_end = min(j_start + B_c, j_limit)
            k_blk = K[j_start:j_end]
            v_blk = V[j_start:j_end]

            S_ij = (q_blk @ k_blk.T) * scale
            if causal and j_end > i_start:
                row_idx = np.arange(i_start, i_end)[:, None]
                col_idx = np.arange(j_start, j_end)[None, :]
                S_ij = np.where(col_idx > row_idx, -np.inf, S_ij)

            m_ij = np.max(S_ij, axis=1)
            m_new = np.maximum(m_i, m_ij)

            # Safe exp rescaling when m_i is -inf on the first active block
            alpha = np.where(np.isfinite(m_i), np.exp(m_i - m_new), 0.0)
            P_tilde = np.where(np.isfinite(S_ij), np.exp(S_ij - m_new[:, None]), 0.0)

            ell_i = alpha * ell_i + np.sum(P_tilde, axis=1)
            acc_i = alpha[:, None] * acc_i + P_tilde @ v_blk
            m_i = m_new

        O[i_start:i_end] = acc_i / ell_i[:, None]
        L[i_start:i_end] = m_i + np.log(ell_i)

    return O, L


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Divisible sequence length N = 96, d = 32 with large logit spread (scale 2.5)
    N, d = 96, 32
    Q = rng.standard_normal((N, d)) * 2.5
    K = rng.standard_normal((N, d)) * 2.5
    V = rng.standard_normal((N, d))

    O_ref, L_ref = dense_attention(Q, K, V, causal=False)
    O_flash, L_flash = flash_attention_tiled(Q, K, V, B_r=16, B_c=24, causal=False)
    err_O_full = float(np.max(np.abs(O_flash - O_ref)))
    err_L_full = float(np.max(np.abs(L_flash - L_ref)))

    assert err_O_full < 1e-13, f"Full FlashAttention output mismatch: {err_O_full}"
    assert err_L_full < 1e-13, f"Full FlashAttention logsumexp mismatch: {err_L_full}"

    # 2. Causal autoregressive FlashAttention
    O_ref_c, L_ref_c = dense_attention(Q, K, V, causal=True)
    O_flash_c, L_flash_c = flash_attention_tiled(Q, K, V, B_r=16, B_c=24, causal=True)
    err_O_causal = float(np.max(np.abs(O_flash_c - O_ref_c)))
    err_L_causal = float(np.max(np.abs(L_flash_c - L_ref_c)))

    assert err_O_causal < 1e-13, f"Causal FlashAttention output mismatch: {err_O_causal}"
    assert err_L_causal < 1e-13, f"Causal FlashAttention logsumexp mismatch: {err_L_causal}"

    # 3. Non-divisible boundary tile sizes (N = 70, B_r = 16, B_c = 24)
    Q2, K2, V2 = Q[:70], K[:70], V[:70]
    O_ref_nd, _ = dense_attention(Q2, K2, V2, causal=True)
    O_flash_nd, _ = flash_attention_tiled(Q2, K2, V2, B_r=16, B_c=24, causal=True)
    err_O_nd = float(np.max(np.abs(O_flash_nd - O_ref_nd)))
    assert err_O_nd < 1e-13, f"Non-divisible tile mismatch: {err_O_nd}"

    tile_ratio = (16 * 24) / float(N * N)
    print(f"[m39] FlashAttention (N={N}, d={d}, tile/full={tile_ratio:.3f}): full_O_err={err_O_full:.2e}, full_L_err={err_L_full:.2e}")
    print(f"[m39] Causal & non-divisible (N=70): causal_O_err={err_O_causal:.2e}, causal_L_err={err_L_causal:.2e}, nd_err={err_O_nd:.2e}")
    print("[m39] PASS: Block-tiled online-softmax FlashAttention matches dense attention to machine precision.")


if __name__ == "__main__":
    main()
