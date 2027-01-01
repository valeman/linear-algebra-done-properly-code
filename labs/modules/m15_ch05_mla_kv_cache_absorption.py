"""Module 15: Multi-Head Latent Attention (MLA) & Weight-Matrix Absorption.

Companion executable laboratory for Chapter 5 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Verifies low-rank KV compression into a shared latent cache C_KV = H W^DKV and
the exact associative matrix-absorption identities that eliminate explicit K_i
and V_i materialization at inference time.
"""
from __future__ import annotations

import numpy as np


def causal_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise causal softmax."""
    seq_len = logits.shape[0]
    mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    masked = np.where(mask, -1e30, logits)
    shifted = masked - np.max(masked, axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    exp_s = np.where(mask, 0.0, exp_s)
    return exp_s / np.sum(exp_s, axis=-1, keepdims=True)


def main() -> None:
    rng = np.random.default_rng(42)
    d_model = 64
    n_heads = 4
    d_head = 16
    d_latent = 12
    seq_len = 20

    scale = 1.0 / np.sqrt(d_model)
    H = rng.standard_normal((seq_len, d_model))
    W_DKV = rng.standard_normal((d_model, d_latent)) * scale

    W_Q = [rng.standard_normal((d_model, d_head)) * scale for _ in range(n_heads)]
    W_UK = [rng.standard_normal((d_latent, d_head)) * scale for _ in range(n_heads)]
    W_UV = [rng.standard_normal((d_latent, d_head)) * scale for _ in range(n_heads)]
    W_O = [rng.standard_normal((d_head, d_model)) * scale for _ in range(n_heads)]

    # Shared compressed latent KV cache (only d_latent scalars per token)
    C_KV = H @ W_DKV

    # 1. Explicit (unabsorbed) MLA forward pass materializing K_i and V_i
    O_explicit = np.zeros((seq_len, d_model), dtype=float)
    logits_explicit = []
    inv_sqrt_dh = 1.0 / np.sqrt(d_head)
    for i in range(n_heads):
        Q_i = H @ W_Q[i]
        K_i = C_KV @ W_UK[i]
        V_i = C_KV @ W_UV[i]
        S_i = (Q_i @ K_i.T) * inv_sqrt_dh
        logits_explicit.append(S_i)
        P_i = causal_softmax(S_i)
        O_explicit += (P_i @ V_i) @ W_O[i]

    # 2. Absorbed MLA forward pass: absorb W_UK into W_Q and W_UV into W_O
    O_absorbed = np.zeros((seq_len, d_model), dtype=float)
    max_logit_err = 0.0
    for i in range(n_heads):
        W_Q_abs = W_Q[i] @ W_UK[i].T  # (d_model, d_latent)
        W_O_abs = W_UV[i] @ W_O[i]    # (d_latent, d_model)
        S_i_abs = ((H @ W_Q_abs) @ C_KV.T) * inv_sqrt_dh
        max_logit_err = max(
            max_logit_err, float(np.linalg.norm(S_i_abs - logits_explicit[i], ord="fro"))
        )
        P_i_abs = causal_softmax(S_i_abs)
        O_absorbed += (P_i_abs @ C_KV) @ W_O_abs

    out_err = float(np.linalg.norm(O_absorbed - O_explicit, ord="fro"))
    assert max_logit_err < 1e-12
    assert out_err < 1e-12

    # KV-cache compression factor: standard 2 * n_heads * d_head vs MLA d_latent
    std_cache_per_tok = 2 * n_heads * d_head
    compression_ratio = std_cache_per_tok / float(d_latent)
    assert compression_ratio > 10.0

    print(
        f"[m15] MLA absorption (d={d_model}, h={n_heads}, d_h={d_head}, d_c={d_latent}): "
        f"max_logit_err={max_logit_err:.2e}, output_err={out_err:.2e}"
    )
    print(
        f"[m15] KV cache per token: standard={std_cache_per_tok} vs MLA={d_latent} "
        f"({compression_ratio:.2f}x compression with exact associative equivalence)"
    )


if __name__ == "__main__":
    main()
