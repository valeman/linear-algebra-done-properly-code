"""Module 08: Rotary Position Embeddings (RoPE) via SO(2) Block Rotations.

Companion executable laboratory for Chapter 3 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Verifies that block-diagonal 2x2 SO(2) rotations form a subgroup of SO(d)
preserving Euclidean norms, satisfying the additive group homomorphism
R(m)^T R(n) = R(n - m), and yielding exact relative-position inner-product
invariance in attention logits.
"""
from __future__ import annotations

import numpy as np


def rope_frequencies(d: int, base: float = 10000.0) -> np.ndarray:
    """Compute geometric angular frequencies theta_k = base^(-2k/d) for k=0..d/2-1."""
    if d % 2 != 0:
        raise ValueError("Embedding dimension d must be even.")
    k = np.arange(0, d // 2, dtype=float)
    return base ** (-2.0 * k / d)


def rope_matrix(pos: int, thetas: np.ndarray) -> np.ndarray:
    """Construct the explicit block-diagonal SO(d) rotary matrix R_Theta(pos)."""
    d = 2 * thetas.size
    R = np.zeros((d, d), dtype=float)
    angles = pos * thetas
    c = np.cos(angles)
    s = np.sin(angles)
    for k in range(thetas.size):
        i = 2 * k
        R[i, i] = c[k]
        R[i, i + 1] = -s[k]
        R[i + 1, i] = s[k]
        R[i + 1, i + 1] = c[k]
    return R


def apply_rope_fast(x: np.ndarray, pos: int, thetas: np.ndarray) -> np.ndarray:
    """Apply RoPE in O(d) time without forming the dense d x d matrix."""
    angles = pos * thetas
    c = np.cos(angles)
    s = np.sin(angles)
    x_even = x[0::2]
    x_odd = x[1::2]
    out = np.empty_like(x)
    out[0::2] = c * x_even - s * x_odd
    out[1::2] = s * x_even + c * x_odd
    return out


def main() -> None:
    rng = np.random.default_rng(42)
    d = 64
    thetas = rope_frequencies(d)

    q = rng.standard_normal(d)
    k = rng.standard_normal(d)
    m, n, delta = 17, 43, 129

    Rm = rope_matrix(m, thetas)
    Rn = rope_matrix(n, thetas)
    R_diff = rope_matrix(n - m, thetas)

    # 1. Orthogonality and orientation preservation: R(m) in SO(d)
    orth_err = float(np.linalg.norm(Rm.T @ Rm - np.eye(d), ord="fro"))
    det_err = abs(float(np.linalg.det(Rm)) - 1.0)
    assert orth_err < 1e-14
    assert det_err < 1e-13

    # 2. Additive group homomorphism: R(m)^T R(n) = R(n - m)
    hom_err = float(np.linalg.norm(Rm.T @ Rn - R_diff, ord="fro"))
    assert hom_err < 1e-13

    # 3. Exact norm preservation and O(d) fast equivalence
    q_rot = apply_rope_fast(q, m, thetas)
    k_rot = apply_rope_fast(k, n, thetas)
    fast_err = float(np.linalg.norm(q_rot - Rm @ q))
    norm_err = abs(float(np.linalg.norm(q_rot)) - float(np.linalg.norm(q)))
    assert fast_err < 1e-14
    assert norm_err < 1e-14

    # 4. Exact relative-position inner-product invariance under arbitrary shift delta
    ip_orig = float(q_rot @ k_rot)
    ip_rel = float(q @ (R_diff @ k))
    ip_shifted = float(
        apply_rope_fast(q, m + delta, thetas) @ apply_rope_fast(k, n + delta, thetas)
    )
    rel_err = abs(ip_orig - ip_rel)
    shift_err = abs(ip_orig - ip_shifted)
    assert rel_err < 1e-13
    assert shift_err < 1e-13

    print(
        f"[m08] RoPE SO({d}): orth_err={orth_err:.2e}, det_err={det_err:.2e}, "
        f"group_hom_err={hom_err:.2e}"
    )
    print(
        f"[m08] Norm err={norm_err:.2e}, relative-pos inner-product err={rel_err:.2e}, "
        f"shift(delta={delta}) err={shift_err:.2e}"
    )


if __name__ == "__main__":
    main()
