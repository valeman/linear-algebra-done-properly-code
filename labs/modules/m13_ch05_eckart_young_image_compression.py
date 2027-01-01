"""Module 13: Eckart-Young-Mirsky Optimal Low-Rank Signal Compression.

Companion executable laboratory for Chapter 5 of
*Linear Algebra Done Properly* (First Edition) by Valery Manokhin.

Verifies exact spectral and Frobenius norm truncation errors, Pythagorean
energy conservation, and global optimality of truncated SVD over competing
rank-k approximations on a structured 2D signal.
"""
from __future__ import annotations

import numpy as np


def build_structured_2d_signal(n: int = 64) -> np.ndarray:
    """Create a deterministic 64x64 2D signal with smooth modes, edges, and mild noise."""
    rng = np.random.default_rng(42)
    t = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(t, t)
    # Smooth separable harmonic & Gaussian components + localized geometric block
    signal = (
        2.5 * np.exp(-3.0 * (X**2 + Y**2))
        + 1.2 * np.sin(np.pi * X) * np.cos(2.0 * np.pi * Y)
        + 0.8 * np.cos(3.0 * np.pi * X) * np.exp(-2.0 * Y**2)
        + 0.5 * np.sin(2.0 * np.pi * (X + 0.5 * Y))
    )
    signal[14:34, 20:46] += 1.0
    signal[38:54, 10:28] -= 0.7
    signal += 0.01 * rng.standard_normal((n, n))
    return signal


def main() -> None:
    rng = np.random.default_rng(42)
    n = 64
    A = build_structured_2d_signal(n)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    total_energy = float(np.sum(s**2))

    max_spec_err = 0.0
    max_frob_err = 0.0
    max_pyth_err = 0.0

    for k in (1, 4, 8, 16, 32):
        A_k = (U[:, :k] * s[:k]) @ Vt[:k, :]
        E_k = A - A_k

        # Exact Eckart-Young-Mirsky spectral and Frobenius norm identities
        spec_num = float(np.linalg.norm(E_k, ord=2))
        spec_exact = float(s[k])
        frob_num = float(np.linalg.norm(E_k, ord="fro"))
        frob_exact = float(np.sqrt(np.sum(s[k:] ** 2)))

        spec_diff = abs(spec_num - spec_exact)
        frob_diff = abs(frob_num - frob_exact)
        pyth_diff = abs(
            float(np.linalg.norm(A_k, ord="fro") ** 2 + frob_num**2) - total_energy
        )

        assert spec_diff < 1e-12
        assert frob_diff < 1e-12
        assert pyth_diff < 1e-10

        max_spec_err = max(max_spec_err, spec_diff)
        max_frob_err = max(max_frob_err, frob_diff)
        max_pyth_err = max(max_pyth_err, pyth_diff)

    # Verify global optimality at k=8 against 30 random rank-8 competitors
    k_opt = 8
    A_8 = (U[:, :k_opt] * s[:k_opt]) @ Vt[:k_opt, :]
    ey_spec = float(s[k_opt])
    ey_frob = float(np.sqrt(np.sum(s[k_opt:] ** 2)))

    for _ in range(30):
        # Random rank-k projection of A onto a random k-dim column subspace
        Q_rand, _ = np.linalg.qr(rng.standard_normal((n, k_opt)))
        B_rand = Q_rand @ (Q_rand.T @ A)
        assert float(np.linalg.norm(A - B_rand, ord=2)) >= ey_spec - 1e-12
        assert float(np.linalg.norm(A - B_rand, ord="fro")) >= ey_frob - 1e-12

    energy_captured_k8 = float(np.sum(s[:k_opt] ** 2)) / total_energy
    storage_ratio_k8 = k_opt * (2 * n + 1) / float(n * n)
    assert energy_captured_k8 > 0.99
    assert storage_ratio_k8 < 0.26

    print(
        f"[m13] Eckart-Young exactness (k=1..32): max_spec_diff={max_spec_err:.2e}, "
        f"max_frob_diff={max_frob_err:.2e}, max_pyth_diff={max_pyth_err:.2e}"
    )
    print(
        f"[m13] Rank-8 compression on {n}x{n} signal: {100.0 * energy_captured_k8:.2f}% energy "
        f"at {100.0 * storage_ratio_k8:.1f}% storage (30/30 random competitors beaten)"
    )


if __name__ == "__main__":
    main()
