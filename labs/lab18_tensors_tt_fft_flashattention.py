"""Lab 18: Tensor-Train (TT-SVD), Circulant FFT, Monarch Layers & FlashAttention Block Tiling.

Companion executable laboratory for Chapter 18 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import time
import numpy as np
import scipy.linalg as sla


def tt_svd(tensor: np.ndarray, max_rank: int) -> list[np.ndarray]:
    """Constructive Oseledets-Tyrtyshnikov Tensor-Train SVD (TT-SVD) decomposition."""
    shape = tensor.shape
    d = len(shape)
    cores: list[np.ndarray] = []
    C = tensor.copy()
    r_prev = 1
    for k in range(d - 1):
        n_k = shape[k]
        C = C.reshape(r_prev * n_k, -1)
        U, s, Vt = np.linalg.svd(C, full_matrices=False)
        r_k = min(max_rank, len(s))
        cores.append(U[:, :r_k].reshape(r_prev, n_k, r_k))
        C = (s[:r_k, None]) * Vt[:r_k, :]
        r_prev = r_k
    cores.append(C.reshape(r_prev, shape[-1], 1))
    return cores


def tt_reconstruct(cores: list[np.ndarray]) -> np.ndarray:
    """Reconstruct dense tensor from its TT cores."""
    T = cores[0]  # (1, n_0, r_1)
    for core in cores[1:]:
        T = np.tensordot(T, core, axes=([-1], [0]))
    return T.squeeze(axis=(0, -1))


def tensor_train_compression_study(seed: int = 42) -> dict[str, object]:
    """Compress a smooth 4D structured weight tensor (16x16x16x16 = 65,536 params) via TT-SVD
    across TT-ranks r in {2, 4, 6, 8, 12}, verifying compression ratio and relative Frobenius error.
    """
    # Structured 4D function tensor (discretized Gaussian + sinusoidal interaction kernel)
    g = np.linspace(0.0, 1.0, 16)
    X1, X2, X3, X4 = np.meshgrid(g, g, g, g, indexing="ij")
    T = np.exp(-1.2 * (X1 - X2) ** 2 - 0.8 * (X3 - X4) ** 2) + 0.35 * np.cos(
        np.pi * (X1 + X2 + 0.5 * X3 + 0.5 * X4)
    )
    rng = np.random.default_rng(seed)
    T = T + 1e-3 * rng.standard_normal(T.shape)
    T_norm = float(np.linalg.norm(T))
    full_params = int(T.size)

    rows: list[dict[str, float]] = []
    for r in (2, 4, 6, 8, 12):
        cores = tt_svd(T, max_rank=r)
        T_hat = tt_reconstruct(cores)
        rel_err = float(np.linalg.norm(T - T_hat) / T_norm)
        tt_params = int(sum(c.size for c in cores))
        rows.append(
            {
                "rank": float(r),
                "tt_params": float(tt_params),
                "compression": float(full_params / tt_params),
                "rel_err": rel_err,
            }
        )
    return {"full_params": full_params, "rows": rows}


def circulant_fft_benchmark(seed: int = 11) -> dict[str, object]:
    """Verify exact diagonalization of a circulant matrix by the unitary DFT
    (C = F^H diag(sqrt(N) F c) F = F^H diag(FFT(c)) F) and benchmark O(n log n)
    FFT matvec against dense O(n^2) matvec with warmups + median timing.
    """
    rng = np.random.default_rng(seed)
    # Exact algebraic parity check at n = 64
    n0 = 64
    c0 = rng.standard_normal(n0)
    x0 = rng.standard_normal(n0)
    C0 = sla.circulant(c0)
    y_dense = C0 @ x0
    y_fft = np.real(np.fft.ifft(np.fft.fft(c0) * np.fft.fft(x0)))
    parity_err = float(np.linalg.norm(y_dense - y_fft) / np.linalg.norm(y_dense))

    # Warmed-up median timing sweep across n in [128, 256, 512, 1024, 2048]
    dims = [128, 256, 512, 1024, 2048]
    t_dense_ms: list[float] = []
    t_fft_ms: list[float] = []
    for n in dims:
        c = rng.standard_normal(n)
        x = rng.standard_normal(n)
        C = sla.circulant(c)
        c_hat = np.fft.fft(c)
        # 5 untimed warmups
        for _ in range(5):
            _ = C @ x
            _ = np.fft.ifft(c_hat * np.fft.fft(x))
        td: list[float] = []
        tf: list[float] = []
        for _ in range(15):
            t0 = time.perf_counter()
            _ = C @ x
            td.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            _ = np.fft.ifft(c_hat * np.fft.fft(x))
            tf.append((time.perf_counter() - t0) * 1e3)
        t_dense_ms.append(float(np.median(td)))
        t_fft_ms.append(float(np.median(tf)))

    return {
        "parity_err": parity_err,
        "dims": dims,
        "t_dense_ms": t_dense_ms,
        "t_fft_ms": t_fft_ms,
        "speedup_2048": t_dense_ms[-1] / max(t_fft_ms[-1], 1e-9),
    }


def flashattention_tiled_online_softmax(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, block_size: int = 32
) -> np.ndarray:
    """IO-aware block-tiled FlashAttention forward pass using exact real-arithmetic online
    softmax rescaling, never materializing the full N x N attention score matrix in memory.
    (In floating point, changing summation order across tiles can differ when numerator terms
    experience severe cancellation.)
    """
    N, d = Q.shape
    scale = 1.0 / np.sqrt(d)
    O = np.zeros((N, d), dtype=float)
    for i0 in range(0, N, block_size):
        i1 = min(i0 + block_size, N)
        Qi = Q[i0:i1]  # (B_r, d)
        Br = i1 - i0
        m_i = np.full(Br, -np.inf, dtype=float)
        l_i = np.zeros(Br, dtype=float)
        O_i = np.zeros((Br, d), dtype=float)
        for j0 in range(0, N, block_size):
            j1 = min(j0 + block_size, N)
            Kj = K[j0:j1]
            Vj = V[j0:j1]
            S_ij = (Qi @ Kj.T) * scale  # (B_r, B_c) in SRAM only!
            m_block = np.max(S_ij, axis=1)
            m_new = np.maximum(m_i, m_block)
            alpha = np.exp(m_i - m_new)
            P_tilde = np.exp(S_ij - m_new[:, None])
            l_new = alpha * l_i + np.sum(P_tilde, axis=1)
            O_i = (alpha[:, None] * O_i) + (P_tilde @ Vj)
            m_i = m_new
            l_i = l_new
        O[i0:i1] = O_i / l_i[:, None]
    return O


def flashattention_and_monarch_study(seed: int = 19) -> dict[str, object]:
    """Verify (1) exact parity of block-tiled online-softmax FlashAttention vs standard O(N^2)
    attention and compute HBM peak memory scaling across N in [256..8192], and (2) Monarch
    block-diagonal + permutation structured matrix approximation of a dense layer.
    """
    rng = np.random.default_rng(seed)
    N, d = 192, 32
    Q = rng.standard_normal((N, d))
    K = rng.standard_normal((N, d))
    V = rng.standard_normal((N, d))

    # Standard materialized O(N^2) attention
    S = (Q @ K.T) / np.sqrt(d)
    S -= S.max(axis=1, keepdims=True)
    A = np.exp(S)
    A /= A.sum(axis=1, keepdims=True)
    O_std = A @ V

    O_flash = flashattention_tiled_online_softmax(Q, K, V, block_size=32)
    flash_parity_err = float(np.linalg.norm(O_flash - O_std, "fro") / np.linalg.norm(O_std, "fro"))

    # Peak attention workspace floats (Standard: N^2 + 3Nd; FlashAttention B=64: B^2 + 3Nd)
    seq_lens = [256, 512, 1024, 2048, 4096, 8192]
    B_tile = 64
    d_head = 64
    # Peak workspace (3Nd for Q, K, V + score tile N^2 vs B^2) in binary MiB (1024^2 bytes, FP16);
    # in GPU hardware the B^2 tile resides in on-chip SRAM rather than HBM.
    n_heads = 16
    mem_std_mb = [n_heads * (L * L + 3 * L * d_head) * 2.0 / (1024**2) for L in seq_lens]
    mem_flash_mb = [n_heads * (B_tile * B_tile + 3 * L * d_head) * 2.0 / (1024**2) for L in seq_lens]

    # 2) Exact Monarch structured factorization M = P_out L P_mid R P_in on n = 64 unitary DFT matrix
    # Following Dao et al. (2022), for an integer divisor b | n (m = n // b), L has m blocks of size b x b
    # and R has b blocks of size m x m, storing n*(b + n/b) >= 2 n^{3/2} parameters (continuous lower bound
    # attained when n is a perfect square at b = sqrt(n); among divisors b | n, the optimal choice is closest
    # to sqrt(n) on a log scale; e.g., at prime n = 67, b in {1, 67} gives 4556 > 4489 unless padded).
    # At balance b = sqrt(n) = 8, parameter count is 1024 (4x compression) with O(n^{3/2}) matvec flops
    # via two batched block-diagonal products. Here we test 3 of the 7 divisors of n = 64: b in (4, 8, 16).
    # Exact projection onto Monarch class via rank-1 SVD on each (i1, j1) subblock of permuted target!
    n_m = 64
    F64 = sla.dft(n_m, scale="sqrtn")  # exact unitary 64x64 DFT matrix
    monarch_rows: list[dict[str, float]] = []
    for b in (4, 8, 16):
        m_blk = n_m // b
        # Monarch factorization for M = P_{(b,m)->(m,b)} blkdiag_m(L) P_{(m,b)->(b,m)} blkdiag_b(R) P_{(b,m)->(m,b)}
        # Equivalently, reshaping M_{i,j} with row (i1 in [m], i0 in [b]) and col (j1 in [b], j0 in [m]):
        # M[(i0, i1), (j1, j0)] = L[i1, i0, j1] * R[j1, i1, j0]  -> rank-1 in (i0, j0) for every fixed (i1, j1)!
        # Row index k = i0*m + i1 (i0 in [b], i1 in [m]), col index n = j0*b + j1 (j0 in [m], j1 in [b]):
        # k*n = i0*j0*N + i0*j1*m + i1*j0*b + i1*j1 => exact outer product in (i0, j0) for every fixed (i1, j1)!
        M_tensor = F64.reshape(b, m_blk, m_blk, b)  # axes: (i0, i1, j0, j1)
        M_hat_t = np.zeros_like(M_tensor, dtype=complex)
        for i1 in range(m_blk):
            for j1 in range(b):
                sub = M_tensor[:, i1, :, j1]  # shape (b, m_blk), exact rank 1 for DFT!
                u, s, vh = np.linalg.svd(sub, full_matrices=False)
                M_hat_t[:, i1, :, j1] = s[0] * np.outer(u[:, 0], vh[0, :])
        M_hat = M_hat_t.reshape(n_m, n_m)
        rel_err = float(np.linalg.norm(F64 - M_hat, "fro") / np.linalg.norm(F64, "fro"))
        # Parameter count of (L, R): m_blk * b^2 + b * m_blk^2 = n_m * (b + m_blk)
        params = int(n_m * (b + m_blk))
        monarch_rows.append(
            {
                "b": float(b),
                "params": float(params),
                "compression": float((n_m * n_m) / params),
                "rel_err": rel_err,
            }
        )

    return {
        "flash_parity_err": flash_parity_err,
        "seq_lens": seq_lens,
        "mem_std_mb": mem_std_mb,
        "mem_flash_mb": mem_flash_mb,
        "mem_ratio_8192": mem_std_mb[-1] / mem_flash_mb[-1],
        "monarch_rows": monarch_rows,
    }


def root_music_frequencies(
    R: np.ndarray,
    n_signals: int,
    coeff_tol: float = 1e-14,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate harmonic frequencies via Root-MUSIC with conjugate-reciprocal root pairing.

    Forms the Hermitian noise-projector polynomial p(z) = sum_{k=-(M-1)}^{M-1} c_k z^{k+M-1}
    where c_k = trace(P_noise, offset=k). Because p(z) is conjugate-reciprocal (c_{-k} = conj(c_k)),
    roots outside |z| = 1 occur in conjugate-reciprocal pairs (z, 1/conj(z)) and roots on |z| = 1
    occur with even multiplicity 2m. Each pair is matched via the symmetric Riemann-sphere
    chordal distance |z_i * conj(z_j) - 1| / sqrt((1 + |z_i|^2)(1 + |z_j|^2)), selecting one
    representative per pair (the member with |z| <= 1, giving m representatives for a unit-circle
    root of multiplicity 2m) before choosing the n_signals representatives closest to |z| = 1.
    Returns (phases, selected_roots) sorted by ascending distance to the unit circle.
    """
    R_arr = np.asarray(R, dtype=complex)
    M = R_arr.shape[0]
    if R_arr.shape != (M, M):
        raise ValueError("Covariance matrix R must be square.")
    if not (1 <= n_signals < M):
        raise ValueError("n_signals must satisfy 1 <= n_signals < M.")

    R_herm = 0.5 * (R_arr + R_arr.conj().T)
    _, evecs = np.linalg.eigh(R_herm)
    U_noise = evecs[:, : M - n_signals]
    P_noise = U_noise @ U_noise.conj().T

    coeffs = np.array(
        [np.trace(P_noise, offset=k) for k in range(M - 1, -M, -1)],
        dtype=complex,
    )
    max_c = float(np.max(np.abs(coeffs)))
    if max_c == 0.0:
        raise ValueError("Degenerate zero noise-projector polynomial.")
    # Symmetrically trim negligible leading and trailing coefficients to preserve reciprocity
    trim = 0
    while trim < M - 1 and max(abs(coeffs[trim]), abs(coeffs[-1 - trim])) <= coeff_tol * max_c:
        trim += 1
    if trim > 0:
        coeffs = coeffs[trim : len(coeffs) - trim]

    roots = np.roots(coeffs)
    if roots.size < 2 * n_signals:
        raise ValueError("Insufficient polynomial roots for requested n_signals.")

    # Pair all 2d roots into d conjugate-reciprocal pairs using Riemann-sphere chordal distance
    used = np.zeros(roots.size, dtype=bool)
    order = np.argsort(np.abs(roots))
    reps: list[complex] = []
    for idx in order:
        if used[idx]:
            continue
        used[idx] = True
        zi = roots[idx]
        avail = np.flatnonzero(~used)
        if avail.size == 0:
            reps.append(complex(zi))
            break
        zj = roots[avail]
        dist = np.abs(zi * np.conj(zj) - 1.0) / np.sqrt(
            (1.0 + np.abs(zi) ** 2) * (1.0 + np.abs(zj) ** 2)
        )
        partner = int(avail[int(np.argmin(dist))])
        used[partner] = True
        zp = roots[partner]
        rep = zi if abs(zi) <= abs(zp) else zp
        reps.append(complex(rep))

    reps_arr = np.asarray(reps, dtype=complex)
    chosen_idx = np.argsort(np.abs(1.0 - np.abs(reps_arr)))[:n_signals]
    selected_roots = reps_arr[chosen_idx]
    phases = np.angle(selected_roots)
    phases = np.where(np.isclose(phases, 0.0, atol=1e-15), 0.0, phases)
    return phases, selected_roots


def verify_dpp_exterior_volume_and_tensor_invariance() -> dict[str, float]:
    """Verify L-ensemble DPP partition identity & diversity ratio (exterior volume) and (1,1)-tensor contraction invariance."""
    from itertools import combinations

    rng = np.random.default_rng(1818)
    B = rng.normal(size=(4, 6))
    B[:, 1] = B[:, 0] + 0.05 * rng.normal(size=(4,))
    B /= np.linalg.norm(B, axis=0, keepdims=True)
    L = B.T @ B
    Z = float(np.linalg.det(np.eye(6) + L))
    minor_sum = 1.0
    for k in range(1, 7):
        for S in combinations(range(6), k):
            minor_sum += float(np.linalg.det(L[np.ix_(S, S)]))
    dpp_partition_err = float(abs(minor_sum - Z))
    p_dup = float(np.linalg.det(L[np.ix_([0, 1], [0, 1])]) / Z)
    p_div = float(np.linalg.det(L[np.ix_([0, 2], [0, 2])]) / Z)
    dpp_diversity_ratio = p_div / max(p_dup, 1e-15)

    T_t = rng.normal(size=(4, 4))
    P = rng.normal(size=(4, 4)) + 2.0 * np.eye(4)
    P_inv = np.linalg.inv(P)
    T_prime = np.einsum("ai,ij,jb->ab", P_inv, T_t, P)
    v = rng.normal(size=(4,))
    w = rng.normal(size=(4,))
    v_prime = P_inv @ v
    w_prime = P.T @ w
    trace_inv_err = float(abs(np.einsum("ii->", T_prime) - np.einsum("ii->", T_t)))
    scalar_inv_err = float(
        abs(np.einsum("ij,j,i->", T_prime, v_prime, w_prime) - np.einsum("ij,j,i->", T_t, v, w))
    )
    return {
        "dpp_partition_err": dpp_partition_err,
        "dpp_p_dup": p_dup,
        "dpp_p_div": p_div,
        "dpp_diversity_ratio": dpp_diversity_ratio,
        "tensor_trace_inv_err": trace_inv_err,
        "tensor_scalar_inv_err": scalar_inv_err,
    }


def main() -> None:
    tt = tensor_train_compression_study()
    for r in tt["rows"]:
        print(
            f"TT rank={int(r['rank'])}: params={int(r['tt_params'])}/{tt['full_params']} "
            f"({r['compression']:.1f}x), rel_err={r['rel_err']:.4e}"
        )
    cf = circulant_fft_benchmark()
    print(f"Circulant FFT parity={cf['parity_err']:.3e}, speedup@2048={cf['speedup_2048']:.1f}x")
    fm = flashattention_and_monarch_study()
    print(
        f"FlashAttention parity={fm['flash_parity_err']:.3e}, mem_ratio@8192={fm['mem_ratio_8192']:.1f}x"
    )
    for r in fm["monarch_rows"]:
        print(
            f"Monarch b={int(r['b'])}: params={int(r['params'])}/4096 "
            f"({r['compression']:.1f}x), DFT rel_err={r['rel_err']:.4e}"
        )
    print("DPP Exterior Volume & Tensor Invariance:", verify_dpp_exterior_volume_and_tensor_invariance())


if __name__ == "__main__":
    main()
