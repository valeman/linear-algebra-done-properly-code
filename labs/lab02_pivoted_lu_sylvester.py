"""Lab 02: Constructive Elimination, Pivoted LU, Schur Complements & Sylvester's Identity.

Companion executable laboratory for Chapter 2 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import time
import numpy as np
import sympy as sp


def lu_naive(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpivoted Doolittle LU factorization (for pedagogical stability comparison)."""
    n = A.shape[0]
    U = A.astype(float).copy()
    L = np.eye(n, dtype=float)
    for k in range(n - 1):
        pivot = U[k, k]
        if pivot == 0.0:
            raise ZeroDivisionError(f"Exact zero pivot at index {k}.")
        L[k + 1 :, k] = U[k + 1 :, k] / pivot
        U[k + 1 :, k:] -= np.outer(L[k + 1 :, k], U[k, k:])
    return L, U


def lu_partial_pivot(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Numerical IEEE-754 float64 Gaussian elimination with partial pivoting: P A = L U.

    Note: Converting inputs to float64 can lose precision on large integers (e.g., 2**53 + 1),
    so (-1)**swaps * prod(diag(U)) is a numerical determinant estimate rather than an exact
    integer/rational determinant.
    """
    n = A.shape[0]
    U = A.astype(float).copy()
    L = np.eye(n, dtype=float)
    P = np.eye(n, dtype=float)
    swaps = 0
    for k in range(n - 1):
        piv_rel = int(np.argmax(np.abs(U[k:, k])))
        piv_idx = k + piv_rel
        if U[piv_idx, k] == 0.0:
            continue
        if piv_idx != k:
            U[[k, piv_idx], :] = U[[piv_idx, k], :]
            P[[k, piv_idx], :] = P[[piv_idx, k], :]
            if k > 0:
                L[[k, piv_idx], :k] = L[[piv_idx, k], :k]
            swaps += 1
        L[k + 1 :, k] = U[k + 1 :, k] / U[k, k]
        U[k + 1 :, k:] -= np.outer(L[k + 1 :, k], U[k, k:])
    return P, L, U, swaps


def lu_complete_pivot(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian elimination with complete pivoting (P A Q = L U) using first row-major tie-breaking."""
    n = A.shape[0]
    U = A.astype(float).copy()
    L = np.eye(n, dtype=float)
    P = np.eye(n, dtype=float)
    Q = np.eye(n, dtype=float)
    for k in range(n - 1):
        sub = np.abs(U[k:, k:])
        rel_p, rel_q = np.unravel_index(int(np.argmax(sub)), sub.shape)
        piv_p, piv_q = k + int(rel_p), k + int(rel_q)
        if U[piv_p, piv_q] == 0.0:
            break
        if piv_p != k:
            U[[k, piv_p], :] = U[[piv_p, k], :]
            P[[k, piv_p], :] = P[[piv_p, k], :]
            if k > 0:
                L[[k, piv_p], :k] = L[[piv_p, k], :k]
        if piv_q != k:
            U[:, [k, piv_q]] = U[:, [piv_q, k]]
            Q[:, [k, piv_q]] = Q[:, [piv_q, k]]
        L[k + 1 :, k] = U[k + 1 :, k] / U[k, k]
        U[k + 1 :, k:] -= np.outer(L[k + 1 :, k], U[k, k:])
    return P, Q, L, U


def forward_sub(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve lower-triangular L y = b."""
    n = L.shape[0]
    y = np.zeros(n, dtype=float)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def backward_sub(U: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve upper-triangular U x = y."""
    n = U.shape[0]
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1 :] @ x[i + 1 :]) / U[i, i]
    return x


def solve_naive_vs_pivoted(eps_values: list[float] | None = None) -> list[dict[str, float]]:
    """Benchmark naive LU vs. partial-pivoted LU on the classic 2x2 small-pivot system."""
    if eps_values is None:
        eps_values = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 1e-16]
    x_true = np.array([1.0, 1.0])
    rows: list[dict[str, float]] = []
    for eps in eps_values:
        A = np.array([[eps, 1.0], [1.0, 1.0]], dtype=float)
        b = np.array([1.0 + eps, 2.0], dtype=float)

        L_n, U_n = lu_naive(A)
        x_naive = backward_sub(U_n, forward_sub(L_n, b))

        P, L_p, U_p, _ = lu_partial_pivot(A)
        x_piv = backward_sub(U_p, forward_sub(L_p, P @ b))

        norm_A = float(np.linalg.norm(A, np.inf))
        err_naive = float(np.linalg.norm(x_naive - x_true, np.inf) / np.linalg.norm(x_true, np.inf))
        err_piv = float(np.linalg.norm(x_piv - x_true, np.inf) / np.linalg.norm(x_true, np.inf))
        res_naive = float(
            np.linalg.norm(A @ x_naive - b, np.inf)
            / (norm_A * max(float(np.linalg.norm(x_naive, np.inf)), 1e-30))
        )
        res_piv = float(
            np.linalg.norm(A @ x_piv - b, np.inf)
            / (norm_A * max(float(np.linalg.norm(x_piv, np.inf)), 1e-30))
        )
        rows.append(
            {
                "eps": eps,
                "err_naive": err_naive,
                "err_piv": err_piv,
                "res_naive": res_naive,
                "res_piv": res_piv,
            }
        )
    return rows


def wilkinson_growth_matrix(n: int) -> np.ndarray:
    """Construct the n x n Wilkinson matrix whose partial-pivoting growth factor is 2^(n-1)."""
    W = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i):
            W[i, j] = -1.0
        W[i, n - 1] = 1.0
    return W


def growth_factor_benchmark(sizes: list[int] | None = None, seed: int = 7) -> list[dict[str, float]]:
    """Compare partial-pivoting growth factor rho = max|U_ij| / max|A_ij| on random vs. Wilkinson matrices."""
    if sizes is None:
        sizes = [4, 8, 12, 16, 20, 24]
    rng = np.random.default_rng(seed)
    results: list[dict[str, float]] = []
    for n in sizes:
        A_rand = rng.standard_normal((n, n))
        _, _, U_r, _ = lu_partial_pivot(A_rand)
        rho_rand = float(np.max(np.abs(U_r)) / np.max(np.abs(A_rand)))

        W = wilkinson_growth_matrix(n)
        _, _, U_w, _ = lu_partial_pivot(W)
        rho_wilk = float(np.max(np.abs(U_w)) / np.max(np.abs(W)))
        results.append(
            {
                "n": float(n),
                "rho_random": rho_rand,
                "rho_wilkinson": rho_wilk,
                "theoretical_bound": float(2 ** (n - 1)),
            }
        )
    return results


def verify_schur_complement_symbolic() -> dict[str, bool]:
    """Exact rational check of det(M) = det(A) det(D - C A^{-1} B) and Banachiewicz block inverse
    on a fixed 4x4 block example (see Chapter 2 text for the general proof).
    """
    A = sp.Matrix([[2, 1], [1, 3]])
    B = sp.Matrix([[1, -1], [2, 0]])
    C = sp.Matrix([[0, 2], [-1, 1]])
    D = sp.Matrix([[4, 1], [1, 5]])

    M = sp.BlockMatrix([[A, B], [C, D]]).as_explicit()
    S = D - C * A.inv() * B

    det_identity = sp.simplify(M.det() - A.det() * S.det()) == 0

    A_inv = A.inv()
    S_inv = S.inv()
    top_left = A_inv + A_inv * B * S_inv * C * A_inv
    top_right = -A_inv * B * S_inv
    bot_left = -S_inv * C * A_inv
    bot_right = S_inv
    M_inv_schur = sp.BlockMatrix([[top_left, top_right], [bot_left, bot_right]]).as_explicit()
    inv_identity = sp.simplify(M * M_inv_schur - sp.eye(4)) == sp.zeros(4)

    return {"det_identity": bool(det_identity), "block_inverse_identity": bool(inv_identity)}


def verify_sylvester_bordered_minors_symbolic() -> dict[str, object]:
    """Exact rational check of Sylvester's bordered-minors determinant identity on a fixed 5x5 example
    (see Chapter 2 text for the general proof).

    For A in Q^{n x n} with nonsingular leading p x p minor Delta_p = det(A_{11}),
    let b_{ij} = det(bordered (p+1)x(p+1) submatrix using rows 1..p, p+i and cols 1..p, p+j)
    for 1 <= i, j <= n - p. Then:
        det(B) = (Delta_p)^(n - p - 1) * det(A).
    """
    A = sp.Matrix(
        [
            [2, 1, 0, -1, 3],
            [1, 3, 2, 1, 0],
            [0, -1, 4, 2, 1],
            [2, 0, 1, 5, -2],
            [-1, 2, 1, 0, 3],
        ]
    )
    n, p = 5, 2
    delta_p = A[:p, :p].det()
    m = n - p
    B = sp.zeros(m, m)
    for i in range(m):
        for j in range(m):
            rows = list(range(p)) + [p + i]
            cols = list(range(p)) + [p + j]
            B[i, j] = A.extract(rows, cols).det()

    lhs = B.det()
    rhs = (delta_p ** (n - p - 1)) * A.det()
    return {
        "n": n,
        "p": p,
        "delta_p": int(delta_p),
        "det_A": int(A.det()),
        "det_B": int(lhs),
        "rhs": int(rhs),
        "identity_holds": bool(lhs == rhs),
    }


def verify_sylvester_rank_k_speedup(
    dims: list[int] | None = None, k: int = 4, n_repeats: int = 11, seed: int = 123
) -> list[dict[str, float]]:
    """Verify det(I_m + U V^T) = det(I_k + V^T U) and measure warmed-up median runtime scaling."""
    if dims is None:
        dims = [64, 128, 256, 512, 1024]
    rng = np.random.default_rng(seed)
    # Untimed BLAS/LAPACK warmup to eliminate cold-start timing spikes at small m
    for _ in range(5):
        W = np.eye(64) + rng.standard_normal((64, k)) @ rng.standard_normal((k, 64)) / 64.0
        np.linalg.slogdet(W)

    rows: list[dict[str, float]] = []
    for m in dims:
        U = rng.standard_normal((m, k)) / np.sqrt(m)
        V = rng.standard_normal((m, k)) / np.sqrt(m)

        # Warm-up one untimed run per size, then take median of n_repeats timed trials
        np.linalg.slogdet(np.eye(m) + U @ V.T)
        np.linalg.slogdet(np.eye(k) + V.T @ U)

        direct_times: list[float] = []
        sylv_times: list[float] = []
        sign_d, logdet_d = 1.0, 0.0
        sign_s, logdet_s = 1.0, 0.0
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            M = np.eye(m) + U @ V.T
            sign_d, logdet_d = np.linalg.slogdet(M)
            direct_times.append(time.perf_counter() - t0)

            t1 = time.perf_counter()
            K = np.eye(k) + V.T @ U
            sign_s, logdet_s = np.linalg.slogdet(K)
            sylv_times.append(time.perf_counter() - t1)

        t_direct = float(np.median(direct_times))
        t_sylv = float(np.median(sylv_times))
        rel_err = float(abs(logdet_d - logdet_s) / max(abs(logdet_d), 1e-12))
        rows.append(
            {
                "m": float(m),
                "k": float(k),
                "sign_match": float(sign_d == sign_s),
                "logdet_direct": float(logdet_d),
                "logdet_sylvester": float(logdet_s),
                "rel_err": rel_err,
                "t_direct_ms": t_direct * 1e3,
                "t_sylvester_ms": t_sylv * 1e3,
                "speedup": t_direct / max(t_sylv, 1e-12),
            }
        )
    return rows


def determinant_from_plu(A: np.ndarray) -> float:
    """Estimate det(A) in IEEE-754 float64 via (-1)^swaps * prod(diag(U)) from partial-pivoted LU.

    Exact in exact arithmetic; in float64 it is subject to input-conversion rounding,
    cancellation, and overflow/underflow for large matrices (prefer slogdet at scale).
    """
    _, _, U, swaps = lu_partial_pivot(A)
    return float(((-1) ** swaps) * np.prod(np.diag(U)))


def gp_marginal_log_likelihood_woodbury(
    m: int = 512, k: int = 8, noise_var: float = 0.25, n_repeats: int = 7, seed: int = 11
) -> dict[str, float]:
    """Compare dense O(m^3) GP marginal log-likelihood vs. O(m k^2 + k^3) Woodbury + Sylvester.

    Model: K = sigma^2 I_m + Phi Sigma Phi^T, where Phi in R^{m x k} and Sigma = I_k.
    Marginal log-likelihood (up to -m/2 log(2 pi)):
        L = -0.5 * (y^T K^{-1} y + log det K).
    """
    rng = np.random.default_rng(seed)
    Phi = rng.standard_normal((m, k)) / np.sqrt(k)
    y = rng.standard_normal(m)
    inv_s2 = 1.0 / noise_var

    # Warm-up one untimed pass for both paths
    K_w = noise_var * np.eye(m) + Phi @ Phi.T
    np.linalg.slogdet(K_w)
    np.linalg.solve(K_w, y)
    M_w = np.eye(k) + inv_s2 * (Phi.T @ Phi)
    np.linalg.slogdet(M_w)
    np.linalg.solve(M_w, Phi.T @ y)

    dense_times: list[float] = []
    fast_times: list[float] = []
    nll_dense = 0.0
    nll_fast = 0.0
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        K_dense = noise_var * np.eye(m) + Phi @ Phi.T
        _, logdet_dense = np.linalg.slogdet(K_dense)
        quad_dense = float(y @ np.linalg.solve(K_dense, y))
        nll_dense = 0.5 * (quad_dense + logdet_dense)
        dense_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        M_k = np.eye(k) + inv_s2 * (Phi.T @ Phi)
        _, logdet_k = np.linalg.slogdet(M_k)
        logdet_sylv = m * np.log(noise_var) + logdet_k
        Phi_t_y = Phi.T @ y
        quad_woodbury = inv_s2 * float(y @ y) - (inv_s2**2) * float(
            Phi_t_y @ np.linalg.solve(M_k, Phi_t_y)
        )
        nll_fast = 0.5 * (quad_woodbury + logdet_sylv)
        fast_times.append(time.perf_counter() - t1)

    t_dense = float(np.median(dense_times))
    t_fast = float(np.median(fast_times))
    return {
        "m": float(m),
        "k": float(k),
        "nll_dense": float(nll_dense),
        "nll_fast": float(nll_fast),
        "rel_err": float(abs(nll_dense - nll_fast) / abs(nll_dense)),
        "t_dense_ms": t_dense * 1e3,
        "t_fast_ms": t_fast * 1e3,
        "speedup": t_dense / max(t_fast, 1e-12),
    }


def mixed_precision_iterative_refinement(
    n: int = 32, cond: float = 100.0, n_steps: int = 4, seed: int = 19
) -> dict[str, object]:
    """Demonstrate iterative refinement with FP16-rounded LU factors and FP64 residuals.

    Simulates quantized factors in float64 arrays by rounding A to FP16, factoring in FP64,
    and rounding L, U to FP16, then solving triangular systems via O(n^2) forward/backward
    substitution against the original FP64 right-hand side b. The initial entry rel_errs[0]
    is therefore the unrefined solve with FP16-rounded factors (not a pure FP16 solve).
    """
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sigmas = np.geomspace(1.0, 1.0 / cond, n)
    A = (U * sigmas) @ V.T
    x_true = rng.standard_normal(n)
    b = A @ x_true

    # Simulate quantized factors: round input to FP16, factor in FP64, round L/U to FP16
    A16 = A.astype(np.float16).astype(np.float64)
    P, L, U_fac, _ = lu_partial_pivot(A16)
    L16 = L.astype(np.float16).astype(np.float64)
    U16 = U_fac.astype(np.float16).astype(np.float64)

    def solve_low_prec(rhs: np.ndarray) -> np.ndarray:
        y = forward_sub(L16, P @ rhs)
        return backward_sub(U16, y)

    x = solve_low_prec(b)
    rel_errs = [float(np.linalg.norm(x - x_true) / np.linalg.norm(x_true))]
    for _ in range(n_steps):
        r = b - A @ x  # High-precision residual
        dx = solve_low_prec(r)
        x = x + dx
        rel_errs.append(float(np.linalg.norm(x - x_true) / np.linalg.norm(x_true)))
    return {
        "cond": cond,
        "rel_errs": rel_errs,
        "unrefined_fp16_factors_err": rel_errs[0],
        "initial_fp16_err": rel_errs[0],
        "refined_err": rel_errs[-1],
    }


def normalizing_flow_affine_coupling_jacobian(d: int = 8, seed: int = 5) -> dict[str, float]:
    """Verify triangular Jacobian log-determinant of a RealNVP affine coupling layer.

    y_1 = x_1, y_2 = x_2 * exp(s(x_1)) + t(x_1) has lower-triangular Jacobian with
    exact log|det J| = sum(s(x_1)), costing O(d) instead of O(d^3).
    """
    rng = np.random.default_rng(seed)
    d1 = d // 2
    d2 = d - d1
    W_s = rng.standard_normal((d2, d1)) * 0.3
    W_t = rng.standard_normal((d2, d1)) * 0.5
    x = rng.standard_normal(d)

    def forward(z: np.ndarray) -> np.ndarray:
        z1, z2 = z[:d1], z[d1:]
        s = np.tanh(W_s @ z1)
        t = W_t @ z1
        return np.concatenate([z1, z2 * np.exp(s) + t])

    # Finite-difference full d x d Jacobian
    eps = 1e-7
    J = np.zeros((d, d), dtype=float)
    for j in range(d):
        e = np.zeros(d)
        e[j] = eps
        J[:, j] = (forward(x + e) - forward(x - e)) / (2 * eps)

    _, logdet_full = np.linalg.slogdet(J)
    logdet_closed = float(np.sum(np.tanh(W_s @ x[:d1])))
    upper_right_max = float(np.max(np.abs(J[:d1, d1:])))
    return {
        "logdet_closed": logdet_closed,
        "logdet_full": float(logdet_full),
        "abs_err": float(abs(logdet_closed - logdet_full)),
        "upper_right_max": upper_right_max,
    }


def _quantize_bf16(arr: np.ndarray) -> np.ndarray:
    """Simulate IEEE bfloat16 (1 sign, 8 exponent, 7 mantissa bits) via round-to-nearest-even from FP32."""
    u32 = arr.astype(np.float32).view(np.uint32)
    # Round-to-nearest-even before truncating lower 16 mantissa bits
    rounding_bias = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    bf16_u32 = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return bf16_u32.view(np.float32).astype(np.float64)


def mixed_precision_conditioning_benchmark() -> list[dict[str, float]]:
    """Compare BF16, FP16, FP32, and FP64 input-quantized solve accuracy across condition numbers."""
    rows: list[dict[str, float]] = []
    for cond_target in [1e1, 1e2, 1e3, 1e4]:
        rng = np.random.default_rng(42)
        n = 8
        U, _ = np.linalg.qr(rng.standard_normal((n, n)))
        V, _ = np.linalg.qr(rng.standard_normal((n, n)))
        s = np.geomspace(1.0, 1.0 / cond_target, n)
        A64 = (U * s) @ V.T
        x_true = np.ones(n, dtype=np.float64)
        b64 = A64 @ x_true

        # Simulated BF16 inputs solved in high-precision accumulation
        x_bf16 = np.linalg.solve(_quantize_bf16(A64), _quantize_bf16(b64))
        err_by_dtype: dict[str, float] = {
            "bf16": float(np.linalg.norm(x_bf16 - x_true, np.inf) / np.linalg.norm(x_true, np.inf))
        }
        for label, dt in [("fp16", np.float16), ("fp32", np.float32), ("fp64", np.float64)]:
            A_q = A64.astype(dt).astype(np.float64)
            b_q = b64.astype(dt).astype(np.float64)
            x_hat = np.linalg.solve(A_q, b_q)
            err_by_dtype[label] = float(
                np.linalg.norm(x_hat - x_true, np.inf) / np.linalg.norm(x_true, np.inf)
            )
        rows.append({"cond": cond_target, **err_by_dtype})
    return rows


def verify_exterior_compound_cauchy_binet() -> dict[str, float]:
    """Verify k-th exterior compound matrix functoriality C_k(AB) = C_k(A) C_k(B)."""
    from itertools import combinations

    rng = np.random.default_rng(202)
    A = rng.normal(size=(4, 5))
    B = rng.normal(size=(5, 4))
    k = 2

    def compound(M: np.ndarray, order: int) -> np.ndarray:
        rows = list(combinations(range(M.shape[0]), order))
        cols = list(combinations(range(M.shape[1]), order))
        C = np.empty((len(rows), len(cols)), dtype=float)
        for i, r_idx in enumerate(rows):
            for j, c_idx in enumerate(cols):
                C[i, j] = np.linalg.det(M[np.ix_(r_idx, c_idx)])
        return C

    C_AB = compound(A @ B, k)
    C_A_C_B = compound(A, k) @ compound(B, k)
    functor_err = float(np.linalg.norm(C_AB - C_A_C_B))
    # Top exterior power k=4 of AB equals det(AB)
    top_err = float(abs(compound(A @ B, 4)[0, 0] - np.linalg.det(A @ B)))
    return {"compound_k2_err": functor_err, "top_exterior_det_err": top_err}


if __name__ == "__main__":
    print("=== Lab 02: Elimination, Pivoting, Schur & Sylvester ===")
    for row in solve_naive_vs_pivoted():
        print(
            f"eps={row['eps']:.0e} | naive_err={row['err_naive']:.2e} | piv_err={row['err_piv']:.2e}"
        )
    print("Schur symbolic:", verify_schur_complement_symbolic())
    print("Sylvester bordered minors:", verify_sylvester_bordered_minors_symbolic())
    for row in verify_sylvester_rank_k_speedup():
        print(
            f"m={int(row['m']):4d} | direct={row['t_direct_ms']:.3f}ms | "
            f"sylv={row['t_sylvester_ms']:.4f}ms | speedup={row['speedup']:.1f}x | err={row['rel_err']:.2e}"
        )
    print("GP Woodbury+Sylvester:", gp_marginal_log_likelihood_woodbury())
    print("RealNVP coupling Jacobian:", normalizing_flow_affine_coupling_jacobian())
    print("Mixed precision conditioning:", mixed_precision_conditioning_benchmark())
    print("Exterior compound Cauchy-Binet:", verify_exterior_compound_cauchy_binet())
