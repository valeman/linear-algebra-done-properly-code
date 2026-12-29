"""Lab 16: Conditioning, Mixed-Precision Stability, CG/GMRES & Stochastic Lanczos Quadrature.

Companion executable laboratory for Chapter 16 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import sympy as sp


def verify_cg_finite_termination_symbolic() -> dict[str, object]:
    """Symbolically verify Conjugate Gradient exact 3-step termination and A-conjugacy
    of search directions on an exact 3x3 SPD integer matrix.
    """
    A = sp.Matrix([[4, 1, 0], [1, 3, 1], [0, 1, 2]])
    b = sp.Matrix([1, 2, 3])
    x = sp.zeros(3, 1)
    r = b - A * x
    p = r.copy()
    ps = [p.copy()]
    rs = [r.copy()]
    for _ in range(3):
        Ap = A * p
        alpha = (r.T * r)[0] / (p.T * Ap)[0]
        x = x + alpha * p
        r_new = r - alpha * Ap
        if r_new == sp.zeros(3, 1):
            break
        beta = (r_new.T * r_new)[0] / (r.T * r)[0]
        p = r_new + beta * p
        r = r_new
        ps.append(p.copy())
        rs.append(r.copy())

    exact_sol = A.LUsolve(b)
    # Check pairwise A-conjugacy p_i^T A p_j = 0 for i != j
    a_conj_ok = all((ps[i].T * A * ps[j])[0] == 0 for i in range(len(ps)) for j in range(i + 1, len(ps)))
    r_orth_ok = all((rs[i].T * rs[j])[0] == 0 for i in range(len(rs)) for j in range(i + 1, len(rs)))
    return {
        "n_steps": len(ps),
        "x_cg": [str(x[i]) for i in range(3)],
        "exact_match": bool(x == exact_sol),
        "a_conjugate_ok": bool(a_conj_ok),
        "r_orthogonal_ok": bool(r_orth_ok),
    }


def conjugate_gradient(
    A: np.ndarray,
    b: np.ndarray,
    M_inv: np.ndarray | None = None,
    max_iter: int = 80,
    x_true: np.ndarray | None = None,
    tol: float = 1e-14,
) -> tuple[np.ndarray, list[float], list[float]]:
    """Run (Preconditioned) Conjugate Gradient on SPD A x = b, tracking relative residual
    ||r_k||_2 / ||b||_2 and (when x_true is provided) exact relative A-norm error
    ||x_k - x*||_A / ||x_0 - x*||_A.
    """
    n = b.shape[0]
    x = np.zeros(n, dtype=float)
    b_norm = float(np.linalg.norm(b))
    if b_norm == 0.0:
        return x, [0.0], ([0.0] if x_true is not None else [])

    r = b - A @ x
    z = r if M_inv is None else (M_inv @ r)
    p = z.copy()
    rz = float(np.dot(r, z))
    r_rel = float(np.linalg.norm(r)) / b_norm
    rel_res = [r_rel]
    if x_true is not None:
        e0_sq = float(x_true @ (A @ x_true))
        e0_a = float(np.sqrt(e0_sq)) if e0_sq > 0.0 else 0.0
        a_errs = [1.0 if e0_a > 0.0 else 0.0]
    else:
        e0_a = 1.0
        a_errs = []

    if r_rel <= tol:
        return x, rel_res, a_errs

    for _ in range(max_iter):
        Ap = A @ p
        pAp = float(np.dot(p, Ap))
        if pAp <= 0.0 or not np.isfinite(pAp):
            break
        alpha = rz / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        r_rel = float(np.linalg.norm(r)) / b_norm
        rel_res.append(r_rel)
        if x_true is not None:
            e = x - x_true
            if e0_a > 0.0:
                a_errs.append(max(float(np.sqrt(max(float(e @ (A @ e)), 0.0))) / e0_a, 1e-16))
            else:
                a_errs.append(0.0)
        if r_rel <= tol:
            break
        z = r if M_inv is None else (M_inv @ r)
        rz_new = float(np.dot(r, z))
        if rz_new <= 0.0 or not np.isfinite(rz_new):
            break
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new

    # Verify true residual at exit against the original system
    true_rel = float(np.linalg.norm(b - A @ x)) / b_norm
    rel_res[-1] = true_rel
    return x, rel_res, a_errs


def gmres_arnoldi(
    A: np.ndarray, b: np.ndarray, max_iter: int = 40, tol: float = 1e-14
) -> tuple[np.ndarray, list[float]]:
    """Full GMRES via Modified Gram-Schmidt Arnoldi factorization A Q_k = Q_{k+1} H_{k+1,k}
    with scale-invariant Arnoldi breakdown detection and true-residual verification.
    """
    n = b.shape[0]
    x = np.zeros(n, dtype=float)
    b_norm = float(np.linalg.norm(b))
    if b_norm == 0.0:
        return x, [0.0]

    m_cap = min(max_iter, n)
    Q = np.zeros((n, m_cap + 1), dtype=float)
    H = np.zeros((m_cap + 1, m_cap), dtype=float)
    Q[:, 0] = b / b_norm
    rel_res = [1.0]

    for k in range(m_cap):
        v = A @ Q[:, k]
        v_raw_norm = float(np.linalg.norm(v))
        for j in range(k + 1):
            H[j, k] = float(np.dot(Q[:, j], v))
            v = v - H[j, k] * Q[:, j]
        h_next = float(np.linalg.norm(v))
        H[k + 1, k] = h_next
        breakdown = (v_raw_norm == 0.0) or (h_next <= 1e-14 * v_raw_norm)
        if not breakdown:
            Q[:, k + 1] = v / h_next

        e1 = np.zeros(k + 2, dtype=float)
        e1[0] = b_norm
        if breakdown:
            # Invariant subspace reached (happy or singular breakdown): solve reduced system
            H_sub = H[: k + 1, : k + 1]
            y, *_ = np.linalg.lstsq(H_sub, e1[: k + 1], rcond=None)
        else:
            y, *_ = np.linalg.lstsq(H[: k + 2, : k + 1], e1, rcond=None)
        x = Q[:, : k + 1] @ y
        r_norm = float(np.linalg.norm(b - A @ x)) / b_norm
        rel_res.append(r_norm)
        if r_norm <= tol or breakdown:
            break
    return x, rel_res


def cg_preconditioning_and_gmres_study(n: int = 80, seed: int = 17) -> dict[str, object]:
    """Benchmark unpreconditioned CG vs Jacobi-preconditioned CG vs Chebyshev error bound
    on an ill-conditioned SPD matrix (kappa ~ 2500), plus GMRES on a non-symmetric matrix.
    """
    rng = np.random.default_rng(seed)
    # 1) SPD diagonally scaled system: D^{-1/2} A D^{-1/2} has much tighter spectrum than A
    d_scale = np.geomspace(1.0, 50.0, n)
    # Well-conditioned tridiagonal core B (kappa ~ 5) conjugated by D -> kappa(A) ~ 12,000
    B = np.diag(np.full(n, 2.5)) - 0.5 * np.diag(np.ones(n - 1), 1) - 0.5 * np.diag(np.ones(n - 1), -1)
    A = (d_scale[:, None] * B) * d_scale[None, :]
    b = rng.standard_normal(n)

    kappa_A = float(np.linalg.cond(A, 2))
    M_inv = np.diag(1.0 / np.diag(A))
    A_pre = np.diag(1.0 / np.sqrt(np.diag(A))) @ A @ np.diag(1.0 / np.sqrt(np.diag(A)))
    kappa_pre = float(np.linalg.cond(A_pre, 2))

    x_true = sla.solve(A, b, assume_a="pos")
    x_cg, res_cg, aerr_cg = conjugate_gradient(A, b, M_inv=None, max_iter=70, x_true=x_true)
    x_pcg, res_pcg, aerr_pcg = conjugate_gradient(A, b, M_inv=M_inv, max_iter=70, x_true=x_true)

    # Chebyshev bound factor ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^k
    q_cheb = (np.sqrt(kappa_A) - 1.0) / (np.sqrt(kappa_A) + 1.0)

    # 2) Non-symmetric matrix for GMRES: I + skew + mild coupling
    G = rng.standard_normal((n, n)) / np.sqrt(n)
    A_ns = 2.2 * np.eye(n) + 0.6 * (G - G.T) + 0.25 * G
    b_ns = rng.standard_normal(n)
    x_gm, res_gm = gmres_arnoldi(A_ns, b_ns, max_iter=40)
    gm_true_err = float(np.linalg.norm(x_gm - sla.solve(A_ns, b_ns)) / np.linalg.norm(sla.solve(A_ns, b_ns)))

    return {
        "kappa_A": kappa_A,
        "kappa_pre": kappa_pre,
        "res_cg": res_cg,
        "res_pcg": res_pcg,
        "aerr_cg": aerr_cg,
        "aerr_pcg": aerr_pcg,
        "q_cheb": float(q_cheb),
        "cg_steps": len(res_cg) - 1,
        "pcg_steps": len(res_pcg) - 1,
        "pcg_sol_err": float(np.linalg.norm(x_pcg - x_true) / np.linalg.norm(x_true)),
        "pcg_final_res": res_pcg[-1],
        "res_gmres": res_gm,
        "gmres_steps": len(res_gm) - 1,
        "gmres_sol_err": gm_true_err,
        "gmres_final_res": res_gm[-1],
    }


def lanczos_tridiag(mat: np.ndarray, v0: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Run up to m steps of symmetric Lanczos tridiagonalization starting from vector v0
    with scale-invariant invariant-subspace breakdown detection.
    """
    v0_norm = float(np.linalg.norm(v0))
    if v0_norm == 0.0 or m <= 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    alphas = np.zeros(m, dtype=float)
    betas = np.zeros(m - 1, dtype=float)
    q_prev = np.zeros_like(v0, dtype=float)
    q = v0.astype(float) / v0_norm
    for j in range(m):
        w = mat @ q
        w_raw_norm = float(np.linalg.norm(w))
        if j > 0:
            w = w - betas[j - 1] * q_prev
        alphas[j] = float(np.dot(q, w))
        w = w - alphas[j] * q
        if j < m - 1:
            b_val = float(np.linalg.norm(w))
            scale = max(w_raw_norm, abs(alphas[j]), betas[j - 1] if j > 0 else 0.0)
            if b_val == 0.0 or (scale > 0.0 and b_val <= 1e-14 * scale):
                return alphas[: j + 1], betas[:j]
            betas[j] = b_val
            q_prev = q
            q = w / b_val
    return alphas, betas


def stochastic_lanczos_quadrature_study(
    n: int = 200, m_lanczos: int = 18, n_probes: int = 32, seed: int = 23
) -> dict[str, object]:
    """Estimate log det(H) and spectral density of a synthetic neural Hessian H (200x200)
    using Stochastic Lanczos Quadrature (SLQ) with Rademacher probes (Golub-Welsch rule).
    """
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    # Realistic regularized neural Hessian spectrum (H + I): bulk in [1.2, 3.0] + 8 outlier spikes up to 16.0
    bulk = np.linspace(1.2, 3.0, n - 8)
    spikes = np.linspace(5.0, 16.0, 8)
    eigs_true = np.concatenate([bulk, spikes])
    H = Q @ np.diag(eigs_true) @ Q.T

    exact_logdet = float(np.sum(np.log(eigs_true)))

    est_probes: list[float] = []
    all_nodes: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    for _ in range(n_probes):
        v = rng.choice([-1.0, 1.0], size=n)
        al, be = lanczos_tridiag(H, v, m_lanczos)
        theta, S = sla.eigh_tridiagonal(al, be)
        weights = S[0, :] ** 2
        if np.any(theta <= 0.0):
            raise ValueError("Nonpositive Lanczos Ritz value encountered for SPD log-det.")
        est_probes.append(float(n * np.sum(weights * np.log(theta))))
        all_nodes.append(theta)
        all_weights.append(weights)

    slq_logdet = float(np.mean(est_probes))
    slq_rel_err = abs(slq_logdet - exact_logdet) / abs(exact_logdet)

    # Smooth Gaussian-kernel spectral density comparison (exact vs SLQ) covering all 8 spikes up to 16.0
    grid = np.linspace(0.0, 17.5, 350)
    sigma = 0.28
    dens_exact = np.mean(np.exp(-0.5 * ((grid[:, None] - eigs_true[None, :]) / sigma) ** 2), axis=1) / (
        sigma * np.sqrt(2.0 * np.pi)
    )
    dens_slq = np.zeros_like(grid)
    for nodes, wts in zip(all_nodes, all_weights):
        dens_slq += np.sum(
            wts[None, :] * np.exp(-0.5 * ((grid[:, None] - nodes[None, :]) / sigma) ** 2), axis=1
        ) / (sigma * np.sqrt(2.0 * np.pi))
    dens_slq /= n_probes

    return {
        "n": n,
        "m_lanczos": m_lanczos,
        "n_probes": n_probes,
        "exact_logdet": exact_logdet,
        "slq_logdet": slq_logdet,
        "slq_rel_err": slq_rel_err,
        "grid": grid,
        "dens_exact": dens_exact,
        "dens_slq": dens_slq,
    }


def kahan_sum_fp32(vals: np.ndarray) -> float:
    """Kahan compensated summation in FP32 eliminating O(n u) drift."""
    total = np.float32(0.0)
    comp = np.float32(0.0)
    for v in vals.astype(np.float32):
        y = np.float32(v - comp)
        t = np.float32(total + y)
        comp = np.float32(np.float32(t - total) - y)
        total = t
    return float(total)


def mixed_precision_dot_and_kahan_study(seed: int = 31) -> dict[str, object]:
    """Compare FP16, BF16-simulated, FP32, Kahan-compensated FP32, and mixed-precision
    (FP16 inputs + FP32 accumulation) relative dot-product error across N in [64, 16384].
    """
    rng = np.random.default_rng(seed)

    def to_bf16(arr: np.ndarray) -> np.ndarray:
        # Round IEEE 754 float32 mantissa to 7 bits (BF16: 1 sign + 8 exp + 7 mantissa)
        f32 = arr.astype(np.float32)
        u32 = f32.view(np.uint32)
        u32_r = (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
        return u32_r.view(np.float32)

    ns = [64, 256, 1024, 4096, 16384]
    err_fp16: list[float] = []
    err_bf16: list[float] = []
    err_mixed: list[float] = []
    err_fp32: list[float] = []
    err_kahan: list[float] = []
    for n_len in ns:
        x = rng.standard_normal(n_len) * 0.4 + 0.55
        y = rng.standard_normal(n_len) * 0.4 + 0.55
        exact = float(np.dot(x, y))

        # Naive sequential FP16 accumulation (exposes catastrophic FP16 swamping at large N)
        x16 = x.astype(np.float16)
        y16 = y.astype(np.float16)
        prod16 = (x16 * y16).astype(np.float16)
        s16 = np.float16(0.0)
        for chunk in np.array_split(prod16, max(1, n_len // 4)):
            s16 = np.float16(s16 + np.sum(chunk, dtype=np.float16))
        err_fp16.append(abs(float(s16) - exact) / abs(exact))

        # BF16 sequential accumulation (simulated via block-wise BF16 rounding)
        xb = to_bf16(x)
        yb = to_bf16(y)
        sb = np.float32(0.0)
        for chunk in np.array_split(to_bf16(xb * yb), max(1, n_len // 4)):
            sb = to_bf16(np.array([sb + np.sum(chunk, dtype=np.float32)], dtype=np.float32))[0]
        err_bf16.append(abs(float(sb) - exact) / abs(exact))

        # Mixed precision: FP16 storage, FP32 accumulation (Tensor Core standard)
        s_mix = float(np.sum(x16.astype(np.float32) * y16.astype(np.float32), dtype=np.float32))
        err_mixed.append(abs(s_mix - exact) / abs(exact))

        # Pure FP32 and Kahan-compensated FP32
        p32 = x.astype(np.float32) * y.astype(np.float32)
        s32 = float(np.dot(x.astype(np.float32), y.astype(np.float32)))
        err_fp32.append(max(abs(s32 - exact) / abs(exact), 1e-10))
        s_kahan = kahan_sum_fp32(p32)
        err_kahan.append(max(abs(s_kahan - exact) / abs(exact), 1e-10))

    return {
        "ns": ns,
        "err_fp16": err_fp16,
        "err_bf16": err_bf16,
        "err_mixed": err_mixed,
        "err_fp32": err_fp32,
        "err_kahan": err_kahan,
    }


def main() -> None:
    sym = verify_cg_finite_termination_symbolic()
    print("Symbolic CG:", sym)
    cg = cg_preconditioning_and_gmres_study()
    print(
        f"CG: kappa={cg['kappa_A']:.1f} -> PCG kappa={cg['kappa_pre']:.2f}; "
        f"steps CG={cg['cg_steps']} vs PCG={cg['pcg_steps']} (sol_err={cg['pcg_sol_err']:.2e}); "
        f"GMRES steps={cg['gmres_steps']} (sol_err={cg['gmres_sol_err']:.2e})"
    )
    slq = stochastic_lanczos_quadrature_study()
    print(
        f"SLQ: exact_logdet={slq['exact_logdet']:.4f}, slq={slq['slq_logdet']:.4f}, "
        f"rel_err={slq['slq_rel_err']:.4f}"
    )
    mp = mixed_precision_dot_and_kahan_study()
    print(
        f"Mixed-precision at N=16384: fp16={mp['err_fp16'][-1]:.3e}, bf16={mp['err_bf16'][-1]:.3e}, "
        f"mixed_fp16_fp32={mp['err_mixed'][-1]:.3e}, fp32={mp['err_fp32'][-1]:.3e}"
    )


if __name__ == "__main__":
    main()
