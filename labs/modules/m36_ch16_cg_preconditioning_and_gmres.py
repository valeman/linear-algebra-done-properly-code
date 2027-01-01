"""Module 36 (Chapter 16): Preconditioned Conjugate Gradient & Arnoldi GMRES.

Companion executable module for Chapter 16 of *Linear Algebra Done Properly*
(First Edition) by Valery Manokhin.

Verifies Jacobi-preconditioned vs. unpreconditioned Conjugate Gradient on a
poorly scaled SPD system (checking A-conjugacy, condition-number collapse, and
iteration speedup) and Arnoldi-based GMRES on a non-symmetric system (checking
the exact Arnoldi relation and monotonic residual decrease).
"""
from __future__ import annotations

from typing import Callable
import numpy as np
import scipy.linalg as sla


def preconditioned_cg(
    A: np.ndarray,
    b: np.ndarray,
    M_inv: Callable[[np.ndarray], np.ndarray],
    tol: float = 1e-10,
    maxiter: int = 500,
) -> tuple[np.ndarray, int, list[float], list[np.ndarray]]:
    """Solve SPD system A x = b using Preconditioned Conjugate Gradient."""
    x = np.zeros_like(b)
    r = b - A @ x
    z = M_inv(r)
    p = z.copy()
    rz_old = float(r @ z)
    b_norm = float(np.linalg.norm(b))
    rel_res = [float(np.linalg.norm(r)) / b_norm]
    directions = [p.copy()]

    for it in range(1, maxiter + 1):
        Ap = A @ p
        pAp = float(p @ Ap)
        alpha = rz_old / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rel = float(np.linalg.norm(r)) / b_norm
        rel_res.append(rel)
        if rel < tol:
            return x, it, rel_res, directions
        z = M_inv(r)
        rz_new = float(r @ z)
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new
        if len(directions) < 10:
            directions.append(p.copy())
    return x, maxiter, rel_res, directions


def gmres_arnoldi(
    A: np.ndarray, b: np.ndarray, tol: float = 1e-10, maxiter: int = 80
) -> tuple[np.ndarray, int, list[float], float]:
    """Solve general non-symmetric A x = b via full Arnoldi GMRES."""
    n = b.shape[0]
    m = min(maxiter, n)
    b_norm = float(np.linalg.norm(b))
    V = np.zeros((n, m + 1))
    H = np.zeros((m + 1, m))
    V[:, 0] = b / b_norm

    res_hist = [1.0]
    x = np.zeros(n)
    k_final = m
    for k in range(m):
        w = A @ V[:, k]
        # Modified Gram-Schmidt with reorthogonalization for machine-precision Arnoldi basis
        for _ in range(2):
            for j in range(k + 1):
                h_jk = float(V[:, j] @ w)
                H[j, k] += h_jk
                w = w - h_jk * V[:, j]
        H[k + 1, k] = float(np.linalg.norm(w))
        if H[k + 1, k] > 1e-15:
            V[:, k + 1] = w / H[k + 1, k]

        e1 = np.zeros(k + 2)
        e1[0] = b_norm
        y, *_ = sla.lstsq(H[: k + 2, : k + 1], e1)
        x = V[:, : k + 1] @ y
        rel = float(np.linalg.norm(b - A @ x)) / b_norm
        res_hist.append(rel)
        k_final = k + 1
        if rel < tol or H[k + 1, k] <= 1e-15:
            break

    arnoldi_err = float(
        np.linalg.norm(
            A @ V[:, :k_final] - V[:, : k_final + 1] @ H[: k_final + 1, :k_final],
            ord="fro",
        )
    )
    return x, k_final, res_hist, arnoldi_err


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Poorly scaled SPD system: A = D * B_core * D where D spans 3 orders of magnitude
    n = 120
    G = rng.standard_normal((n, n)) / np.sqrt(n)
    B_core = 0.2 * (G @ G.T) + 2.0 * np.eye(n)
    d_scale = np.geomspace(1.0, 1e3, n)
    A = (d_scale[:, None] * B_core) * d_scale[None, :]
    b = rng.standard_normal(n)
    x_exact = sla.solve(A, b, assume_a="pos")

    # Unpreconditioned CG vs Jacobi-preconditioned CG
    x_cg, it_cg, res_cg, _ = preconditioned_cg(A, b, lambda r: r, tol=1e-10, maxiter=500)
    diag_A = np.diag(A)
    x_pcg, it_pcg, res_pcg, dirs_pcg = preconditioned_cg(
        A, b, lambda r: r / diag_A, tol=1e-10, maxiter=500
    )

    inv_sqrt_d = 1.0 / np.sqrt(diag_A)
    A_jac = (inv_sqrt_d[:, None] * A) * inv_sqrt_d[None, :]
    cond_raw = float(np.linalg.cond(A))
    cond_jac = float(np.linalg.cond(A_jac))

    # Check A-conjugacy of first PCG search directions
    P_mat = np.column_stack(dirs_pcg)
    G_conj = P_mat.T @ A @ P_mat
    G_conj_norm = G_conj / np.sqrt(np.outer(np.diag(G_conj), np.diag(G_conj)))
    conj_err = float(np.max(np.abs(G_conj_norm - np.eye(G_conj.shape[0]))))

    pcg_sol_err = float(np.linalg.norm(x_pcg - x_exact) / np.linalg.norm(x_exact))

    assert cond_raw > 1e5 and cond_jac < 10.0
    assert it_pcg < 25, f"Jacobi PCG should converge rapidly, took {it_pcg} iters"
    assert it_cg > 5 * it_pcg, f"Expected large preconditioning speedup: CG={it_cg}, PCG={it_pcg}"
    assert res_pcg[-1] < 1e-10 and pcg_sol_err < 1e-8
    assert conj_err < 1e-11, f"Search directions not A-conjugate: {conj_err}"

    # 2. Non-symmetric system solved by Arnoldi GMRES
    m = 70
    R_ns = rng.standard_normal((m, m)) / np.sqrt(m)
    S_skew = 0.5 * (R_ns - R_ns.T)
    B_ns = 3.0 * np.eye(m) + 0.8 * S_skew + 0.35 * R_ns
    assert float(np.linalg.norm(B_ns - B_ns.T, ord="fro")) > 2.0

    rhs_ns = rng.standard_normal(m)
    x_ns_ref = sla.solve(B_ns, rhs_ns)
    x_gmres, it_gmres, res_gmres, arnoldi_err = gmres_arnoldi(B_ns, rhs_ns, tol=1e-10, maxiter=m)

    gmres_sol_err = float(np.linalg.norm(x_gmres - x_ns_ref) / np.linalg.norm(x_ns_ref))
    monotonic = all(res_gmres[k + 1] <= res_gmres[k] + 1e-13 for k in range(len(res_gmres) - 1))

    assert monotonic, "GMRES residual must be monotonically non-increasing"
    assert arnoldi_err < 1e-12, f"Arnoldi relation error too large: {arnoldi_err}"
    assert res_gmres[-1] < 1e-10 and gmres_sol_err < 1e-9

    print(f"[m36] SPD CG vs Jacobi-PCG (n={n}): cond {cond_raw:.1e} -> {cond_jac:.2f}, iters {it_cg} -> {it_pcg}, A-conj_err={conj_err:.2e}")
    print(f"[m36] Non-sym GMRES (m={m}): iters={it_gmres}, monotonic={monotonic}, arnoldi_err={arnoldi_err:.2e}, sol_err={gmres_sol_err:.2e}")
    print("[m36] PASS: Preconditioned CG and Arnoldi GMRES convergence & algebraic invariants verified.")


if __name__ == "__main__":
    main()
