"""Lab 04: Spectral Theorem, Rayleigh Quotient Iteration, GNN Laplacians & Hessian Curvature.

Companion executable laboratory for Chapter 4 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import numpy as np
import sympy as sp


def verify_spectral_theorem_symbolic() -> dict[str, object]:
    """Symbolically verify real symmetric orthogonal diagonalization A = Q Lambda Q^T.

    Constructed from exact rational orthogonal Q = (1/3)[[2,-1,2],[2,2,-1],[-1,2,2]]
    and integer eigenvalues (3, 6, 9), yielding the exact integer symmetric matrix
    A = [[6, -2, 2], [-2, 5, 0], [2, 0, 7]].
    """
    Q_exact = sp.Rational(1, 3) * sp.Matrix([[2, -1, 2], [2, 2, -1], [-1, 2, 2]])
    A = Q_exact * sp.diag(3, 6, 9) * Q_exact.T
    assert A == A.T
    eigenvects = A.eigenvects()
    cols: list[sp.Matrix] = []
    eigs: list[sp.Expr] = []
    for val, mult, basis in eigenvects:
        for v in basis:
            cols.append(v / v.norm())
            eigs.append(val)
    Q = sp.Matrix.hstack(*cols)
    Lam = sp.diag(*eigs)
    orth_ok = sp.simplify(Q.T * Q - sp.eye(3)) == sp.zeros(3)
    recon_ok = sp.simplify(Q * Lam * Q.T - A) == sp.zeros(3)
    return {
        "A_entries": [[int(A[i, j]) for j in range(3)] for i in range(3)],
        "eigenvalues": [int(e) for e in sorted(eigs)],
        "orth_ok": bool(orth_ok),
        "recon_ok": bool(recon_ok),
    }


def power_vs_rayleigh_quotient_iteration(n: int = 8, seed: int = 17) -> dict[str, list[float] | float]:
    """Compare linear convergence of Power Iteration vs. cubic convergence of Rayleigh Quotient Iteration."""
    if n < 2:
        raise ValueError("Dimension n must be at least 2.")
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    base_eigs = np.array([10.0, 7.5, 5.0, 3.5, 2.0, 1.2, 0.8, 0.3])
    eigs = base_eigs[:n] if n <= len(base_eigs) else np.geomspace(10.0, 0.3, n)
    A = (Q * eigs) @ Q.T
    lam_true = float(eigs[0])

    # Starting vector close enough to dominant eigenvector for RQI to converge to lam_true
    v0 = Q[:, 0] + 0.35 * Q[:, 1] + (0.2 * Q[:, 2] if n >= 3 else 0.0)
    v0 /= np.linalg.norm(v0)

    # Power iteration (25 steps)
    v = v0.copy()
    err_power: list[float] = []
    for _ in range(25):
        w = A @ v
        v = w / np.linalg.norm(w)
        rq = float(v @ (A @ v))
        err_power.append(abs(rq - lam_true))

    # Rayleigh Quotient Iteration (8 steps — cubic convergence hits machine eps in ~4 steps)
    v = v0.copy()
    err_rqi: list[float] = []
    I_n = np.eye(n)
    for _ in range(8):
        mu = float(v @ (A @ v))
        err_rqi.append(abs(mu - lam_true))
        if abs(mu - lam_true) < 1e-15:
            continue
        try:
            w = np.linalg.solve(A - mu * I_n, v)
            v = w / np.linalg.norm(w)
        except np.linalg.LinAlgError:
            break

    return {
        "lambda_1": lam_true,
        "lambda_2": eigs[1],
        "ratio": eigs[1] / lam_true,
        "err_power": err_power,
        "err_rqi": err_rqi,
    }


def gnn_laplacian_spectral_clustering_and_oversmoothing(
    n_per_cluster: int = 20,
    p_in: float = 0.55,
    p_out: float = 0.04,
    n_layers: int = 30,
    seed: int = 42,
) -> dict[str, object]:
    """Build a 2-community graph, verify Fiedler spectral clustering and GNN oversmoothing.

    Normalized Laplacian: L_sym = I - D_hat^{-1/2} A_hat D_hat^{-1/2}
    Normalized GNN propagation: A_tilde = D_hat^{-1/2} A_hat D_hat^{-1/2} = I - L_sym.
    Repeated propagation X^{(l)} = A_tilde^l X^{(0)} decays Dirichlet energy
        E(X) = tr(X^T L_sym X)
    exponentially at worst-case rate max(|mu_2|, |mu_n|)^{2 l} (oversmoothing),
    where mu_i = 1 - lambda_i(L_sym), while the algebraic second eigenvalue
    lambda_2(L_sym) (Fiedler value) governs spectral clustering.
    """
    rng = np.random.default_rng(seed)
    n = 2 * n_per_cluster
    labels = np.array([0] * n_per_cluster + [1] * n_per_cluster)
    A = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            prob = p_in if labels[i] == labels[j] else p_out
            if rng.random() < prob:
                A[i, j] = A[j, i] = 1.0
    # Add self-loops (standard GCN / Kipf-Welling normalization)
    A_hat = A + np.eye(n)
    deg = np.sum(A_hat, axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    A_tilde = (d_inv_sqrt[:, None] * A_hat) * d_inv_sqrt[None, :]
    L_sym = np.eye(n) - A_tilde

    evals, evecs = np.linalg.eigh(L_sym)
    lambda_2 = float(evals[1])
    lambda_n = float(evals[-1])
    is_connected = bool(lambda_2 > 1e-12)

    # Fiedler vector is only meaningful when the graph is connected (lambda_2 > 0)
    if is_connected:
        fiedler = evecs[:, 1]
        pred = (fiedler >= 0).astype(int)
        acc = max(float(np.mean(pred == labels)), float(np.mean((1 - pred) == labels)))
    else:
        acc = float("nan")

    # Initial node features X^(0) in R^{n x 4}
    X = rng.standard_normal((n, 4))
    X /= np.linalg.norm(X, "fro")
    energies: list[float] = []
    for _ in range(n_layers + 1):
        e_dir = float(np.trace(X.T @ (L_sym @ X)))
        energies.append(e_dir)
        X = A_tilde @ X

    # Worst-case nontrivial propagation rate is max(|mu_2|, |mu_n|); lambda_2 governs Fiedler clustering
    mu_2 = 1.0 - lambda_2
    mu_n = 1.0 - lambda_n
    nontrivial_spectral_radius = max(abs(mu_2), abs(mu_n))
    energy_ratio_final = float(energies[-1] / energies[0]) if energies[0] > 0.0 else float("nan")

    return {
        "n_nodes": n,
        "is_connected": is_connected,
        "lambda_1_L": float(evals[0]),
        "lambda_2_fiedler": lambda_2,
        "mu_2_propagation": mu_2,
        "mu_n_propagation": mu_n,
        "nontrivial_spectral_radius": nontrivial_spectral_radius,
        "spectral_clustering_acc": acc,
        "energies": energies,
        "energy_ratio_final": energy_ratio_final,
    }


def pca_whitening_and_hessian_gd_study(seed: int = 9) -> dict[str, object]:
    """Verify exact ZCA whitening and Hessian conditioning control of gradient descent."""
    rng = np.random.default_rng(seed)
    n_samples, d = 500, 6
    B = rng.standard_normal((d, d))
    X = rng.standard_normal((n_samples, d)) @ B.T
    X_centered = X - X.mean(axis=0, keepdims=True)
    cov = (X_centered.T @ X_centered) / (n_samples - 1)

    evals, Q = np.linalg.eigh(cov)
    W_zca = (Q * (1.0 / np.sqrt(evals))) @ Q.T
    Z = X_centered @ W_zca
    cov_z = (Z.T @ Z) / (n_samples - 1)
    whitening_err = float(np.linalg.norm(cov_z - np.eye(d), np.inf))

    # Compare GD on flat (kappa=4) vs. sharp/ill-conditioned (kappa=100) quadratic 0.5 x^T H x
    steps = 40
    curves: dict[str, list[float]] = {}
    for name, kappa in [("flat_k4", 4.0), ("sharp_k100", 100.0)]:
        H = np.diag([kappa, 1.0])
        # Optimal constant step size eta* = 2 / (lambda_max + lambda_min)
        eta = 2.0 / (kappa + 1.0)
        x = np.array([1.0, 1.0])
        losses = []
        for _ in range(steps + 1):
            losses.append(0.5 * float(x @ (H @ x)))
            x = x - eta * (H @ x)
        curves[name] = losses

    # Divergent step size eta = 2.05 / lambda_max > 2 / lambda_max
    H_sharp = np.diag([100.0, 1.0])
    x = np.array([1.0, 1.0])
    eta_bad = 2.05 / 100.0
    bad_losses = []
    for _ in range(steps + 1):
        bad_losses.append(0.5 * float(x @ (H_sharp @ x)))
        x = x - eta_bad * (H_sharp @ x)
    curves["divergent"] = bad_losses

    return {
        "whitening_err": whitening_err,
        "gd_curves": curves,
        "flat_final_loss": curves["flat_k4"][-1],
        "sharp_final_loss": curves["sharp_k100"][-1],
        "divergent_final_loss": curves["divergent"][-1],
    }


def householder_tridiagonal_and_shifted_qr(n: int = 8, seed: int = 23) -> dict[str, float]:
    """Pedagogical dense-QR demonstration of Householder tridiagonalization + Wilkinson-shifted
    symmetric QR iteration (deflation tolerance 1e-14, explicit dense QR/matmul in Stage 2;
    production libraries use O(n) implicit band-preserving Givens steps with eps_mach deflation).
    """
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    A = 0.5 * (M + M.T)
    eigs_ref = np.sort(np.linalg.eigvalsh(A))

    # Step 1: Householder tridiagonalization A -> T = Q^T A Q
    T = A.copy()
    for k in range(n - 2):
        x = T[k + 1 :, k]
        norm_x = float(np.linalg.norm(x))
        if norm_x == 0.0:
            continue
        v = x.copy()
        v[0] += (1.0 if x[0] >= 0.0 else -1.0) * norm_x
        v /= np.linalg.norm(v)
        p = 2.0 * (T[k + 1 :, k + 1 :] @ v)
        w = p - float(v @ p) * v
        T[k + 1 :, k + 1 :] -= np.outer(v, w) + np.outer(w, v)
        T[k + 1, k] = T[k, k + 1] = -(1.0 if x[0] >= 0.0 else -1.0) * norm_x
        T[k + 2 :, k] = 0.0
        T[k, k + 2 :] = 0.0

    # Step 2: Explicit Wilkinson-shifted QR iterations with deflation
    H = T.copy()
    eigs_found: list[float] = []
    m = n
    total_iters = 0
    while m > 1:
        if abs(H[m - 1, m - 2]) <= 1e-14 * (abs(H[m - 2, m - 2]) + abs(H[m - 1, m - 1])):
            eigs_found.append(float(H[m - 1, m - 1]))
            m -= 1
            continue
        # Wilkinson shift: eigenvalue of trailing 2x2 closer to H[m-1, m-1]
        d = 0.5 * (H[m - 2, m - 2] - H[m - 1, m - 1])
        b2 = H[m - 1, m - 2] ** 2
        sgn = 1.0 if d >= 0.0 else -1.0
        mu = H[m - 1, m - 1] - b2 / (d + sgn * np.sqrt(d * d + b2))
        Q_k, R_k = np.linalg.qr(H[:m, :m] - mu * np.eye(m))
        H[:m, :m] = R_k @ Q_k + mu * np.eye(m)
        total_iters += 1
        if total_iters > 500:
            break
    eigs_found.append(float(H[0, 0]))
    eigs_qr = np.sort(np.array(eigs_found))
    return {
        "max_eig_err": float(np.max(np.abs(eigs_qr - eigs_ref))),
        "total_qr_iters": float(total_iters),
    }


def krasulina_vs_oja_streaming_pca(
    d: int = 20, n_samples: int = 4000, seed: int = 42
) -> dict[str, float]:
    """Compare Krasulina's (1970) stochastic Rayleigh-quotient ascent against Oja's (1982)
    streaming PCA rule on a spiked covariance stream Sigma = 8 u_1 u_1^T + I_d.

    Verifies that both converge to the top eigenvector u_1 while Krasulina's update step
    delta_v_k = x_k (x_k^T v_k) - ((x_k^T v_k)^2 / ||v_k||^2) v_k is identically orthogonal
    to the iterate v_k at every step.
    """
    rng = np.random.default_rng(seed)
    u_true = rng.standard_normal(d)
    u_true /= np.linalg.norm(u_true)

    # Generate stream x_k ~ N(0, 8 u_true u_true^T + I_d)
    z_signal = rng.standard_normal(n_samples) * np.sqrt(8.0)
    Z_noise = rng.standard_normal((n_samples, d))
    X = np.outer(z_signal, u_true) + Z_noise

    v0 = rng.standard_normal(d)
    v0 /= np.linalg.norm(v0)
    v_kras = v0.copy()
    w_oja = v0.copy()
    max_orth_err = 0.0

    for k in range(n_samples):
        x = X[k]
        eta = 0.25 / (k + 25.0)
        # Krasulina (1970): exact stochastic gradient of Rayleigh quotient
        proj_k = float(x @ v_kras)
        norm_sq = float(v_kras @ v_kras)
        dv = proj_k * x - (proj_k * proj_k / norm_sq) * v_kras
        dv_norm = float(np.linalg.norm(dv))
        if dv_norm > 0.0:
            orth_err = abs(float(dv @ v_kras)) / (dv_norm * np.sqrt(norm_sq))
            if orth_err > max_orth_err:
                max_orth_err = orth_err
        v_kras = v_kras + eta * dv

        # Oja (1982): linearized retraction update
        proj_o = float(x @ w_oja)
        w_oja = w_oja + eta * (proj_o * x - (proj_o * proj_o) * w_oja)

    cos_kras = abs(float(v_kras @ u_true)) / float(np.linalg.norm(v_kras))
    cos_oja = abs(float(w_oja @ u_true)) / float(np.linalg.norm(w_oja))
    Sigma = 8.0 * np.outer(u_true, u_true) + np.eye(d)
    rq_kras = float(v_kras @ (Sigma @ v_kras)) / float(v_kras @ v_kras)
    rq_oja = float(w_oja @ (Sigma @ w_oja)) / float(w_oja @ w_oja)
    return {
        "lambda_1_true": 9.0,
        "krasulina_cos": cos_kras,
        "oja_cos": cos_oja,
        "krasulina_rq": rq_kras,
        "oja_rq": rq_oja,
        "krasulina_max_step_orth_err": max_orth_err,
        "krasulina_final_norm": float(np.linalg.norm(v_kras)),
        "oja_final_norm": float(np.linalg.norm(w_oja)),
    }


def verify_faddeev_leverrier_and_simultaneous_tri() -> dict[str, float]:
    """Verify Faddeev-LeVerrier recursion against exact integer characteristic coefficients,
    numerical inverse residual, and simultaneous unitary triangularization.
    """
    A_int = [[4, 1, -2, 0], [1, 3, 0, 1], [0, 2, 5, -1], [1, 0, 1, 2]]
    A = np.array(A_int, dtype=float)
    n = A.shape[0]
    M = np.zeros((n, n), dtype=float)
    coeffs = [1.0]
    c = 1.0
    for k in range(1, n + 1):
        M = A @ M + c * np.eye(n)
        c = -float(np.trace(A @ M)) / k
        coeffs.append(c)
    exact_coeffs = np.array([int(v) for v in sp.Matrix(A_int).charpoly().all_coeffs()], dtype=float)
    poly_err = float(np.linalg.norm(np.array(coeffs) - exact_coeffs))
    poly_float_ref_gap = float(np.linalg.norm(np.array(coeffs) - np.poly(A)))
    A_inv_fl = -M / coeffs[-1]
    inv_err = float(np.linalg.norm(A @ A_inv_fl - np.eye(n)))

    # Commuting non-normal pair B, C = B^2 + 2 B (simultaneously unitarily triangularizable)
    rng = np.random.default_rng(404)
    Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    T1 = np.array([[2.0, 1.0, 0.5, 0.0], [0.0, 2.0, 0.3, 0.4], [0.0, 0.0, -1.0, 1.2], [0.0, 0.0, 0.0, 3.0]])
    B = Q @ T1 @ Q.T
    C = B @ B + 2.0 * B
    comm_err = float(np.linalg.norm(B @ C - C @ B))
    from scipy.linalg import schur

    TB, U = schur(B, output="complex")
    TC = U.conj().T @ C @ U
    strict_lower_B = float(np.linalg.norm(np.tril(TB, k=-1)))
    strict_lower_C = float(np.linalg.norm(np.tril(TC, k=-1)))
    return {
        "fl_poly_err": poly_err,
        "fl_poly_float_ref_gap": poly_float_ref_gap,
        "fl_inv_err": inv_err,
        "commutator_err": comm_err,
        "sim_tri_lower_B": strict_lower_B,
        "sim_tri_lower_C": strict_lower_C,
    }


if __name__ == "__main__":
    print("=== Lab 04: Spectral Theorem, RQI, GNN Laplacians & Hessian GD ===")
    print("Symbolic Spectral Theorem:", verify_spectral_theorem_symbolic())
    pr = power_vs_rayleigh_quotient_iteration()
    print(f"Power iter final err (k=25): {pr['err_power'][-1]:.2e}")
    print(f"RQI errors (k=0..5): {[f'{e:.2e}' for e in pr['err_rqi'][:6]]}")
    gnn = gnn_laplacian_spectral_clustering_and_oversmoothing()
    print(
        f"GNN: lambda_2={gnn['lambda_2_fiedler']:.4f}, mu_2={gnn['mu_2_propagation']:.4f}, "
        f"clustering_acc={gnn['spectral_clustering_acc']:.2%}, "
        f"E(30)/E(0)={gnn['energy_ratio_final']:.2e}"
    )
    ph = pca_whitening_and_hessian_gd_study()
    print(
        f"ZCA whitening err={ph['whitening_err']:.2e} | flat_loss={ph['flat_final_loss']:.2e} | "
        f"sharp_loss={ph['sharp_final_loss']:.2e} | div_loss={ph['divergent_final_loss']:.2e}"
    )
    ko = krasulina_vs_oja_streaming_pca()
    print(
        f"Streaming PCA: Krasulina cos={ko['krasulina_cos']:.4f} (RQ={ko['krasulina_rq']:.3f}, "
        f"step_orth={ko['krasulina_max_step_orth_err']:.2e}) | "
        f"Oja cos={ko['oja_cos']:.4f} (RQ={ko['oja_rq']:.3f})"
    )
    print("Faddeev-LeVerrier & Sim-Tri:", verify_faddeev_leverrier_and_simultaneous_tri())
