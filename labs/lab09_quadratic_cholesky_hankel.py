"""Lab 09: Quadratic/Hermitian Forms, Sylvester Inertia, Cholesky & Hankel SSA.

Companion executable laboratory for Chapter 9 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import sympy as sp


def verify_sylvester_inertia_and_jacobi_symbolic() -> dict[str, object]:
    """Symbolically verify congruence invariance of Sylvester inertia (n_+, n_-, n_0)
    and Jacobi's leading-principal-minor sign formula on an exact integer symmetric matrix.
    """
    # Exact indefinite symmetric matrix with nonzero leading minors:
    # Delta_1 = 2 (>0), Delta_2 = 2*1 - 2^2 = -2 (<0), Delta_3 = -10 (<0)
    # Jacobi ratios: +2, -1, +5 => inertia (n_+ = 2, n_- = 1, n_0 = 0).
    A = sp.Matrix([[2, 2, 0], [2, 1, 2], [0, 2, 1]])
    d1 = int(A[:1, :1].det())
    d2 = int(A[:2, :2].det())
    d3 = int(A.det())

    A_np = np.array([[2.0, 2.0, 0.0], [2.0, 1.0, 2.0], [0.0, 2.0, 1.0]])
    # Exact congruence via unimodular integer C
    C = sp.Matrix([[1, 1, 0], [0, 1, -1], [1, 0, 2]])
    assert int(C.det()) != 0
    B = C.T * A * C

    eigs_A = np.linalg.eigvalsh(A_np)
    eigs_B = np.linalg.eigvalsh(np.array(B.tolist(), dtype=float))
    inertia_A = (int(np.sum(eigs_A > 1e-12)), int(np.sum(eigs_A < -1e-12)), int(np.sum(np.abs(eigs_A) <= 1e-12)))
    inertia_B = (int(np.sum(eigs_B > 1e-12)), int(np.sum(eigs_B < -1e-12)), int(np.sum(np.abs(eigs_B) <= 1e-12)))

    # Verify exact LDL^T = A with D = diag(d1, d2/d1, d3/d2) = diag(2, -1, 5)
    L_exact = sp.Matrix([[1, 0, 0], [1, 1, 0], [0, -2, 1]])
    D_exact = sp.diag(sp.Rational(d1), sp.Rational(d2, d1), sp.Rational(d3, d2))
    ldlt_ok = (L_exact * D_exact * L_exact.T - A) == sp.zeros(3)

    return {
        "A_entries": A.tolist(),
        "leading_minors": [d1, d2, d3],
        "jacobi_pivots": [float(d1), float(d2 / d1), float(d3 / d2)],
        "ldlt_ok": bool(ldlt_ok),
        "inertia_A": inertia_A,
        "inertia_B": inertia_B,
        "inertia_preserved": inertia_A == inertia_B,
    }


def cholesky_factorization(A: np.ndarray) -> np.ndarray:
    """Constructive Cholesky factorization A = L L^T for symmetric positive definite A."""
    n = A.shape[0]
    L = np.zeros((n, n), dtype=float)
    for j in range(n):
        s = float(A[j, j] - np.dot(L[j, :j], L[j, :j]))
        if s <= 0.0:
            raise np.linalg.LinAlgError(f"Matrix is not positive definite at pivot {j}: {s}")
        L[j, j] = np.sqrt(s)
        for i in range(j + 1, n):
            L[i, j] = (A[i, j] - float(np.dot(L[i, :j], L[j, :j]))) / L[j, j]
    return L


def cholesky_variational_and_mahalanobis_study(d: int = 16, seed: int = 42) -> dict[str, object]:
    """Benchmark Cholesky factorization speed/accuracy vs. LU, unconstrained Cholesky
    parameterization of variational posteriors (Sigma = L L^T, L_ii = softplus(theta_ii)),
    and Mahalanobis whitening on an anisotropic Gaussian distribution.
    """
    rng = np.random.default_rng(seed)
    # 1) Construct SPD matrix A via unconstrained Cholesky parameters theta
    raw = rng.standard_normal((d, d)) * 0.25
    L_param = np.tril(raw, k=-1)
    # Softplus guarantees strictly positive diagonal -> strictly SPD Sigma = L L^T
    diag_raw = rng.standard_normal(d)
    diag_pos = np.log1p(np.exp(diag_raw)) + 1e-3
    np.fill_diagonal(L_param, diag_pos)
    Sigma = L_param @ L_param.T

    L_rec = cholesky_factorization(Sigma)
    recon_err = float(np.linalg.norm(Sigma - L_rec @ L_rec.T, 2) / np.linalg.norm(Sigma, 2))
    param_err = float(np.linalg.norm(L_rec - L_param, 2) / np.linalg.norm(L_param, 2))
    min_eig = float(np.min(np.linalg.eigvalsh(Sigma)))

    # Log-determinant via 2 * sum(log diag(L)) vs slogdet
    logdet_chol = 2.0 * float(np.sum(np.log(np.diag(L_rec))))
    _, logdet_ref = np.linalg.slogdet(Sigma)
    logdet_err = abs(logdet_chol - float(logdet_ref))

    # 2) Mahalanobis distance vs Euclidean distance on a 2D correlated Gaussian
    Sigma2 = np.array([[4.0, 2.8], [2.8, 2.5]])
    L2 = cholesky_factorization(Sigma2)
    # Point along major axis vs point off major axis at equal Euclidean radius r = 2.5
    p_major = np.array([2.0, 1.5])  # norm = 2.5, aligned with correlation
    p_minor = np.array([-1.5, 2.0])  # norm = 2.5, orthogonal to correlation
    m_major = float(np.linalg.norm(sla.solve_triangular(L2, p_major, lower=True)))
    m_minor = float(np.linalg.norm(sla.solve_triangular(L2, p_minor, lower=True)))

    return {
        "d": d,
        "recon_err": recon_err,
        "param_err": param_err,
        "min_eig": min_eig,
        "logdet_err": logdet_err,
        "maha_major": m_major,
        "maha_minor": m_minor,
        "maha_ratio": m_minor / m_major,
    }


def simultaneous_diagonalization_demo() -> dict[str, object]:
    """Verify simultaneous congruence diagonalization of SPD A and symmetric B
    (C^T A C = I, C^T B C = Lambda) via Cholesky + symmetric eigendecomposition.
    """
    A = np.array([[4.0, 2.0, 0.0], [2.0, 5.0, 1.0], [0.0, 1.0, 3.0]])
    B = np.array([[1.0, -1.0, 2.0], [-1.0, 2.0, 0.0], [2.0, 0.0, -1.0]])
    L = cholesky_factorization(A)
    L_inv = sla.solve_triangular(L, np.eye(3), lower=True)
    M = L_inv @ B @ L_inv.T
    evals, Q = np.linalg.eigh(M)
    C = L_inv.T @ Q

    err_A = float(np.linalg.norm(C.T @ A @ C - np.eye(3), 2))
    err_B = float(np.linalg.norm(C.T @ B @ C - np.diag(evals), 2))
    return {
        "gen_evals": [float(x) for x in evals],
        "err_A": err_A,
        "err_B": err_B,
    }


def hankel_ssa_time_series_demo(N: int = 200, L: int = 60, seed: int = 7) -> dict[str, object]:
    """Extract clean trend + sinusoidal signal from noisy time series using Hankel-matrix
    Singular Spectrum Analysis (SSA): rank-6 Hankel trajectory matrix vs. noise floor.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(N, dtype=float)
    signal_clean = 0.015 * t + 1.4 * np.cos(2.0 * np.pi * t / 25.0) + 0.7 * np.sin(2.0 * np.pi * t / 11.0)
    noise = 0.35 * rng.standard_normal(N)
    y = signal_clean + noise

    # Build L x K trajectory Hankel matrix H_{i,j} = y[i + j]
    K = N - L + 1
    H = np.empty((L, K), dtype=float)
    for i in range(L):
        H[i, :] = y[i : i + K]

    U, s, Vt = np.linalg.svd(H, full_matrices=False)
    # Clean signal has exact Hankel rank 6 (2 for linear trend + 2 per sinusoid -> rank 6)
    r_sig = 6
    H_rec = (U[:, :r_sig] * s[:r_sig]) @ Vt[:r_sig, :]

    # Diagonal averaging (Hankelization) back to 1D series
    y_rec = np.zeros(N, dtype=float)
    counts = np.zeros(N, dtype=float)
    for i in range(L):
        for j in range(K):
            y_rec[i + j] += H_rec[i, j]
            counts[i + j] += 1.0
    y_rec /= counts

    rmse_noisy = float(np.sqrt(np.mean((y - signal_clean) ** 2)))
    rmse_ssa = float(np.sqrt(np.mean((y_rec - signal_clean) ** 2)))

    return {
        "t": t,
        "signal_clean": signal_clean,
        "y_noisy": y,
        "y_ssa": y_rec,
        "singular_values": s,
        "rmse_noisy": rmse_noisy,
        "rmse_ssa": rmse_ssa,
        "snr_gain": rmse_noisy / rmse_ssa,
    }


def hessian_saddle_inertia_study(d: int = 20, seed: int = 19) -> list[dict[str, float]]:
    """Measure Sylvester inertia (n_+, n_-, n_0) of random symmetric Hessians across
    shifts representing local minima, saddles, and high-index critical points.
    """
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((d, d))
    H0 = (M + M.T) / np.sqrt(2.0 * d)  # Wigner bulk approximately in [-2, 2]
    rows: list[dict[str, float]] = []
    for shift in [-1.5, -0.5, 0.0, 0.5, 1.5, 2.5]:
        H = H0 + shift * np.eye(d)
        ev = np.linalg.eigvalsh(H)
        n_pos = int(np.sum(ev > 1e-10))
        n_neg = int(np.sum(ev < -1e-10))
        n_zero = d - n_pos - n_neg
        rows.append(
            {
                "shift": shift,
                "n_pos": float(n_pos),
                "n_neg": float(n_neg),
                "n_zero": float(n_zero),
                "lambda_min": float(ev[0]),
                "lambda_max": float(ev[-1]),
            }
        )
    return rows


def verify_quadric_invariants_and_loewner_schur() -> dict[str, float]:
    """Verify orthogonal quadric invariants (QDA), Schur product theorem, and Loewner order."""
    rng = np.random.default_rng(909)
    # 3D quadric x^T A x + 2 b^T x + c = 0 under random orthogonal rotation Q and shift t
    A = np.array([[4.0, 1.0, -0.5], [1.0, 3.0, 0.2], [-0.5, 0.2, 2.0]])
    b = np.array([1.0, -2.0, 0.5])
    c = -3.0
    A_aug = np.block([[A, b[:, None]], [b[None, :], np.array([[c]])]])
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    t = np.array([0.7, -1.2, 0.4])
    # Rigid motion x = Q y + t transforms A_aug -> R^T A_aug R
    R_rig = np.block([[Q, t[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
    A_aug_rot = R_rig.T @ A_aug @ R_rig
    A_rot = A_aug_rot[:3, :3]
    tr_inv_err = float(abs(np.trace(A_rot) - np.trace(A)))
    det_inv_err = float(abs(np.linalg.det(A_rot) - np.linalg.det(A)))
    aug_det_inv_err = float(abs(np.linalg.det(A_aug_rot) - np.linalg.det(A_aug)))

    # Schur/Hadamard product theorem: A_psd, B_psd >= 0 => A_psd * B_psd >= 0
    X = rng.normal(size=(6, 6))
    Y = rng.normal(size=(6, 6))
    K1 = X @ X.T + 0.1 * np.eye(6)
    K2 = Y @ Y.T + 0.1 * np.eye(6)
    schur_min_eig = float(np.min(np.linalg.eigvalsh(K1 * K2)))

    # Loewner-Heinz: 0 <= P <= Q => P^{1/2} <= Q^{1/2}, but P^2 <= Q^2 can FAIL
    P = np.array([[1.0, 1.0], [1.0, 2.0]])
    Q_m = np.array([[2.0, 1.0], [1.0, 2.0]])
    from scipy.linalg import sqrtm

    diff_lin_min = float(np.min(np.linalg.eigvalsh(Q_m - P)))
    diff_sqrt_min = float(np.min(np.linalg.eigvalsh(np.real(sqrtm(Q_m) - sqrtm(P)))))
    diff_sq_min = float(np.min(np.linalg.eigvalsh(Q_m @ Q_m - P @ P)))
    return {
        "quadric_tr_err": tr_inv_err,
        "quadric_det_err": det_inv_err,
        "quadric_aug_det_err": aug_det_inv_err,
        "schur_prod_min_eig": schur_min_eig,
        "loewner_lin_min_eig": diff_lin_min,
        "loewner_sqrt_min_eig": diff_sqrt_min,
        "loewner_sq_counterex_min_eig": diff_sq_min,
    }


if __name__ == "__main__":
    print("=== Lab 09: Quadratic Forms, Inertia, Cholesky & Hankel SSA ===")
    print("Symbolic Inertia & Jacobi:", verify_sylvester_inertia_and_jacobi_symbolic())
    print("Cholesky & Mahalanobis:", cholesky_variational_and_mahalanobis_study())
    print("Simultaneous Diag:", simultaneous_diagonalization_demo())
    print("Quadric Invariants & Loewner/Schur:", verify_quadric_invariants_and_loewner_schur())
    ssa = hankel_ssa_time_series_demo()
    print(f"Hankel SSA: RMSE noisy={ssa['rmse_noisy']:.4f} -> SSA={ssa['rmse_ssa']:.4f} ({ssa['snr_gain']:.2f}x reduction)")
    for row in hessian_saddle_inertia_study():
        print(f"shift={row['shift']:+4.1f} | inertia=({int(row['n_pos'])}, {int(row['n_neg'])}, {int(row['n_zero'])}) | lmin={row['lambda_min']:+.3f}")
