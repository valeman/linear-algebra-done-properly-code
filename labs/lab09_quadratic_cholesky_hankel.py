"""Lab 09: Quadratic/Hermitian Forms, Sylvester Inertia, Cholesky & Hankel SSA.

Companion executable laboratory for Chapter 9 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import sympy as sp


def _exact_symbolic_inertia_from_diag(D: sp.Matrix) -> tuple[int, int, int]:
    """Read exact Sylvester inertia (n_+, n_-, n_0) from an exact rational diagonal matrix."""
    diag_entries = [sp.Rational(D[i, i]) for i in range(D.rows)]
    n_pos = sum(1 for v in diag_entries if v > 0)
    n_neg = sum(1 for v in diag_entries if v < 0)
    n_zero = sum(1 for v in diag_entries if v == 0)
    return (n_pos, n_neg, n_zero)


def _exact_sturm_inertia(M: sp.Matrix) -> tuple[int, int, int]:
    """Certify exact Sylvester inertia of a rational symmetric matrix via square-free Sturm
    root counting over Q, weighting each square-free factor's interval root count by its
    algebraic multiplicity and asserting n_pos + n_neg + n_zero == n.
    """
    n = M.rows
    if n != M.cols:
        raise ValueError(f"Expected a square matrix (got {M.rows}x{M.cols}).")
    if M != M.T:
        raise ValueError("Exact Sturm inertia requires a symmetric matrix over Q.")
    if n == 0:
        return (0, 0, 0)
    lam = sp.Symbol("lambda")
    poly = sp.Poly(M.charpoly(lam).as_expr(), lam, domain="QQ")
    n_pos = 0
    n_neg = 0
    n_zero = 0
    _, sqf_factors = poly.sqf_list()
    for factor, mult in sqf_factors:
        mult_int = int(mult)
        if factor.eval(0) == 0:
            n_zero += mult_int
            factor = sp.Poly(sp.exquo(factor.as_expr(), lam), lam, domain="QQ")
        if factor.degree() > 0:
            n_pos += mult_int * int(factor.count_roots(0, None))
            n_neg += mult_int * int(factor.count_roots(None, 0))
    if n_pos + n_neg + n_zero != n:
        raise AssertionError(
            f"Sturm inertia counts ({n_pos}, {n_neg}, {n_zero}) do not sum to matrix order {n}."
        )
    return (n_pos, n_neg, n_zero)


def verify_sylvester_inertia_and_jacobi_symbolic() -> dict[str, object]:
    """Symbolically verify congruence invariance of Sylvester inertia (n_+, n_-, n_0)
    and Jacobi's leading-principal-minor sign formula on an exact integer symmetric matrix
    using purely exact SymPy algebra (exact LDL^T, exact congruence transport, and exact
    Sturm root counting over Q — zero floating-point thresholds).
    """
    # Exact indefinite symmetric matrix with nonzero leading minors:
    # Delta_1 = 2 (>0), Delta_2 = 2*1 - 2^2 = -2 (<0), Delta_3 = -10 (<0)
    # Jacobi ratios: +2, -1, +5 => inertia (n_+ = 2, n_- = 1, n_0 = 0).
    A = sp.Matrix([[2, 2, 0], [2, 1, 2], [0, 2, 1]])
    d1 = int(A[:1, :1].det())
    d2 = int(A[:2, :2].det())
    d3 = int(A.det())

    # Exact LDL^T = A with D = diag(d1, d2/d1, d3/d2) = diag(2, -1, 5)
    L_exact = sp.Matrix([[1, 0, 0], [1, 1, 0], [0, -2, 1]])
    D_exact = sp.diag(sp.Rational(d1), sp.Rational(d2, d1), sp.Rational(d3, d2))
    ldlt_ok = (L_exact * D_exact * L_exact.T - A) == sp.zeros(3)

    # Exact congruence via unimodular integer C (det C = 1 != 0)
    C = sp.Matrix([[1, 1, 0], [0, 1, -1], [1, 0, 2]])
    assert int(C.det()) != 0
    B = C.T * A * C

    # 1) Exact congruence transport: M_B = C^T L_exact is invertible and satisfies M_B D_exact M_B^T = B
    M_B = C.T * L_exact
    congruence_transport_ok = (int(M_B.det()) != 0) and ((M_B * D_exact * M_B.T - B) == sp.zeros(3))

    # 2) Independent exact rational LDL^T of B (leading minors [3, -15, -10] are all nonzero)
    b1 = int(B[:1, :1].det())
    b2 = int(B[:2, :2].det())
    b3 = int(B.det())
    L_B, U_B, swaps_B = B.LUdecomposition()
    assert not swaps_B
    D_B = sp.diag(*[sp.Rational(U_B[i, i]) for i in range(3)])
    B_ldlt_ok = (L_B * D_B * L_B.T - B) == sp.zeros(3)

    # 3) Exact symbolic inertias from rational LDL^T factors, cross-checked by exact Sturm counts
    inertia_A = _exact_symbolic_inertia_from_diag(D_exact)
    inertia_B = _exact_symbolic_inertia_from_diag(D_B)
    sturm_A = _exact_sturm_inertia(A)
    sturm_B = _exact_sturm_inertia(B)
    sturm_inertia_match = (inertia_A == sturm_A) and (inertia_B == sturm_B)

    return {
        "A_entries": A.tolist(),
        "leading_minors": [d1, d2, d3],
        "B_leading_minors": [b1, b2, b3],
        "jacobi_pivots": [float(d1), float(d2 / d1), float(d3 / d2)],
        "ldlt_ok": bool(ldlt_ok),
        "B_ldlt_ok": bool(B_ldlt_ok),
        "congruence_transport_ok": bool(congruence_transport_ok),
        "sturm_inertia_match": bool(sturm_inertia_match),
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


def stable_softplus(x: np.ndarray | float) -> np.ndarray | float:
    """Overflow-safe softplus log(1 + exp(x)) = logaddexp(0, x) for all finite binary64 inputs."""
    return np.logaddexp(0.0, x)


def cholesky_variational_and_mahalanobis_study(d: int = 16, seed: int = 42) -> dict[str, object]:
    """Benchmark Cholesky factorization, unconstrained Cholesky parameterization of variational
    posteriors (Sigma = L L^T, L_ii = softplus(theta_ii) + eps), and Mahalanobis whitening.

    In exact arithmetic, L_ii > 0 guarantees Sigma = L L^T > 0 identically. In binary64 floating
    point, explicitly forming L L^T can still lose numerical positive definiteness when extreme
    off-diagonals dwarf the diagonal (e.g., L = [[1, 0], [2^27, 1]]), so variational solvers
    retain the factor L directly for triangular solves and log-determinants and use
    np.logaddexp(0.0, x) for overflow-safe softplus.
    """
    rng = np.random.default_rng(seed)
    # 1) Construct SPD matrix via unconstrained Cholesky parameters theta
    raw = rng.standard_normal((d, d)) * 0.25
    L_param = np.tril(raw, k=-1)
    # Overflow-safe softplus ensures strictly positive diagonal (exact-arithmetic SPD guarantee)
    diag_raw = rng.standard_normal(d)
    diag_pos = stable_softplus(diag_raw) + 1e-3
    np.fill_diagonal(L_param, diag_pos)
    Sigma = L_param @ L_param.T

    # In production variational inference, retain L_param directly for solves & log-det;
    # here we also verify recovery of L_param from well-conditioned Sigma.
    L_rec = cholesky_factorization(Sigma)
    recon_err = float(np.linalg.norm(Sigma - L_rec @ L_rec.T, 2) / np.linalg.norm(Sigma, 2))
    param_err = float(np.linalg.norm(L_rec - L_param, 2) / np.linalg.norm(L_param, 2))
    min_eig = float(np.min(np.linalg.eigvalsh(Sigma)))

    # Log-determinant via 2 * sum(log diag(L)) vs slogdet
    logdet_chol = 2.0 * float(np.sum(np.log(np.diag(L_param))))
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
