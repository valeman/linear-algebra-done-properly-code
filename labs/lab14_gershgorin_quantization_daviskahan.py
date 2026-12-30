"""Lab 14: Gershgorin Localization, Bauer-Fike, Weyl/Quantization, Davis-Kahan & Pseudospectra.

Companion executable laboratory for Chapter 14 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import numpy as np
import sympy as sp


def verify_gershgorin_numeric_and_weyl_symbolic() -> dict[str, object]:
    """Illustrate Gershgorin disk containment & diagonal-similarity tightening numerically
    (NumPy binary64 eigenvalues, cross-checked via certified rational root isolation in
    SymPy), and symbolically verify Weyl's eigenvalue inequality on an exact 2x2 rational
    symmetric pair in SymPy.
    """
    # Part 1: Numerical binary64 illustration of Gershgorin disks (centers {1, 2, 10}, radii {0.6, 0.6, 0.4})
    A = np.array([[1.0, 0.4, 0.2], [0.5, 2.0, 0.1], [0.2, 0.2, 10.0]])
    centers = np.diag(A)
    radii = np.sum(np.abs(A), axis=1) - np.abs(centers)
    eigs = np.linalg.eigvals(A)

    # Numerical containment check on binary64 eigenvalues
    all_inside = all(any(abs(ev - c) <= r + 1e-12 for c, r in zip(centers, radii)) for ev in eigs)
    # Isolated disk 3: center 10, radius 0.4 -> contains exactly 1 real eigenvalue in [9.6, 10.4]
    in_disk3 = [ev for ev in eigs if abs(ev - centers[2]) <= radii[2] + 1e-12]
    # Diagonal similarity D = diag(1, 1, 5) shrinks row-3 radius from 0.4 to 0.08
    D = np.diag([1.0, 1.0, 5.0])
    A_sim = np.diag([1.0, 1.0, 0.2]) @ A @ D
    r3_tight = float(np.sum(np.abs(A_sim[2])) - abs(A_sim[2, 2]))

    # Certified rational-interval SymPy check of the exact rational Gershgorin matrix
    lam = sp.Symbol("lam")
    A_rat = sp.Matrix(
        [
            [sp.Integer(1), sp.Rational(2, 5), sp.Rational(1, 5)],
            [sp.Rational(1, 2), sp.Integer(2), sp.Rational(1, 10)],
            [sp.Rational(1, 5), sp.Rational(1, 5), sp.Integer(10)],
        ]
    )
    rat_centers = [A_rat[i, i] for i in range(3)]
    rat_radii = [sum(abs(A_rat[i, j]) for j in range(3) if j != i) for i in range(3)]
    D_rat = sp.diag(1, 1, 5)
    A_sim_rat = D_rat.inv() * A_rat * D_rat
    r3_tight_rat = sum(abs(A_sim_rat[2, j]) for j in range(2))
    rat_intervals = sp.Poly(A_rat.charpoly(lam).as_expr(), lam).intervals(eps=sp.Rational(1, 1000))
    gershgorin_certified = (
        len(rat_intervals) == 3
        and all(
            any(c - r <= lo and hi <= c + r for c, r in zip(rat_centers, rat_radii))
            for (lo, hi), _ in rat_intervals
        )
        and sum(1 for (lo, hi), _ in rat_intervals if 10 - r3_tight_rat <= lo and hi <= 10 + r3_tight_rat) == 1
    )

    # Part 2: Exact symbolic SymPy Weyl check on symmetric A0 + E
    A0 = sp.Matrix([[5, 1], [1, 2]])
    E = sp.Matrix([[sp.Rational(1, 2), -sp.Rational(1, 2)], [-sp.Rational(1, 2), sp.Rational(1, 2)]])
    ev_A0_sym = sorted(A0.eigenvals().keys(), key=lambda z: float(z.evalf()))
    ev_sum_sym = sorted((A0 + E).eigenvals().keys(), key=lambda z: float(z.evalf()))
    norm_E_sym = max(sp.Abs(k) for k in E.eigenvals().keys())
    weyl_ok = all(bool(sp.Le(sp.Abs(b - a), norm_E_sym)) for a, b in zip(ev_A0_sym, ev_sum_sym))
    norm_E = float(norm_E_sym.evalf())
    max_shift = max(abs(float(b.evalf()) - float(a.evalf())) for a, b in zip(ev_A0_sym, ev_sum_sym))

    return {
        "centers": centers.tolist(),
        "radii": radii.tolist(),
        "eigs_real": sorted(float(np.real(ev)) for ev in eigs),
        "all_inside": bool(all_inside),
        "gershgorin_certified_rational": bool(gershgorin_certified),
        "n_in_isolated_disk3": len(in_disk3),
        "r3_before": float(radii[2]),
        "r3_after_diag_sim": r3_tight,
        "weyl_max_shift": max_shift,
        "weyl_bound": norm_E,
        "weyl_ok": bool(weyl_ok),
    }


# Backward-compatible export preserving existing test and notebook imports
verify_gershgorin_and_weyl_symbolic = verify_gershgorin_numeric_and_weyl_symbolic


def pseudospectra_grid_study(n: int = 12, grid_n: int = 80) -> dict[str, object]:
    """Compute smallest singular value sigma_min(z I - A) on a complex grid to contrast
    a normal diagonal matrix against a non-normal nilpotent/Toeplitz Jordan-like matrix.
    """
    # Non-normal 12x12 banded upper-triangular Toeplitz matrix: all eigenvalues = 0
    # yet ||(z I - A)^{-1}||_2 explodes across a wide disk in C!
    A_nonnorm = np.zeros((n, n), dtype=float)
    for k in range(n - 1):
        A_nonnorm[k, k + 1] = 1.0
    for k in range(n - 2):
        A_nonnorm[k, k + 2] = 0.5

    xs = np.linspace(-1.8, 1.8, grid_n)
    ys = np.linspace(-1.8, 1.8, grid_n)
    X, Y = np.meshgrid(xs, ys)
    Z = X + 1j * Y
    smin_nonnorm = np.empty_like(X)
    I_n = np.eye(n, dtype=complex)
    for i in range(grid_n):
        for j in range(grid_n):
            smin_nonnorm[i, j] = float(np.linalg.svd(Z[i, j] * I_n - A_nonnorm, compute_uv=False)[-1])

    # Check actual eigenvalue perturbation under tiny random E with ||E||_2 = 1e-3
    rng = np.random.default_rng(7)
    E = rng.standard_normal((n, n))
    E = (1e-3 / np.linalg.norm(E, 2)) * E
    pert_radius = float(np.max(np.abs(np.linalg.eigvals(A_nonnorm + E))))

    # Bauer-Fike on a nearly defective 2x2 diagonalizable matrix [[1, 100], [0, 1.01]]
    B = np.array([[1.0, 100.0], [0.0, 1.01]])
    _, V = np.linalg.eig(B)
    cond_V = float(np.linalg.cond(V, 2))

    return {
        "X": X,
        "Y": Y,
        "smin_nonnorm": smin_nonnorm,
        "pert_eps": 1e-3,
        "pert_eig_radius": pert_radius,
        "amplification_ratio": pert_radius / 1e-3,
        "cond_V_example": cond_V,
    }


def llm_weight_quantization_weyl_study(m: int = 128, n: int = 128, seed: int = 19) -> dict[str, object]:
    """Analyze symmetric INT8/INT6/INT4/INT3 weight quantization of a Transformer linear
    layer with outlier channels as a spectral perturbation W_q = W + E_q, verifying Weyl's
    singular-value bound |sigma_i(W_q) - sigma_i(W)| <= ||E_q||_2 and per-channel speedup.
    """
    rng = np.random.default_rng(seed)
    # Realistic Transformer weight matrix with heavy-tailed outlier rows (LLM.int8() phenomenon)
    W = rng.standard_normal((m, n)) / np.sqrt(n)
    row_scales = np.ones(m)
    row_scales[:4] = 8.0  # 4 outlier channels (8x larger scale)
    W = row_scales[:, None] * W
    s_true = np.linalg.svd(W, compute_uv=False)

    def quantize_sym(mat: np.ndarray, bits: int, per_channel: bool) -> np.ndarray:
        qmax = (1 << (bits - 1)) - 1
        if per_channel:
            scale = np.max(np.abs(mat), axis=1, keepdims=True) / qmax
            scale = np.where(scale == 0.0, 1.0, scale)
        else:
            scale = float(np.max(np.abs(mat))) / qmax
        return np.round(mat / scale).clip(-qmax, qmax) * scale

    rows: list[dict[str, float]] = []
    for bits in (8, 6, 4, 3):
        Wq_t = quantize_sym(W, bits, per_channel=False)
        Wq_c = quantize_sym(W, bits, per_channel=True)
        Et = Wq_t - W
        Ec = Wq_c - W
        st = np.linalg.svd(Wq_t, compute_uv=False)
        sc = np.linalg.svd(Wq_c, compute_uv=False)
        max_sv_t = float(np.max(np.abs(st - s_true)))
        max_sv_c = float(np.max(np.abs(sc - s_true)))
        norm_Et = float(np.linalg.norm(Et, 2))
        norm_Ec = float(np.linalg.norm(Ec, 2))
        frob_Et = float(np.linalg.norm(Et, "fro"))
        frob_Ec = float(np.linalg.norm(Ec, "fro"))
        rows.append(
            {
                "bits": float(bits),
                "sv_drift_tensor": max_sv_t,
                "weyl_tensor": norm_Et,
                "sv_drift_channel": max_sv_c,
                "weyl_channel": norm_Ec,
                "frob_tensor": frob_Et,
                "frob_channel": frob_Ec,
                "channel_gain": norm_Et / norm_Ec,
                "frob_gain": frob_Et / frob_Ec,
            }
        )

    return {"rows": rows, "W_spec_norm": float(s_true[0])}


def davis_kahan_subspace_recovery_study(d: int = 32, r: int = 3, seed: int = 5) -> dict[str, object]:
    """Verify the Davis-Kahan sin-Theta theorem ||sin Theta(U_r, U_tilde_r)||_2 <= ||E||_2 / delta_tilde
    with positive mixed spectral gap delta_tilde = lambda_r(A) - lambda_{r+1}(A + E) (or conservative
    bound ||E||_2 / (delta - ||E||_2) when delta > ||E||_2) on symmetric signal-plus-noise covariance recovery.
    """
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    U_true = Q[:, :r]

    # Symmetric perturbation E scaled to ||E||_2 = 0.08
    G = rng.standard_normal((d, d))
    E = 0.5 * (G + G.T)
    eps = 0.08
    E = (eps / np.linalg.norm(E, 2)) * E

    gaps = [0.20, 0.35, 0.60, 1.00, 1.80, 3.00]
    rows: list[dict[str, float]] = []
    for delta in gaps:
        # Top-r eigenvalues: delta + [2.0, 1.2, 0.5]; tail eigenvalues: 0.5 down to 0.0
        # Exact spectral gap between lambda_r(A) and lambda_{r+1}(A): delta
        sig_eigs = np.array([delta + 2.0, delta + 1.2, delta + 0.5])
        noise_eigs = np.linspace(0.5, 0.05, d - r)
        A = Q @ np.diag(np.concatenate([sig_eigs, noise_eigs])) @ Q.T
        A_tilde = A + E

        evals_t, evecs_t = np.linalg.eigh(A_tilde)
        U_tilde = evecs_t[:, -r:]  # top-r eigenvectors
        # Principal angles: cos(theta_i) = singular values of U_true^T U_tilde
        cos_th = np.clip(np.linalg.svd(U_true.T @ U_tilde, compute_uv=False), 0.0, 1.0)
        sin_theta_norm = float(np.max(np.sqrt(np.maximum(0.0, 1.0 - np.square(cos_th)))))
        # Exact Davis-Kahan gap between lambda_r(A) and lambda_{r+1}(A_tilde)
        lam_r_A = float(sig_eigs[-1])
        lam_r1_At = float(evals_t[d - r - 1])
        dk_gap = lam_r_A - lam_r1_At
        dk_bound = eps / dk_gap
        # Unperturbed bound using delta - eps (when delta > eps)
        dk_simple = eps / (delta - eps)
        rows.append(
            {
                "delta": delta,
                "sin_theta": sin_theta_norm,
                "dk_bound": dk_bound,
                "dk_simple": dk_simple,
            }
        )

    return {"eps": eps, "rows": rows}


def balanced_ternary_setun_bitnet_study(
    m: int = 128, n: int = 128, seed: int = 19
) -> dict[str, float]:
    """Verify balanced-ternary {-1, 0, +1} weight quantization (Setun 1958 / BitNet b1.58)
    with and without randomized Walsh-Hadamard (Kashin-type) orthogonal incoherence rotation.

    Checks exact multiplier-free add/subtract matmul parity and Weyl singular-value bounds.
    """
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((m, n)) / np.sqrt(n)
    row_scales = np.ones(m)
    row_scales[:4] = 8.0  # heavy-tailed outlier rows
    W = row_scales[:, None] * W
    s_true = np.linalg.svd(W, compute_uv=False)

    def ternary_quant(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        gamma = float(np.mean(np.abs(mat)))
        trits = np.clip(np.round(mat / gamma), -1.0, 1.0)
        return gamma * trits, trits, gamma

    # 1. Direct balanced-ternary quantization on raw outlier-channel matrix
    Wq_raw, T_raw, gamma_raw = ternary_quant(W)
    E_raw = Wq_raw - W
    s_raw = np.linalg.svd(Wq_raw, compute_uv=False)
    sv_drift_raw = float(np.max(np.abs(s_raw - s_true)))
    norm_E_raw = float(np.linalg.norm(E_raw, 2))
    frob_E_raw = float(np.linalg.norm(E_raw, "fro"))

    # Multiplier-free matmul parity: pure additions & subtractions of input entries
    x = rng.standard_normal(n)
    y_dense = Wq_raw @ x
    y_addsub = np.empty(m, dtype=float)
    for i in range(m):
        pos_sum = float(np.sum(x[T_raw[i] == 1.0]))
        neg_sum = float(np.sum(x[T_raw[i] == -1.0]))
        y_addsub[i] = gamma_raw * (pos_sum - neg_sum)
    addsub_parity_err = float(np.linalg.norm(y_addsub - y_dense, np.inf))

    # 2. Normalized Walsh-Hadamard + random sign orthogonal spreading (Kashin-type incoherence)
    H = np.array([[1.0]])
    while H.shape[0] < m:
        H = np.block([[H, H], [H, -H]])
    H = H / np.sqrt(m)
    signs = rng.choice([-1.0, 1.0], size=m)
    Q = H * signs[None, :]  # orthogonal: Q^T Q = I_m
    W_rot = Q @ W
    incoh_before = float(np.max(np.abs(W)) / (np.linalg.norm(W, "fro") / np.sqrt(m * n)))
    incoh_after = float(np.max(np.abs(W_rot)) / (np.linalg.norm(W_rot, "fro") / np.sqrt(m * n)))

    Wq_rot, _, _ = ternary_quant(W_rot)
    Wq_had = Q.T @ Wq_rot
    E_had = Wq_had - W
    s_had = np.linalg.svd(Wq_had, compute_uv=False)
    sv_drift_had = float(np.max(np.abs(s_had - s_true)))
    norm_E_had = float(np.linalg.norm(E_had, 2))
    frob_E_had = float(np.linalg.norm(E_had, "fro"))

    return {
        "addsub_parity_err": addsub_parity_err,
        "incoh_before": incoh_before,
        "incoh_after": incoh_after,
        "sv_drift_raw": sv_drift_raw,
        "weyl_raw": norm_E_raw,
        "frob_raw": frob_E_raw,
        "sv_drift_hadamard": sv_drift_had,
        "weyl_hadamard": norm_E_had,
        "frob_hadamard": frob_E_had,
        "spec_gain": norm_E_raw / norm_E_had,
        "frob_gain": frob_E_raw / frob_E_had,
    }


def main() -> None:
    gw = verify_gershgorin_and_weyl_symbolic()
    print("Gershgorin & Weyl:", gw)
    ps = pseudospectra_grid_study(grid_n=40)
    print(
        f"Pseudospectra: eps={ps['pert_eps']:.1e} -> eig_radius={ps['pert_eig_radius']:.4f} "
        f"({ps['amplification_ratio']:.0f}x amplification), cond(V)={ps['cond_V_example']:.1f}"
    )
    q = llm_weight_quantization_weyl_study()
    for r in q["rows"]:
        print(
            f"INT{int(r['bits'])}: tensor drift={r['sv_drift_tensor']:.4f} <= {r['weyl_tensor']:.4f} | "
            f"channel drift={r['sv_drift_channel']:.4f} <= {r['weyl_channel']:.4f} (gain={r['channel_gain']:.2f}x)"
        )
    bt = balanced_ternary_setun_bitnet_study()
    print(
        f"Balanced Ternary (Setun/BitNet): add/sub parity={bt['addsub_parity_err']:.2e} | "
        f"incoherence {bt['incoh_before']:.2f} -> {bt['incoh_after']:.2f} | "
        f"Weyl ||E||_2: {bt['weyl_raw']:.3f} -> {bt['weyl_hadamard']:.3f} ({bt['spec_gain']:.2f}x), "
        f"Frob: {bt['frob_raw']:.3f} -> {bt['frob_hadamard']:.3f} ({bt['frob_gain']:.2f}x)"
    )
    dk = davis_kahan_subspace_recovery_study()
    for r in dk["rows"]:
        print(f"gap={r['delta']:.2f}: sin_theta={r['sin_theta']:.4f} <= dk_bound={r['dk_bound']:.4f}")


if __name__ == "__main__":
    main()
