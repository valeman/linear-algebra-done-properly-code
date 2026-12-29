"""Lab 08: Polynomial (lambda-) Matrices, Smith Normal Form & MIMO McMillan Degree.

Companion executable laboratory for Chapter 8 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import sympy as sp


def smith_normal_form_poly(M: sp.Matrix, x: sp.Symbol) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    """Compute exact Smith Normal Form S = P * M * Q over Q[x] with unimodular P, Q.

    Returns (S, P, Q) such that S = diag(d_1, ..., d_r, 0, ...), d_1 | d_2 | ... | d_r,
    each nonzero d_i is monic, and det(P), det(Q) are nonzero rational constants.
    """
    m, n = M.shape
    S = sp.Matrix([[sp.expand(M[i, j]) for j in range(n)] for i in range(m)])
    P = sp.eye(m)
    Q = sp.eye(n)

    def deg(expr: sp.Expr) -> int:
        e = sp.expand(expr)
        if e == 0:
            return -1
        return int(sp.Poly(e, x, domain="QQ").degree())

    r = 0
    while r < min(m, n):
        # Find nonzero entry of minimum polynomial degree in submatrix S[r:, r:]
        best_pos = None
        best_deg = 10**9
        for i in range(r, m):
            for j in range(r, n):
                d = deg(S[i, j])
                if 0 <= d < best_deg:
                    best_deg = d
                    best_pos = (i, j)
        if best_pos is None:
            break

        # Move pivot to (r, r)
        bi, bj = best_pos
        if bi != r:
            S.row_swap(r, bi)
            P.row_swap(r, bi)
        if bj != r:
            S.col_swap(r, bj)
            Q.col_swap(r, bj)

        # Eliminate row r and column r until only S[r, r] is nonzero and divides S[r+1:, r+1:]
        while True:
            changed = False
            # Column-below elimination using polynomial division / gcd
            for i in range(r + 1, m):
                if sp.expand(S[i, r]) == 0:
                    continue
                p_piv = sp.Poly(S[r, r], x, domain="QQ")
                p_cur = sp.Poly(S[i, r], x, domain="QQ")
                q_poly, rem_poly = sp.div(p_cur, p_piv, domain="QQ")
                q_expr = q_poly.as_expr()
                if q_expr != 0:
                    S[i, :] = sp.Matrix([[sp.expand(S[i, c] - q_expr * S[r, c]) for c in range(n)]])
                    P[i, :] = sp.Matrix([[sp.expand(P[i, c] - q_expr * P[r, c]) for c in range(m)]])
                if rem_poly.as_expr() != 0:
                    S.row_swap(r, i)
                    P.row_swap(r, i)
                    changed = True
                    break
            if changed:
                continue

            # Row-right elimination
            for j in range(r + 1, n):
                if sp.expand(S[r, j]) == 0:
                    continue
                p_piv = sp.Poly(S[r, r], x, domain="QQ")
                p_cur = sp.Poly(S[r, j], x, domain="QQ")
                q_poly, rem_poly = sp.div(p_cur, p_piv, domain="QQ")
                q_expr = q_poly.as_expr()
                if q_expr != 0:
                    S[:, j] = sp.Matrix([[sp.expand(S[row, j] - q_expr * S[row, r])] for row in range(m)])
                    Q[:, j] = sp.Matrix([[sp.expand(Q[row, j] - q_expr * Q[row, r])] for row in range(n)])
                if rem_poly.as_expr() != 0:
                    S.col_swap(r, j)
                    Q.col_swap(r, j)
                    changed = True
                    break
            if changed:
                continue

            # Check divisibility of trailing block S[r+1:, r+1:] by S[r, r]
            p_piv = sp.Poly(S[r, r], x, domain="QQ")
            violator = None
            for i in range(r + 1, m):
                for j in range(r + 1, n):
                    if sp.expand(S[i, j]) == 0:
                        continue
                    _, rem_poly = sp.div(sp.Poly(S[i, j], x, domain="QQ"), p_piv, domain="QQ")
                    if rem_poly.as_expr() != 0:
                        violator = i
                        break
                if violator is not None:
                    break
            if violator is not None:
                S[r, :] = sp.Matrix([[sp.expand(S[r, c] + S[violator, c]) for c in range(n)]])
                P[r, :] = sp.Matrix([[sp.expand(P[r, c] + P[violator, c]) for c in range(m)]])
                continue
            break

        # Normalize pivot S[r, r] to be monic
        lc = sp.Poly(S[r, r], x, domain="QQ").LC()
        if lc != 1:
            S[r, :] = sp.Matrix([[sp.expand(S[r, c] / lc) for c in range(n)]])
            P[r, :] = sp.Matrix([[sp.expand(P[r, c] / lc) for c in range(m)]])
        r += 1

    return S, P, Q


def verify_characteristic_matrix_smith_and_minimal_poly() -> dict[str, object]:
    """Compare invariant factors of (lam*I - A) on derogatory vs. non-derogatory 4x4 matrices.

    Matrix A has two Jordan blocks of size 2 for lambda = 2 (derogatory: minimal poly (lam-2)^2,
    characteristic poly (lam-2)^4, invariant factors: [1, 1, (lam-2)^2, (lam-2)^2]).
    """
    lam = sp.Symbol("lambda")
    A = sp.Matrix(
        [
            [2, 1, 0, 0],
            [0, 2, 0, 0],
            [0, 0, 2, 1],
            [0, 0, 0, 2],
        ]
    )
    # Mix A by a unimodular integer similarity so structure is non-obvious
    U = sp.Matrix([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 1]])
    A_mixed = U * A * U.inv()
    M = lam * sp.eye(4) - A_mixed
    S, P, Q = smith_normal_form_poly(M, lam)

    recon_ok = sp.simplify(P * M * Q - S) == sp.zeros(4)
    det_P = sp.simplify(P.det())
    det_Q = sp.simplify(Q.det())
    unimodular_ok = (sp.Poly(det_P, lam).degree() == 0 and det_P != 0) and (
        sp.Poly(det_Q, lam).degree() == 0 and det_Q != 0
    )
    inv_factors = [sp.factor(S[i, i]) for i in range(4)]
    char_poly = sp.factor(M.det())
    prod_factors = sp.factor(sp.prod(S[i, i] for i in range(4)))
    return {
        "recon_ok": bool(recon_ok),
        "unimodular_ok": bool(unimodular_ok),
        "det_P": int(det_P),
        "det_Q": int(det_Q),
        "invariant_factors": [str(f) for f in inv_factors],
        "minimal_poly": str(inv_factors[-1]),
        "char_poly_matches_prod": bool(sp.simplify(char_poly - prod_factors) == 0),
    }


def verify_mimo_smith_mcmillan_degree() -> dict[str, object]:
    """Compute Smith-McMillan form and McMillan degree of a 2x2 MIMO LTI transfer matrix G(s).

    Consider G(s) = [[1/(s+1), 1/(s+1)], [1/(s+1), (2s+3)/((s+1)(s+2))]]
                  = (1/(s+1)) * [[1, 1], [1, 1]] + (1/(s+2)) * [[0, 0], [0, 1]]
                  = (1 / ((s+1)(s+2))) * N(s),
    where N(s) = [[s+2, s+2], [s+2, 2s+3]].
    Naive entrywise denominator degree sum suggests 5 states, but Smith-McMillan reveals
    exact McMillan degree = 2 (the true minimal latent state-space dimension!).
    """
    s = sp.Symbol("s")
    d_lcm = (s + 1) * (s + 2)
    N = sp.Matrix([[s + 2, s + 2], [s + 2, 2 * s + 3]])
    S_num, P, Q = smith_normal_form_poly(N, s)

    # Smith-McMillan entries are S_num[i, i] / d_lcm reduced to lowest terms
    eps_polys = []
    psi_polys = []
    for i in range(2):
        rat = sp.cancel(S_num[i, i] / d_lcm)
        num_i, den_i = sp.fraction(rat)
        eps_polys.append(sp.factor(num_i))
        psi_polys.append(sp.factor(den_i))

    mcmillan_degree = sum(int(sp.Poly(p, s, domain="QQ").degree()) for p in psi_polys)
    return {
        "smith_N_diag": [str(sp.factor(S_num[i, i])) for i in range(2)],
        "mcmillan_numerators": [str(e) for e in eps_polys],
        "mcmillan_denominators": [str(p) for p in psi_polys],
        "mcmillan_degree": mcmillan_degree,
        "recon_ok": bool(sp.simplify(P * N * Q - S_num) == sp.zeros(2)),
    }


def verify_hankel_svd_ho_kalman_bridge() -> dict[str, object]:
    """Bridge exact symbolic Smith-McMillan degree to numerical Ho-Kalman / Hankel SVD.

    For G(s) = (1/(s+1)) [[1, 1], [1, 1]] + (1/(s+2)) [[0, 0], [0, 1]],
    the exact 2-state realization has A = diag(-1, -2), B = [[1, 1], [0, 1]], C = [[1, 0], [1, 1]].
    Discretizing at dt = 0.25 produces zero-based Markov parameters H_k = C_d A_d^k B_d
    (k = 0, 1, ..., 2L - 1); the L x L block Hankel matrix has exact numerical rank
    2 = McMillan degree (sigma_3 / sigma_1 < 1e-15). On exact data at the true order r = 2,
    the realized dynamics are finite-horizon balanced (W_c^{(L)} = W_o^{(L)}); on noisy data,
    the extracted triple is an estimated realization whose L-step Gramians need not agree.
    """
    import numpy as np

    dt = 0.25
    A_d = np.diag([np.exp(-dt), np.exp(-2.0 * dt)])
    B_d = np.array([[1.0 - np.exp(-dt), 1.0 - np.exp(-dt)], [0.0, 0.5 * (1.0 - np.exp(-2.0 * dt))]])
    C_d = np.array([[1.0, 0.0], [1.0, 1.0]])

    L = 5  # 5x5 block Hankel -> 10x10 matrix; zero-based shifted array uses H_0 .. H_{2L-1}
    markov = [C_d @ np.linalg.matrix_power(A_d, k) @ B_d for k in range(2 * L)]
    H = np.zeros((2 * L, 2 * L), dtype=float)
    H_shift = np.zeros((2 * L, 2 * L), dtype=float)
    for i in range(L):
        for j in range(L):
            H[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = markov[i + j]
            H_shift[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = markov[i + j + 1]
    U_h, sigmas, Vt_h = np.linalg.svd(H, full_matrices=False)

    # Full Ho-Kalman / Kung realization extraction (exact finite-horizon balanced on exact
    # data at the true order; estimated realization on noisy data).
    def ho_kalman_extract(H0: np.ndarray, H1: np.ndarray, r: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        U, s_v, Vt = np.linalg.svd(H0, full_matrices=False)
        s_inv_sqrt = 1.0 / np.sqrt(s_v[:r])
        s_sqrt = np.sqrt(s_v[:r])
        A_hat = (s_inv_sqrt[:, None] * U[:, :r].T) @ H1 @ (Vt[:r, :].T * s_inv_sqrt[None, :])
        B_hat = (s_sqrt[:, None]) * Vt[:r, :2]
        C_hat = U[:2, :r] * s_sqrt[None, :]
        return A_hat, B_hat, C_hat

    def finite_horizon_balance_err(A_r: np.ndarray, B_r: np.ndarray, C_r: np.ndarray, steps: int) -> float:
        Wc = sum((np.linalg.matrix_power(A_r, k) @ B_r) @ (np.linalg.matrix_power(A_r, k) @ B_r).T for k in range(steps))
        Wo = sum((C_r @ np.linalg.matrix_power(A_r, k)).T @ (C_r @ np.linalg.matrix_power(A_r, k)) for k in range(steps))
        return float(np.linalg.norm(Wc - Wo, 2))

    A_hat, B_hat, C_hat = ho_kalman_extract(H, H_shift, r=2)
    clean_markov_err = max(
        float(np.linalg.norm(C_hat @ np.linalg.matrix_power(A_hat, k) @ B_hat - markov[k], 2))
        for k in range(2 * L)
    )
    clean_balance_err = finite_horizon_balance_err(A_hat, B_hat, C_hat, L)

    # Noisy Ho-Kalman estimation (sigma_noise = 1e-3 on measured Markov parameters)
    rng = np.random.default_rng(14)
    noisy_markov = [M + 1e-3 * rng.standard_normal(M.shape) for M in markov]
    H_noisy = np.zeros_like(H)
    H_noisy_shift = np.zeros_like(H)
    for i in range(L):
        for j in range(L):
            H_noisy[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = noisy_markov[i + j]
            H_noisy_shift[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = noisy_markov[i + j + 1]
    sigmas_noisy = np.linalg.svd(H_noisy, compute_uv=False)
    A_n, B_n, C_n = ho_kalman_extract(H_noisy, H_noisy_shift, r=2)
    noisy_markov_err = max(
        float(np.linalg.norm(C_n @ np.linalg.matrix_power(A_n, k) @ B_n - markov[k], 2))
        for k in range(2 * L)
    )
    noisy_balance_err = finite_horizon_balance_err(A_n, B_n, C_n, L)

    # PBH modal controllability check via Smith normal form of [sI - A | B]
    s = sp.Symbol("s")
    A_pbh = sp.diag(-1, -2)
    B_pbh = sp.Matrix([[1, 1], [0, 1]])
    S_pbh, _, _ = smith_normal_form_poly(sp.Matrix.hstack(s * sp.eye(2) - A_pbh, B_pbh), s)
    pbh_controllable_ok = [S_pbh[0, 0], S_pbh[1, 1]] == [1, 1]

    # Also verify Frobenius / Rational Canonical Form companion block over Q[lambda]
    lam = sp.Symbol("lambda")
    # Companion matrix for (lambda - 2)^2 = lambda^2 - 4*lambda + 4
    C_block = sp.Matrix([[0, -4], [1, 4]])
    F_rcf = sp.diag(C_block, C_block)
    S_rcf, _, _ = smith_normal_form_poly(lam * sp.eye(4) - F_rcf, lam)
    rcf_inv_factors = [str(sp.factor(S_rcf[i, i])) for i in range(4)]

    return {
        "hankel_singular_values": [float(s_v) for s_v in sigmas],
        "hankel_singular_values_noisy": [float(s_v) for s_v in sigmas_noisy],
        "numerical_rank": int(np.sum(sigmas > 1e-12 * sigmas[0])),
        "sigma3_over_sigma1": float(sigmas[2] / sigmas[0]),
        "ho_kalman_clean_err": clean_markov_err,
        "ho_kalman_noisy_err": noisy_markov_err,
        "ho_kalman_clean_balance_err": clean_balance_err,
        "ho_kalman_noisy_balance_err": noisy_balance_err,
        "ho_kalman_eigs_clean": sorted(float(np.real(e)) for e in np.linalg.eigvals(A_hat)),
        "ho_kalman_eigs_true": sorted([float(np.exp(-dt)), float(np.exp(-2.0 * dt))]),
        "pbh_controllable_ok": bool(pbh_controllable_ok),
        "rcf_invariant_factors": rcf_inv_factors,
    }


if __name__ == "__main__":
    print("=== Lab 08: Smith Normal Form & MIMO McMillan Degree ===")
    print("Characteristic pencil Smith:", verify_characteristic_matrix_smith_and_minimal_poly())
    print("MIMO Smith-McMillan:", verify_mimo_smith_mcmillan_degree())
    print("Ho-Kalman Hankel SVD & RCF:", verify_hankel_svd_ho_kalman_bridge())
