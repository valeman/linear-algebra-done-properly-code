"""Lab 15: Routh-Hurwitz Stability, Floquet Theory, Deep Linear Gradient Flow & CNF Liouville.

Companion executable laboratory for Chapter 15 of
*Linear Algebra Done Properly* by Valery Manokhin.
"""
from __future__ import annotations

import numpy as np
import scipy.integrate as sint
import sympy as sp


def hurwitz_matrix(coeffs: list[float] | np.ndarray) -> np.ndarray:
    """Build the n x n floating-point Hurwitz matrix H for diagnostic evaluation of
    p(s) = a_0 s^n + a_1 s^{n-1} + ... + a_n.
    """
    a = np.asarray(coeffs, dtype=float)
    n = len(a) - 1
    H = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            idx = 2 * j + 1 - i
            if 0 <= idx <= n:
                H[i, j] = a[idx]
    return H


def hurwitz_leading_minors(coeffs: list[float] | np.ndarray) -> list[float]:
    """Return floating-point (binary64) leading principal minors Delta_1, ..., Delta_n of the
    Hurwitz matrix strictly as numerical diagnostics (not a strict stability certificate:
    near-zero boundary minors can suffer positive roundoff noise; use
    ``certify_routh_hurwitz_exact`` before issuing any stability verdict).
    """
    H = hurwitz_matrix(coeffs)
    return [float(np.linalg.det(H[: k + 1, : k + 1])) for k in range(H.shape[0])]


def hurwitz_leading_minors_exact(coeffs: list[object] | np.ndarray) -> list[sp.Rational]:
    """Compute exact rational leading principal minors Delta_1, ..., Delta_n of the Hurwitz
    matrix in SymPy (converting each numeric coefficient to an exact ``sympy.Rational``).
    """
    a = [sp.Rational(c) for c in coeffs]
    n = len(a) - 1
    if n < 1:
        raise ValueError("Polynomial degree must be at least 1.")
    H = sp.Matrix(
        n,
        n,
        lambda i, j: a[2 * j + 1 - i] if 0 <= 2 * j + 1 - i <= n else sp.Integer(0),
    )
    return [sp.Rational(H[: k + 1, : k + 1].det()) for k in range(n)]


def certify_routh_hurwitz_exact(
    coeffs: list[object] | np.ndarray, diag_tol: float = 1e-10
) -> dict[str, object]:
    """Compute floating-point diagnostic Hurwitz minors and resolve all signs (always
    evaluating exact rational minors in SymPy before issuing a verdict, especially when any
    diagnostic minor is uncertain or near zero).
    """
    a_rat = [sp.Rational(c) for c in coeffs]
    if len(a_rat) < 2 or a_rat[0] == 0:
        raise ValueError("Leading coefficient must be nonzero and degree at least 1.")
    if a_rat[0] < 0:
        a_rat = [-c for c in a_rat]
    diag_minors = hurwitz_leading_minors([float(c) for c in a_rat])
    uncertain = any(abs(m) <= diag_tol for m in diag_minors)
    exact_minors = hurwitz_leading_minors_exact(a_rat)
    is_hurwitz = all(m > 0 for m in exact_minors)
    return {
        "diagnostic_minors_float": diag_minors,
        "diagnostic_uncertain": bool(uncertain),
        "exact_minors": exact_minors,
        "is_hurwitz": bool(is_hurwitz),
    }


def verify_routh_hurwitz_symbolic() -> dict[str, object]:
    """Symbolically verify the Routh-Hurwitz stability criterion on a 4th-order feedback
    characteristic polynomial p(s) = s^4 + 4 s^3 + 7 s^2 + k_d s + k_p, deriving the exact
    algebraic stability boundary k_p > 0, k_d > 0, 28 k_d - 16 k_p - k_d^2 > 0, and
    contrasting floating-point diagnostic minors against exact rational verdicts on stable
    (6, 4), unstable (6, 10), and boundary (4, 6) = (s^2 + 1)(s^2 + 4s + 6).
    """
    kp, kd, s = sp.symbols("kp kd s", real=True)
    # p(s) = s^4 + 4 s^3 + 7 s^2 + kd s + kp
    H = sp.Matrix(
        [
            [4, kd, 0, 0],
            [1, 7, kp, 0],
            [0, 4, kd, 0],
            [0, 1, 7, kp],
        ]
    )
    d1 = sp.simplify(H[:1, :1].det())
    d2 = sp.simplify(H[:2, :2].det())
    d3 = sp.simplify(H[:3, :3].det())
    d4 = sp.simplify(H.det())

    # Exact cubic/quartic Hurwitz criterion:
    # d1 = 4, d2 = 28 - kd, d3 = 28*kd - kd^2 - 16*kp, d4 = kp * d3
    ok_formulas = (
        d1 == 4
        and sp.expand(d2 - (28 - kd)) == 0
        and sp.expand(d3 - (28 * kd - kd**2 - 16 * kp)) == 0
        and sp.expand(d4 - kp * d3) == 0
    )

    # Verify numerical root agreement at stable (kd=6, kp=4), unstable (kd=6, kp=10),
    # and boundary (kd=4, kp=6) where p(s) = (s^2 + 1)(s^2 + 4s + 6) has roots +-i
    roots_stable = np.roots([1.0, 4.0, 7.0, 6.0, 4.0])
    roots_unstable = np.roots([1.0, 4.0, 7.0, 6.0, 10.0])
    cert_stable = certify_routh_hurwitz_exact([1, 4, 7, 6, 4])
    cert_unstable = certify_routh_hurwitz_exact([1, 4, 7, 6, 10])
    cert_boundary = certify_routh_hurwitz_exact([1, 4, 7, 4, 6])
    boundary_factorization_ok = (
        sp.expand((s**2 + 1) * (s**2 + 4 * s + 6) - (s**4 + 4 * s**3 + 7 * s**2 + 4 * s + 6)) == 0
    )

    return {
        "d1": str(d1),
        "d2": str(d2),
        "d3": str(sp.factor(d3)),
        "ok_formulas": bool(ok_formulas),
        "stable_max_re": float(np.max(np.real(roots_stable))),
        "unstable_max_re": float(np.max(np.real(roots_unstable))),
        "minors_stable": cert_stable["diagnostic_minors_float"],
        "minors_unstable": cert_unstable["diagnostic_minors_float"],
        "minors_boundary_float": cert_boundary["diagnostic_minors_float"],
        "minors_boundary_exact": [int(m) for m in cert_boundary["exact_minors"]],
        "boundary_is_hurwitz_exact": cert_boundary["is_hurwitz"],
        "boundary_diagnostic_uncertain": cert_boundary["diagnostic_uncertain"],
        "boundary_factorization_ok": bool(boundary_factorization_ok),
    }


def floquet_parametric_resonance_study() -> dict[str, object]:
    """Compute the Floquet monodromy matrix M = Phi(T, 0) for a damped Mathieu oscillator
        x'' + 2 zeta x' + (omega0^2 + a cos(2 t)) x = 0   (period T = pi)
    across forcing amplitudes a in [0, 2.5] (51-point grid, increment 0.05), exposing
    parametric resonance tongues (rho(M) > 1).
    """
    zeta = 0.12
    omega0 = 1.0
    T = np.pi

    def monodromy(a_amp: float) -> np.ndarray:
        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            Y = y.reshape(2, 2)
            A_t = np.array([[0.0, 1.0], [-(omega0**2 + a_amp * np.cos(2.0 * t)), -2.0 * zeta]])
            return (A_t @ Y).ravel()

        sol = sint.solve_ivp(rhs, (0.0, T), np.eye(2).ravel(), rtol=1e-10, atol=1e-12)
        return sol.y[:, -1].reshape(2, 2)

    amps = np.linspace(0.0, 2.5, 51)
    rhos: list[float] = []
    det_errs: list[float] = []
    # Liouville's formula: det Phi(T, 0) = exp(int_0^T tr A(t) dt) = exp(-2 zeta T)
    exact_det = float(np.exp(-2.0 * zeta * T))
    for a_amp in amps:
        M = monodromy(float(a_amp))
        rhos.append(float(np.max(np.abs(np.linalg.eigvals(M)))))
        det_errs.append(abs(float(np.linalg.det(M)) - exact_det))

    return {
        "amps": amps.tolist(),
        "rhos": rhos,
        "rho_at_0": rhos[0],
        "rho_max": max(rhos),
        "exact_det_liouville": exact_det,
        "max_liouville_det_err": max(det_errs),
    }


def deep_linear_gradient_flow_study() -> dict[str, object]:
    """Verify exact saddle-to-saddle stage-like learning in a 2-layer deep linear network
        L(W1, W2) = 0.5 ||W2 W1 - Y||_F^2
    under balanced initialization W2^T W2 = W1 W1^T with singular values s_0, matching
    Saxe-McClelland-Ganguli closed-form ODE solution s_k(t) = sigma_k / (1 + (sigma_k/s_0 - 1) e^{-2 sigma_k t}).
    """
    d = 4
    sigmas = np.array([3.0, 1.5, 0.7, 0.25])
    rng = np.random.default_rng(13)
    U, _ = np.linalg.qr(rng.standard_normal((d, d)))
    V, _ = np.linalg.qr(rng.standard_normal((d, d)))
    Y = U @ np.diag(sigmas) @ V.T

    # Balanced initialization aligned with eigenmodes: W2 = U diag(sqrt(s0)) R^T, W1 = R diag(sqrt(s0)) V^T
    s0 = 1e-3
    W2_0 = U @ np.diag(np.full(d, np.sqrt(s0)))
    W1_0 = np.diag(np.full(d, np.sqrt(s0))) @ V.T

    def grad_flow(t: float, y: np.ndarray) -> np.ndarray:
        W2 = y[: d * d].reshape(d, d)
        W1 = y[d * d :].reshape(d, d)
        R_err = Y - W2 @ W1
        dW2 = R_err @ W1.T
        dW1 = W2.T @ R_err
        return np.concatenate([dW2.ravel(), dW1.ravel()])

    ts = np.linspace(0.0, 16.0, 161)
    y0 = np.concatenate([W2_0.ravel(), W1_0.ravel()])
    sol = sint.solve_ivp(grad_flow, (0.0, 16.0), y0, t_eval=ts, rtol=1e-10, atol=1e-12)

    sv_ode = np.zeros((len(ts), d))
    for idx in range(len(ts)):
        W2 = sol.y[: d * d, idx].reshape(d, d)
        W1 = sol.y[d * d :, idx].reshape(d, d)
        sv_ode[idx] = np.linalg.svd(W2 @ W1, compute_uv=False)

    # Exact closed-form analytical trajectories
    sv_exact = np.zeros((len(ts), d))
    for k, sig in enumerate(sigmas):
        sv_exact[:, k] = sig / (1.0 + (sig / s0 - 1.0) * np.exp(-2.0 * sig * ts))

    max_parity_err = float(np.max(np.abs(sv_ode - sv_exact)))
    return {
        "ts": ts.tolist(),
        "sigmas": sigmas.tolist(),
        "sv_ode": sv_ode,
        "sv_exact": sv_exact,
        "max_parity_err": max_parity_err,
    }


def cnf_liouville_trace_verification() -> dict[str, object]:
    """Verify Liouville-Jacobi-Ostrogradskii's formula for a time-varying 4D linear Neural ODE /
    Continuous Normalizing Flow:
        log |det Phi(t, 0)| == int_0^t tr(A(s)) ds
    to machine precision across t in [0, 3].
    """
    # Time-varying 4x4 matrix A(t) with non-commuting structure and known analytic trace integral
    B0 = np.array(
        [
            [-0.4, 0.7, 0.1, 0.0],
            [-0.7, -0.3, 0.2, -0.1],
            [0.0, -0.2, -0.5, 0.6],
            [0.1, 0.0, -0.6, -0.2],
        ]
    )  # tr(B0) = -1.4
    B1 = np.array(
        [
            [0.3, -0.2, 0.4, 0.1],
            [0.5, 0.2, -0.1, 0.3],
            [-0.3, 0.1, -0.1, 0.2],
            [0.2, -0.4, 0.1, 0.2],
        ]
    )  # tr(B1) = +0.6

    def A_func(t: float) -> np.ndarray:
        return B0 + np.sin(2.0 * t) * B1

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        Phi = y.reshape(4, 4)
        return (A_func(t) @ Phi).ravel()

    ts = np.linspace(0.0, 3.0, 61)
    sol = sint.solve_ivp(rhs, (0.0, 3.0), np.eye(4).ravel(), t_eval=ts, rtol=1e-11, atol=1e-13)

    logdet_phi: list[float] = []
    trace_int: list[float] = []
    tr_B0 = float(np.trace(B0))
    tr_B1 = float(np.trace(B1))
    for idx, t in enumerate(ts):
        Phi = sol.y[:, idx].reshape(4, 4)
        _, ld = np.linalg.slogdet(Phi)
        logdet_phi.append(float(ld))
        # Exact integral: int_0^t (tr(B0) + tr(B1) sin(2s)) ds = tr(B0)*t + 0.5*tr(B1)*(1 - cos(2t))
        trace_int.append(tr_B0 * float(t) + 0.5 * tr_B1 * (1.0 - float(np.cos(2.0 * t))))

    max_err = float(np.max(np.abs(np.array(logdet_phi) - np.array(trace_int))))
    return {
        "ts": ts.tolist(),
        "logdet_phi": logdet_phi,
        "trace_int": trace_int,
        "final_logdet": logdet_phi[-1],
        "max_liouville_err": max_err,
    }


def main() -> None:
    rh = verify_routh_hurwitz_symbolic()
    print("Routh-Hurwitz:", rh)
    fl = floquet_parametric_resonance_study()
    print(
        f"Floquet: rho(a=0)={fl['rho_at_0']:.4f}, rho_max={fl['rho_max']:.4f}, "
        f"Liouville det err={fl['max_liouville_det_err']:.3e}"
    )
    gf = deep_linear_gradient_flow_study()
    print(f"Deep Linear GradFlow parity err: {gf['max_parity_err']:.3e}")
    cnf = cnf_liouville_trace_verification()
    print(f"CNF Liouville: final_logdet={cnf['final_logdet']:.4f}, max_err={cnf['max_liouville_err']:.3e}")


if __name__ == "__main__":
    main()
