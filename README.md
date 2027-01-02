# Linear Algebra Done Properly — 60 Verified Python Labs & 18 Stability Benchmarks

Official open-source MIT companion repository for ***Linear Algebra Done Properly: Matrix Theory, Constructive Proofs, Dynamical Systems & Machine Learning*** by **Valery Manokhin, PhD, MBA, CQF** (Northern Star Academic Press, 2026 · 320 full-color pages · ISBN `978-1-80910-400-7` PB / `978-1-80910-401-4` HC).

- **Book Portal, 16-Page Look Inside & 4 Live Browser Visual Labs:** [linearalgebradoneproperly.com](https://linearalgebradoneproperly.com/)
- **100-Topic Matrix Theory Primer:** [linearalgebradoneproperly.com/primer](https://linearalgebradoneproperly.com/primer)
- **18 Live Naive-vs-Stable Benchmarks:** [linearalgebradoneproperly.com/benchmarks](https://linearalgebradoneproperly.com/benchmarks)
- **Track & Book Comparison Guides:** [Best Linear Algebra Books (2026–2027)](https://linearalgebradoneproperly.com/best-linear-algebra-books) · [For Machine Learning & LLMs](https://linearalgebradoneproperly.com/linear-algebra-for-machine-learning) · [For Quantitative Finance](https://linearalgebradoneproperly.com/linear-algebra-for-quant-finance) · [With Python](https://linearalgebradoneproperly.com/linear-algebra-with-python) · [Axler vs. Strang vs. Constructive](https://linearalgebradoneproperly.com/axler-vs-strang-vs-constructive)
- **Editions:** [Pro Edition Bundle (Gumroad)](https://valeman.gumroad.com/l/linear_algebra_done_properly_pro) · [Core Monograph PDF](https://valeman.gumroad.com/l/linear_algebra_done_properly) · [Lulu Paperback](https://www.lulu.com/shop/valery-manokhin/linear-algebra-done-properly/paperback/product-q6mr2dd.html) · [Lulu Hardcover](https://www.lulu.com/shop/valery-manokhin/linear-algebra-done-properly/hardcover/product-m29jk95.html) · [Official 35-Rule AI Coding Agent Skill Suite](https://valeman.gumroad.com/l/ladp_complete_matrix_agent_skills_suite)

## 18 Measured Naive-vs-Stable Matrix Benchmarks (Reproducible Below)

| ID | Benchmark | Naive Pattern | Constructive Stable Method | Measured Gain |
|---|---|---|---|---|
| `B01` | Linear solve (`κ = 10¹⁰`) | `inv(A) @ b` (`1.22e-08`) | Pivoted LU `solve(A, b)` (`8.78e-17`) | **1.38×10⁸× smaller residual** |
| `B02` | Barra factor risk (`1500×1500, k=15`) | Dense Cholesky (`402.0 ms`) | Woodbury `O(nk²)` (`0.64 ms`) | **630× faster** |
| `B03` | Läuchli least squares (`ε = 10⁻⁷`) | Normal Eq. (`3.28e-03`) | Householder QR (`2.54e-16`) | **1.3×10¹³× more accurate** |
| `B04` | Hilbert(12) orthogonalization | Classical Gram–Schmidt (`5.00`) | Two-Pass MGS / DGKS (`3.71e-16`) | **1.3×10¹⁶× tighter orthogonality** |
| `B06` | Low-rank SVD (`1200×800, k=20`) | Full SVD (`1484.2 ms`) | Randomized SVD (`85.2 ms`) | **17.4× faster (identical error)** |
| `B07` | Non-normal Jordan block (`ρ = 0.92`) | Eigenvalue bound `≤ 1` | True peak `‖Aᵏ‖₂ = 1.06×10⁶` | **1.1×10⁶× surge exposed** |
| `B09` | Muon 5-step Newton–Schulz (`128×128`) | Unscaled `G` (`NaN`) | Normalized `G / ‖G‖_F` | **0% NaN divergence** |
| `B10` | Nearest correlation matrix | Eigenvalue clip (`diag err 0.146`) | Higham Dykstra (`diag err 0.0`) | **Exact unit diagonal + PSD** |
| `B11` | Sylvester `AX + XB = C` (`40×40`) | Kronecker `O(n⁶)` (`630.5 ms`) | Bartels–Stewart `O(n³)` (`2.15 ms`) | **293× faster** |
| `B12` | Hamiltonian Monte Carlo (`120` steps) | Explicit Euler (`|ΔH| = 41.8`) | Symplectic Leapfrog (`0.0024`) | **99.8% acceptance preserved** |
| `B13` | Singular pencil `Ax = λBx` | `eig(inv(B) @ A)` (crash) | Moler–Stewart QZ (`2, 3, ∞`) | **Handles ∞ modes safely** |
| `B14` | Entropic OT Sinkhorn (`ε = 5e-3`) | Linear `exp(-C/ε)` (`NaN`) | Log-domain `logsumexp` (`4.18e-6`) | **Zero underflow** |
| `B15` | High-dim covariance (`p=80, n=100`) | Sample cov `κ₂ = 687.7` | Ledoit–Wolf `κ₂ = 7.1` | **97.2× better conditioned** |
| `B16` | Conjugate Gradient (`n=400, κ=10⁴`) | Unpreconditioned (`950` iters) | Jacobi-PCG (`9` iters) | **105.6× fewer matvecs** |
| `B17` | K-FAC preconditioning (`128×128`) | `np.kron(A, B)` (`2.15 GB`) | `vec(B X Aᵀ)` (`0.39 MB`) | **5,460× less RAM** |
| `B18` | Attention softmax (`N=256, d=64`) | Unscaled `exp(QKᵀ)` (`NaN`) | Scaled Online FlashAttention (`7.5e-17`) | **Exact `O(N)` SRAM tiling** |

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 labs/lab01_basis_rank_nullity.py
```

## Included Laboratories (Chapters 1--18 & Appendix A)

| Lab | Script |
|---|---|
| `01` | `labs/lab01_basis_rank_nullity.py` |
| `02` | `labs/lab02_pivoted_lu_sylvester.py` |
| `03` | `labs/lab03_qr_householder_rope.py` |
| `04` | `labs/lab04_spectral_gnn_hessian.py` |
| `05` | `labs/lab05_svd_lora_rsvd.py` |
| `06` | `labs/lab06_jordan_nonnormal_rnn.py` |
| `07` | `labs/lab07_matrix_functions_ssm_muon.py` |
| `08` | `labs/lab08_smith_normal_form_mimo.py` |
| `09` | `labs/lab09_quadratic_cholesky_hankel.py` |
| `10` | `labs/lab10_sylvester_lyapunov_diffusion.py` |
| `11` | `labs/lab11_skew_symplectic_hmc.py` |
| `12` | `labs/lab12_pencils_qz_cca_lda.py` |
| `13` | `labs/lab13_perron_frobenius_attention_sinkhorn.py` |
| `14` | `labs/lab14_gershgorin_quantization_daviskahan.py` |
| `15` | `labs/lab15_routh_hurwitz_floquet_gradflow.py` |
| `16` | `labs/lab16_krylov_cg_lanczos_slq.py` |
| `17` | `labs/lab17_matrix_calculus_autodiff_kfac_muon.py` |
| `18` | `labs/lab18_tensors_tt_fft_flashattention.py` |
| `19` | `labs/lab19_appendix_cookbook_and_crossdomain.py` |
| `20` | `labs/lab20_applied_domains_complete.py` |

## License & Disclaimer

Code is released under the MIT License (`Copyright (c) 2026 Valery Manokhin`). Provided strictly for educational and research purposes only, "as is", without warranties or obligations of any kind.

## Modular Single-Topic Laboratories (40 Additional Focused Scripts — 60 Total Labs)

In addition to the 20 comprehensive chapter scripts (`labs/lab01_*.py`–`labs/lab20_*.py`), `labs/modules/` provides **40 focused, self-verifying single-topic laboratories** covering Chapters 1–18 and Appendix A (each runs offline in `<2s` with NumPy/SciPy):

| # | Module | Topic |
|---:|---|---|
| 01 | [`labs/modules/m01_ch01_four_fundamental_subspaces.py`](labs/modules/m01_ch01_four_fundamental_subspaces.py) | Module 01: Four Fundamental Subspaces & Numerical SVD Rank. |
| 02 | [`labs/modules/m02_ch01_alphaedit_nullspace_editing.py`](labs/modules/m02_ch01_alphaedit_nullspace_editing.py) | Module 02: Null-Space Constrained Rank-1 Weight Editing. |
| 03 | [`labs/modules/m03_ch02_partial_pivoting_growth_factor.py`](labs/modules/m03_ch02_partial_pivoting_growth_factor.py) | Module 03: Partial Pivoting, Backward Error & Wilkinson Growth Factor. |
| 04 | [`labs/modules/m04_ch02_schur_complement_block_solve.py`](labs/modules/m04_ch02_schur_complement_block_solve.py) | Module 04: Block Gaussian Elimination & Schur Complement Conditioning. |
| 05 | [`labs/modules/m05_ch02_woodbury_barra_factor_risk.py`](labs/modules/m05_ch02_woodbury_barra_factor_risk.py) | Module 05: Woodbury Identity for O(nk^2) Barra Factor Risk Inversion. |
| 06 | [`labs/modules/m06_ch03_normal_equations_vs_householder_qr.py`](labs/modules/m06_ch03_normal_equations_vs_householder_qr.py) | Module 06: Normal Equations Failure vs. Householder QR on the Lauchli Matrix. |
| 07 | [`labs/modules/m07_ch03_mgs_reorthogonalization.py`](labs/modules/m07_ch03_mgs_reorthogonalization.py) | Module 07: Classical vs. Modified Gram-Schmidt with Reorthogonalization (DGKS). |
| 08 | [`labs/modules/m08_ch03_rope_rotary_embeddings.py`](labs/modules/m08_ch03_rope_rotary_embeddings.py) | Module 08: Rotary Position Embeddings (RoPE) via SO(2) Block Rotations. |
| 09 | [`labs/modules/m09_ch03_fwl_alpha_neutralization.py`](labs/modules/m09_ch03_fwl_alpha_neutralization.py) | Module 09: Frisch-Waugh-Lovell Alpha Neutralization via QR/SVD. |
| 10 | [`labs/modules/m10_ch04_rayleigh_ritz_spectral_bounds.py`](labs/modules/m10_ch04_rayleigh_ritz_spectral_bounds.py) | Module 10: Courant-Fischer Rayleigh-Ritz Bounds & Cauchy Interlacing. |
| 11 | [`labs/modules/m11_ch04_gnn_laplacian_oversmoothing.py`](labs/modules/m11_ch04_gnn_laplacian_oversmoothing.py) | Module 11: Graph Laplacian Propagation & GNN Dirichlet Energy Oversmoothing. |
| 12 | [`labs/modules/m12_ch04_probabilistic_pca_mle.py`](labs/modules/m12_ch04_probabilistic_pca_mle.py) | Module 12: Probabilistic PCA Exact Closed-Form MLE & Latent Posterior. |
| 13 | [`labs/modules/m13_ch05_eckart_young_image_compression.py`](labs/modules/m13_ch05_eckart_young_image_compression.py) | Module 13: Eckart-Young-Mirsky Optimal Low-Rank Signal Compression. |
| 14 | [`labs/modules/m14_ch05_lora_adapter_init_and_merge.py`](labs/modules/m14_ch05_lora_adapter_init_and_merge.py) | Module 14: LoRA Adapter Initialization, Gradient Flow & Zero-Overhead Merge. |
| 15 | [`labs/modules/m15_ch05_mla_kv_cache_absorption.py`](labs/modules/m15_ch05_mla_kv_cache_absorption.py) | Module 15: Multi-Head Latent Attention (MLA) & Weight-Matrix Absorption. |
| 16 | [`labs/modules/m16_ch05_randomized_svd_power_iters.py`](labs/modules/m16_ch05_randomized_svd_power_iters.py) | Module 16: Halko-Martinsson-Tropp Randomized SVD & Power Iterations. |
| 17 | [`labs/modules/m17_ch06_nonnormal_pseudospectra_kreiss.py`](labs/modules/m17_ch06_nonnormal_pseudospectra_kreiss.py) | Module 17: Non-Normal Transient Amplification, Pseudospectra & Kreiss Bound. |
| 18 | [`labs/modules/m18_ch07_muon_newton_schulz_polar.py`](labs/modules/m18_ch07_muon_newton_schulz_polar.py) | Module 18: Quintic Newton-Schulz Polar Orthogonalization (Muon) & Norm Scaling. |
| 19 | [`labs/modules/m19_ch08_mimo_controllability_pbh.py`](labs/modules/m19_ch08_mimo_controllability_pbh.py) | Module 19: MIMO Controllability — PBH Rank Test vs. Ill-Conditioned Kalman Matrix. |
| 20 | [`labs/modules/m20_ch09_higham_nearest_correlation.py`](labs/modules/m20_ch09_higham_nearest_correlation.py) | Module 20: Higham's Nearest Correlation Matrix via Dykstra Projections. |
| 21 | [`labs/modules/m21_ch10_bartels_stewart_sylvester.py`](labs/modules/m21_ch10_bartels_stewart_sylvester.py) | Module 21 (Chapter 10): Bartels-Stewart Sylvester and Lyapunov Solver. |
| 22 | [`labs/modules/m22_ch10_algebraic_riccati_lqr_kalman.py`](labs/modules/m22_ch10_algebraic_riccati_lqr_kalman.py) | Module 22 (Chapter 10): Continuous-Time Algebraic Riccati Equation for LQR & Kalman. |
| 23 | [`labs/modules/m23_ch10_diffusion_ou_covariance_sde.py`](labs/modules/m23_ch10_diffusion_ou_covariance_sde.py) | Module 23 (Chapter 10): Ornstein-Uhlenbeck Diffusion Covariance & Differential Lyapunov SDE. |
| 24 | [`labs/modules/m24_ch11_cayley_transform_orthogonal_rnn.py`](labs/modules/m24_ch11_cayley_transform_orthogonal_rnn.py) | Module 24 (Chapter 11): Cayley Transform Parameterization for Orthogonal RNN Layers. |
| 25 | [`labs/modules/m25_ch11_symplectic_hmc_leapfrog_vs_euler.py`](labs/modules/m25_ch11_symplectic_hmc_leapfrog_vs_euler.py) | Module 25 (Chapter 11): Symplectic Leapfrog Integrator vs. Explicit Euler in HMC. |
| 26 | [`labs/modules/m26_ch12_qz_generalized_eigenproblem.py`](labs/modules/m26_ch12_qz_generalized_eigenproblem.py) | Module 26 (Chapter 12): Moler-Stewart QZ Algorithm on Singular-B Matrix Pencils. |
| 27 | [`labs/modules/m27_ch12_fisher_lda_and_cca_pencils.py`](labs/modules/m27_ch12_fisher_lda_and_cca_pencils.py) | Module 27 (Chapter 12): Regularized Fisher LDA & Canonical Correlation Analysis Pencils. |
| 28 | [`labs/modules/m28_ch12_johansen_cointegration_vecm.py`](labs/modules/m28_ch12_johansen_cointegration_vecm.py) | Module 28 (Chapter 12): Johansen Cointegration & VECM Recovery via Generalized Eigenproblem. |
| 29 | [`labs/modules/m29_ch13_perron_frobenius_pagerank.py`](labs/modules/m29_ch13_perron_frobenius_pagerank.py) | Module 29 (Chapter 13): Perron-Frobenius Spectral Gap & PageRank Power-Method Convergence. |
| 30 | [`labs/modules/m30_ch13_log_domain_sinkhorn_ot.py`](labs/modules/m30_ch13_log_domain_sinkhorn_ot.py) | Module 30 (Chapter 13): Log-Domain Stabilized Sinkhorn Optimal Transport. |
| 31 | [`labs/modules/m31_ch14_marchenko_pastur_bbp_spike.py`](labs/modules/m31_ch14_marchenko_pastur_bbp_spike.py) | Module 31 (Chapter 14): Marchenko-Pastur Bulk Edges & BBP Spiked Covariance Phase Transition. |
| 32 | [`labs/modules/m32_ch14_ledoit_wolf_shrinkage_portfolio.py`](labs/modules/m32_ch14_ledoit_wolf_shrinkage_portfolio.py) | Module 32 (Chapter 14): Analytic Ledoit-Wolf Covariance Shrinkage & Minimum-Variance Portfolio. |
| 33 | [`labs/modules/m33_ch14_davis_kahan_subspace_perturbation.py`](labs/modules/m33_ch14_davis_kahan_subspace_perturbation.py) | Module 33 (Chapter 14): Davis-Kahan sin(Theta) Eigenvector Subspace Perturbation Bound. |
| 34 | [`labs/modules/m34_ch15_routh_hurwitz_schur_cohn.py`](labs/modules/m34_ch15_routh_hurwitz_schur_cohn.py) | Module 34 (Chapter 15): Routh-Hurwitz & Schur-Cohn Algebraic Stability Certificates. |
| 35 | [`labs/modules/m35_ch15_exact_dmd_koopman_modes.py`](labs/modules/m35_ch15_exact_dmd_koopman_modes.py) | Module 35 (Chapter 15): Truncated Exact Dynamic Mode Decomposition & Koopman Modes. |
| 36 | [`labs/modules/m36_ch16_cg_preconditioning_and_gmres.py`](labs/modules/m36_ch16_cg_preconditioning_and_gmres.py) | Module 36 (Chapter 16): Preconditioned Conjugate Gradient & Arnoldi GMRES. |
| 37 | [`labs/modules/m37_ch16_lanczos_slq_hessian_trace.py`](labs/modules/m37_ch16_lanczos_slq_hessian_trace.py) | Module 37 (Chapter 16): Stochastic Lanczos Quadrature (SLQ) for Hessian Trace & Log-Det. |
| 38 | [`labs/modules/m38_ch17_matrix_differentials_kfac.py`](labs/modules/m38_ch17_matrix_differentials_kfac.py) | Module 38 (Chapter 17): Matrix Differentials & Kronecker-Free K-FAC Preconditioning. |
| 39 | [`labs/modules/m39_ch18_flashattention_online_softmax.py`](labs/modules/m39_ch18_flashattention_online_softmax.py) | Module 39 (Chapter 18): Exact Tiled Online-Softmax FlashAttention. |
| 40 | [`labs/modules/m40_appA_mint_and_black_litterman_qr.py`](labs/modules/m40_appA_mint_and_black_litterman_qr.py) | Module 40 (Appendix A): Whitened-QR MinT Reconciliation & Stacked-QR Black-Litterman. |
