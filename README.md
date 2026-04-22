# American Basket Option Pricing — Kernel Regression & Multi-Fidelity GPR

**Machine Learning for Quantitative Finance | HEC Paris MFin**
**Prof. Ahmed Kebaier | Due: May 1st, 2026**

---

## Overview

This project implements and compares three methods for pricing **American arithmetic-average basket put options** in the Longstaff–Schwartz (LSM) Monte Carlo framework:

| Method | Description |
|---|---|
| **Poly-LSM** | Classical LSM with monomial basis regression (baseline) |
| **Kernel-LSM** | LSM with kernel ridge regression (RBF / squared-exponential) |
| **MF-GPR** | Multi-fidelity co-kriging (Kennedy–O'Hagan) combining cheap and expensive LSM prices |

**Evaluation metric:** Mean Absolute Error (MAE) against a reference price from a fine LSM (10⁶ paths, degree-5 polynomials).

| Method | MAE | Avg. Runtime |
|---|---|---|
| Poly-LSM | **0.0263** | 0.1s |
| Kernel-LSM | 0.0629 | 18.7s |
| MF-GPR | 0.0847 | 3.1s |

---

## Payoff

The arithmetic-average basket put:

$$f(\mathbf{S}_{t_k}) = \left(K - \frac{1}{d}\sum_{i=1}^{d} S^{(i)}_{t_k}\right)^+$$

---

## Methods

### 1 · Polynomial LSM (Baseline)

Standard Longstaff–Schwartz (2001) backward induction. Continuation values are approximated by least-squares regression onto a monomial basis `[1, A, A², ..., Aᵈ, S₁, ..., Sₐ]` where `A` is the arithmetic basket average.

**Key implementation details:**
- Vectorised discounting via cumulative time arrays (`cum_t`) — no Python loops over paths
- Final discount to t=0 via NumPy advanced indexing

### 2 · Kernel-LSM

Replaces the polynomial basis with an **RBF kernel ridge regressor** in the LSM loop.

- Kernel: `k(x, x') = σ_f² exp(−‖x − x'‖² / 2ℓ²)`
- Hyperparameters `(ℓ, σ_f)` optimised by **NLML** (negative log marginal likelihood) with multiple random restarts — re-estimated **per exercise step** on a 300-point subsample
- ITM regression set capped at **500 paths** per step to keep O(n³) Cholesky tractable
- Per-step feature standardisation (zero mean / unit variance)
- Regularisation: `λ = σ_n² = 0.01²`, matching the MC noise level

### 3 · Multi-Fidelity GPR (Co-Kriging)

Kennedy–O'Hagan (2000) model:

$$f_H(x) = \rho\, f_L(x) + \delta(x)$$

where `f_L` = cheap LSM (M_low paths), `f_H` = expensive LSM (M_high paths), and `δ ~ GP(0, k_δ)` is a discrepancy process.

**Block covariance structure:**

$$\mathbf{K} = \begin{bmatrix} k_L(X_L, X_L) + \sigma_{\varepsilon,L}^2 I & \rho\, k_L(X_L, X_H)\\ \rho\, k_L(X_H, X_L) & \rho^2 k_L(X_H, X_H) + k_\delta(X_H, X_H) + \sigma_{\varepsilon,H}^2 I \end{bmatrix}$$

**Key implementation details:**
- **ARD RBF kernel** with one length-scale per input dimension
- Analytic gradient of the NLML for efficient L-BFGS-B optimisation
- Input features: full per-asset moneyness vector `x = S₀/K ∈ ℝᵈ`
- LHS design of 20–30 points in a ±15% neighbourhood of `S₀`
- Hyperparameter layout: `[logsigma_L, logtheta_L_1..D, logsigma_δ, logtheta_δ_1..D, ρ, log_ε_L, log_ε_H]`
