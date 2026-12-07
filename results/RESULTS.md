# Results

Paper: Vladimir Lucic, *(Convex) Order Restored: Gatheral's Conjecture in Uncorrelated Models*, arXiv:2612.07824v1
[q-fin.MF], 4 December 2026 (Imperial College London).

The paper is theoretical and reports no numerical tables. Each experiment verifies a statement of the paper numerically;
the "paper value" is the property the paper asserts. All numbers below come from the files in `results/` written by the
final run (`python -m exp.exp1` ... `python -m exp.exp5`, parameters in `src/config.py`). Monte Carlo sizes are the paper-scale
ones (N = 1e6 paths, 2000 / 3000 Euler steps); the run configuration equals the `*_PAPER` configuration.

Verdict rule: "reproduced" when the asserted property holds within Monte Carlo error (|z| < 3) or to numerical round-off
for exact computations.

Model used for experiments 1-3 (parameters are not given in the paper): uncorrelated Heston with kappa = 1.5, theta = 0.3,
xi = 0.9, v0 = 0.1 (d = 4*kappa*theta/xi^2 = 2.22 >= 2, Feller); Feller-violating control theta = 0.1 (d = 0.74).

## Experiment 1: Theorem 2.1, monotone conditional mean versus U-shaped slices at all variance scales

Files: `exp1_metrics.json`, `exp1_slices_vs_bayes.csv`, `exp1_limit_11.csv`, `exp1_covariance_identity.csv`,
`exp1_conditional_mean_monotonicity.csv`, `exp1_regime_shapes.csv`, `exp1_heston_slices.png`.

| Check | Paper statement | Result | Verdict |
|---|---|---|---|
| Binned `m_t(i)` in Heston (N = 1e6) | nondecreasing (2) | largest decrease between adjacent bins z = -1.82 (no significant decrease) | reproduced |
| Exact-law `m_t` and slices, alpha in {0.25,...,16} | all slices U-shaped when (2) holds | all nondecreasing in abs(k): true | reproduced |
| Monte Carlo slices vs. U-shape | U-shaped within MC error | largest decrease z = 2.89; 0 decreases with z > 3 | reproduced |
| Bayes formula (4) vs. Monte Carlo regression | equality | max abs z = 2.62, rms z = 1.01 | reproduced |
| Limit (11), alpha_n = 2^n, n <= 14 | `lambda_alpha(t, alpha y/2)/alpha -> m_t(y)` | abs error 0.062 at alpha = 1 (mean over y), 6.8e-4 at alpha = 2^14 | reproduced |
| Covariance identity | `(lambda(k2)-lambda(k1))/alpha = Cov_pi(m,l)/E_pi[l]` | max abs difference 6.4e-15; covariances nonnegative | reproduced |
| Coin model, 2 < t < 3 | decreasing part of `m_t` gives inverted-U slices | `m_t` not monotone; slices nonincreasing in abs(k) at every alpha; none nondecreasing; Bayes vs closed form 2.7e-15 | reproduced |
| Feller-violating control (d < 2) | monotonicity left open by the paper | `m_t` and slices nondecreasing (informative only) | not compared |

## Experiment 2: Theorem 4.1, log-concave density of I_t and monotone `m_t` in Heston under Feller

Files: `exp2_metrics.json`, `exp2_heston_feller.csv`, `exp2_series_15.csv`, `exp2_control_d_lt_2.csv`,
`exp2_ncx2_density_at_zero.csv`, `exp2_density_and_conditional_mean.png`. Maturities t in {0.25, 0.5, 1, 2}.

| Check | Paper statement | Result | Verdict |
|---|---|---|---|
| Riccati solution (14), identity (16) bracket | closed forms | max abs error 1.1e-12 (b), 4.9e-13 (integral of b), 6.1e-16 (bracket) | reproduced |
| `p_t` positive | positive on (0, inf) | true at all maturities | reproduced |
| `p_t` log-concave | log-concave | true at all maturities; largest second derivative of log p_t = -0.076 | reproduced |
| `m_t = (p_t * nu_t)/p_t` strictly increasing | strictly increasing version | true at all maturities; smallest increment 3.5e-4 | reproduced |
| Series (15), 150 terms on a 2000-point grid | reproduces the law of `I_t` | KS distance to the exact CDF <= 0.0019 at every t (5% critical value 0.00215); log-Laplace error <= 0.074 (t = 2), 0.0026 (t = 0.25); tail sum of `d*gamma_j + zeta_j^2` below 1.5e-4 | reproduced |
| Exact Monte Carlo cross-check (1e6 paths) | agreement with semi-analytic `p_t`, `m_t` | max abs z = 3.07 (conditional mean), 3.24 (bin probabilities), 1.13 (identity (16)) over 4 maturities x 50 bins | partially reproduced (a few bins slightly above |z| = 3 among 400 comparisons) |
| Control d < 2: termwise argument | noncentral chi-square density diverges at 0, termwise argument fails | density at zero diverges (`exp2_ncx2_density_at_zero.csv`); `control_termwise_argument_fails = true` | reproduced |
| Control d < 2: `p_t` | not claimed by the paper | numerical second derivative of log p_t is positive (log-concavity fails); `m_t` still increasing | informative only |

## Experiment 3: Corollary 4.3, convex order `I_T^LV <=_cx I_T` for uncorrelated Heston

T = 1, 1e6 Heston paths, 1e6 local-volatility paths, 2000 Euler steps. Files: `exp3_metrics.json`,
`exp3_convex_order_calls.csv`, `exp3_scaled_family.csv`, `exp3_estimator_cross_check.csv`, `exp3_convex_order.png`.

| Check | Paper statement | Result | Verdict |
|---|---|---|---|
| Equality of means (12) | `E[I^LV] = E[I]` | right-point scheme: 0.196399 vs 0.196273 (difference 1.3e-4, z = 0.93); exact `E[I_T]` = 0.196417 | reproduced |
| Call inequalities over 25 strikes | `E[(I^LV-K)^+] <= E[(I-K)^+]` | max difference +1.3e-4 (z = 0.93, within noise); 0 strikes above +3 s.e.; 23 strikes below -3 s.e.; min difference -0.0364 | reproduced |
| Second moment | `E[(I^LV)^2] <= E[I^2]` | 0.03992 vs 0.05534 (difference -0.0154, z = -178) | reproduced |
| Left-point scheme (same checks) | same | mean difference 4.9e-5 (z = 0.36); second moment 0.03988; 0 strikes above +3 s.e. | reproduced |
| Slices U-shaped (200 maturities in [0.005, 1]) | U-shaped | max decrease in abs(k) 1.1e-14 (round-off) in all 200 slices; 190 slices strictly nondecreasing under the exact test, the other 10 flat to round-off | reproduced |
| Lemma 4.2 regularity | positive, continuous, Lipschitz, linear growth | lambda in [0.101, 1.159]; max slope in k 0.50; sup lambda/(1+abs(k)) = 0.30; largest jump between adjacent maturities 0.031 | reproduced |
| Marginal check of the LV diffusion | `X_T^LV` has the law of `X_T` | `E[exp(X_T^LV)]` = 0.9994; var 0.2005 vs 0.2008 | reproduced |
| Scaled family (alpha in {0.5, 2, 4}) | parameters (alpha v0, kappa, alpha theta, sqrt(alpha) xi) keep d, slices U-shaped | d preserved; slices U-shaped; max relative difference to the alpha-slice of the base model 0.55% | reproduced |
| Estimator cross-check (Rao-Blackwellised (4) vs binned regression) | same function | max abs z = 2.19 | reproduced |

## Experiment 4: independent-coin counterexample of Section 5

3000 Euler steps, 1e6 local-volatility paths, 4e6 Monte Carlo paths for the regression check. Files: `exp4_metrics.json`,
`exp4_slice_shapes.csv`, `exp4_logistic_fit.csv`, `exp4_mc_slice_check.csv`, `exp4_smile_symmetry.csv`,
`exp4_lv_marginal_calls.csv`, `exp4_slices.png`.

| Check | Paper statement | Result | Verdict |
|---|---|---|---|
| Integrated variances | `I^A > I^B` on (1,2) and (2,3); `I_3 = 6` in both regimes | formulas exact (error 0); `I_3^A = I_3^B = 6`; `V^A < V^B` on (2,3), `V^A > V^B` on (1,2) | reproduced |
| Slice shapes, alpha in {0.25, 1, 4, 16} | U on (1,2); inverted-U on (2,3); flat at t = 3 | all U on (1,2); all inverted-U on (2,3); flat at t = 3 and t <= 1 | reproduced |
| Logistic posterior `(1+exp(-A-Bk^2))^-1` | A, B bounded, B >= 0 | residual 4.9e-15; B_min = 5.2e-4 > 0; abs(A) <= 3.22 | reproduced |
| Bounds | lambda in [1,3]; = 2 on [0,1]; -> 3 for large abs(k) on compact subintervals of (1,2); lambda(t,0) >= 2 on (2,3] | lambda in [1.26, 2.74]; deviation from 2 on [0,1] is 0; 3.0 at abs(k) = 40; lambda(t,0) in [2.0, 2.24] | reproduced |
| Monte Carlo regression vs. semi-analytic lambda | agreement | max abs z = 2.34 | reproduced |
| Implied-volatility smile | symmetric (Renault-Touzi) | max asymmetry 1.3e-15 | reproduced |
| Mean of `I_3^LV` | 6 | 6.00007, 95% CI of the difference [-7e-5, 2.0e-4] (right-point); left-point and trapezoid rules agree | reproduced |
| Strict reverse order | `E[(I_3^LV-6)^+] > 0 = E[(I_3-6)^+]` | 0.02654, 95% bootstrap CI [0.02645, 0.02661] (right-point); 0.02645 (left), 0.02649 (trapezoid) | reproduced |

## Experiment 5: three-point example of the Remark after Theorem 2.1

Files: `exp5_metrics.json`, `exp5_path_check.csv`, `exp5_alpha_scan.csv`, `exp5_slices.png`.

| Check | Paper statement | Result | Verdict |
|---|---|---|---|
| Paths `(A_1, A_2)` in {(1,3), (0,12), (1,21)} | `(I_1, V_1)` = (3/2,2), (2,1), (3,2) | max abs error 4.4e-16 | reproduced |
| Probabilities | proportional to `sqrt(i) e^{i/8}` | 0.2541, 0.3124, 0.4335 | reproduced |
| Weight ratios at alpha = 1 | `e^{-x}, 1, e^{x}`, x = k^2/12 | max error 5.3e-15 | reproduced |
| Closed form | `lambda(1,k) = 2 - (1+e^{-x}+e^{x})^{-1}`, increasing in abs(k) | max abs error 4.4e-16; strictly increasing; value 5/3 at k = 0 | reproduced |
| `m_1` | nonmonotone (2, 1, 2) | (2, 1, 2) | reproduced |
| Other scales | slice need not be U-shaped | not U-shaped at alpha in {1.25, 1.5, 2, 4, 8, 16}; U-shaped at alpha in {0.1, 0.25, 0.5, 0.75, 1} | reproduced |
| Monte Carlo of the alpha = 1 slice (2e6 paths) | agreement with the closed form | max abs z = 2.96 | reproduced |

## Deviations from the paper

- Data: no market data is involved; all models are simulated or evaluated exactly (the paper has no data section).
- Parameters: the paper gives no Heston parameters, horizon, grids, bin counts or sample sizes. Values are in `src/config.py`
  (kappa = 1.5, theta = 0.3, xi = 0.9, v0 = 0.1, T = 1 for experiment 3, maturities in {0.25, 0.5, 1, 2} for experiment 2).
- Local variance in experiment 3 is estimated by the Rao-Blackwellised Bayes formula (4) at alpha = 1 on the empirical law of
  `I_t` (2000 equal-mass bins) rather than by a plain binned conditional mean of `V_t` on `X_t`; the binned estimator is run as a
  cross-check (`exp3_estimator_cross_check.csv`). The surface is symmetrised in k, floored at 1e-4 and interpolated on a
  200 x 241 (t, k) grid; the left-point and right-point rules for `I_T^LV` are both reported.
- Experiment 2 inverts the Laplace transform (14)/(16) by trapezoid-rule Fourier inversion of the characteristic function (q = -iu)
  rather than Talbot or Gaver-Stehfest; the series (15) is computed by discretising K(s,r) on a 2000-point grid and
  retaining 150 terms. The paper does not specify an inversion method.
- Experiment 2, Monte Carlo cross-check: 3.07 and 3.24 slightly exceed the |z| = 3 threshold among 400 bin comparisons; a few
  such values are expected by chance, and the cause was not further investigated.
- Experiment 2, control d < 2: the paper only remarks that the termwise log-concavity argument fails. The numerical second
  derivative of log p_t is positive at the control parameters, i.e. `p_t` itself is not log-concave there; the paper does not
  state this. `m_t` is nevertheless found increasing in the control (the paper leaves this open).
- Implied-volatility inversions use `scipy.optimize.brentq`; no external library such as QuantLib is used.

## Not reproduced

Nothing to report. The paper's proofs (Theorem 3.1 argument via backward comparison, the support-theorem tube argument of
Section 5) are not reproduced as such; their statements are checked numerically above.
