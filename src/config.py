"""All experiment parameters (module-level variables only).

Each variable carries its meaning, unit and source. "Not specified in the paper"
means the paper gives no value and the number is a choice made for the numerical
verification. The `*_PAPER` / `*_RUN` pairs hold the paper-scale setting and the
executed setting; `--full` in an experiment script selects the `*_PAPER` value.
"""

# ---------------------------------------------------------------- shared
SEED = 12345  # base seed of all random number generators; not specified in the paper
TOL_Z = 3.0  # |z| threshold used to declare a violation of a monotonicity / ordering statement beyond Monte Carlo noise; not specified in the paper

# Uncorrelated Heston (CIR) variance, Section 4: dV = (a - kappa V) dt + xi sqrt(V) dB, a = kappa*theta
HESTON_KAPPA = 1.5  # mean-reversion speed (1/year); not specified in the paper
HESTON_THETA = 0.3  # long-run variance level; not specified in the paper
HESTON_XI = 0.9  # volatility of variance; Feller ratio d = 4*kappa*theta/xi^2 = 2.22 >= 2; not specified in the paper
HESTON_V0 = 0.1  # initial variance v0 > 0 (Theorem 4.1); not specified in the paper
HESTON_THETA_CONTROL = 0.1  # long-run variance of the Feller-violating control, d = 0.74 < 2 (Remark after Theorem 4.1); not specified in the paper
CIR_STEPS_PER_YEAR = 200  # exact-transition steps per unit time; I_t is accumulated with the trapezoid rule; not specified in the paper

# ---------------------------------------------------------------- exp_1 (Theorem 2.1)
EXP1_MATURITIES = (0.5, 1.0)  # maturities t at which the slices are examined (years); not specified in the paper
EXP1_ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)  # variance scalings alpha for the slices; Section 2
EXP1_N_PATHS_PAPER = 1_000_000  # Monte Carlo paths N >= 1e6 (experiment protocol)
EXP1_N_PATHS_RUN = 1_000_000  # executed number of paths
EXP1_N_BINS_I = 60  # equal-mass bins of I_t for the binned conditional mean m_t(i); not specified in the paper
EXP1_N_BINS_K = 40  # equal-mass bins of |k| for the symmetrized slice estimate; not specified in the paper
EXP1_K_QUANTILE_MAX = 0.995  # upper quantile of |X| up to which slices are examined; not specified in the paper
EXP1_ALPHA_LIMIT_POWERS = tuple(range(0, 15))  # alpha_n = 2^n, n in this range, for the limit (11)
EXP1_LIMIT_Y_QUANTILES = (0.2, 0.35, 0.5, 0.65, 0.8)  # quantiles of mu_t at which y is taken for the limit (11); not specified in the paper
EXP1_BAYES_SUBSAMPLE = 200_000  # paths on which Eq. (4) is averaged per |k| bin for the comparison with the Monte Carlo slice; not specified in the paper
EXP1_N_QUAD_NODES = 1000  # equal-mass bins of the empirical law of I_t used as quadrature nodes for Eq. (4); not specified in the paper
EXP1_N_EXACT_GRID = 3000  # nodes of the semi-analytic law of I_t (Fourier inversion of (14)) used for quadrature in (11); not specified in the paper
EXP1_N_K_EXACT = 200  # |k| nodes of the exact-slice monotonicity test; not specified in the paper
EXP1_COIN_T = 2.5  # maturity of the coin-model check in 2 < t < 3 (Section 5); not specified in the paper
EXP1_COV_K_PAIRS = ((0.1, 0.4), (0.2, 1.0), (0.5, 2.0))  # (k1, k2) pairs for the covariance identity; not specified in the paper

# ---------------------------------------------------------------- exp_2 (Theorem 4.1)
EXP2_MATURITIES = (0.25, 0.5, 1.0, 2.0)  # maturities t (years); not specified in the paper
EXP2_FOURIER_DU = 0.1  # spacing of the frequency grid of the trapezoid-rule Fourier inversion of (14); aliasing period 2*pi/du must exceed the support of I_t; not specified in the paper
EXP2_N_I_GRID = 1500  # number of points of the i grid where p_t and m_t are evaluated; not specified in the paper
EXP2_CONTROL_MATURITIES = (0.5, 1.0)  # maturities of the Feller-violating control (Laplace inversion only); not specified in the paper
EXP2_DENSITY_FLOOR = 1e-4  # p_t / max p_t below which the grid is cut (round-off of the inversion); not specified in the paper
EXP2_LOGCONC_TOL = 1e-3  # tolerated positive second difference of log p_t (numerical tolerance); not specified in the paper
EXP2_KL_GRID_PAPER = 2000  # points of the grid used to discretise K(s,r) for the series (15)
EXP2_KL_GRID_RUN = 1000  # executed grid size (time limit)
EXP2_KL_TERMS = 150  # number of retained terms j of the series (15); chosen so that the tail of sum(d*gamma_j + zeta_j^2) is negligible
EXP2_SERIES_N_PATHS = 400_000  # draws of the truncated series (15); not specified in the paper
EXP2_MC_N_PATHS_PAPER = 1_000_000  # exact Monte Carlo paths for the cross-check
EXP2_MC_N_PATHS_RUN = 1_000_000  # executed paths
EXP2_MC_N_BINS = 50  # equal-mass bins of I_t for the Monte Carlo conditional mean; not specified in the paper
EXP2_ODE_Q = (0.5, 2.0, 10.0)  # values of q at which the closed-form Riccati solution is compared with an ODE solver; not specified in the paper

# ---------------------------------------------------------------- exp_3 (Corollary 4.3)
EXP3_T = 1.0  # horizon T (years); not specified in the paper
EXP3_N_PATHS_PAPER = 1_000_000  # paths N1 for the Heston side and N2 for the local-volatility side (experiment protocol: >= 1e6)
EXP3_N_PATHS_RUN = 1_000_000  # executed number of paths
EXP3_N_STEPS_PAPER = 2000  # Euler steps of the local-volatility SDE (experiment protocol: >= 2000)
EXP3_N_STEPS_RUN = 2000  # executed Euler steps
EXP3_N_T_GRID = 200  # number of maturities t_j = j*T/n at which lambda(t_j, .) is estimated; not specified in the paper
EXP3_N_K_GRID = 241  # number of log-moneyness nodes of the lambda surface; not specified in the paper
EXP3_K_SD_RANGE = 7.0  # half-width of the k grid in units of the largest sd of X_T; outside it lambda is held constant; not specified in the paper
EXP3_N_I_BINS = 2000  # equal-mass bins of I_t compressing the empirical law mu_t for the Bayes quadrature; not specified in the paper
EXP3_LAMBDA_FLOOR = 1e-4  # positive floor imposed on lambda; not specified in the paper
EXP3_SCALED_N_PATHS = 400_000  # paths of each scaled-family simulation; not specified in the paper
EXP3_SCALED_N_K = 120  # k nodes in [0, k_max] of the scaled-family slice comparison; not specified in the paper
EXP3_CALL_STRIKES_N = 25  # number of strikes K of the call-payoff comparison; not specified in the paper
EXP3_ALPHAS = (0.5, 2.0, 4.0)  # variance scalings for the scaled-family check; Section 4
EXP3_LV_BATCH = 250_000  # paths per batch of the Euler scheme (memory); not specified in the paper
EXP3_LAMBDA_ESTIMATOR = "bayes"  # "bayes": Rao-Blackwellised Eq. (4) at alpha=1 on the empirical law; "binned": binned conditional mean of V_t on X_t
EXP3_BINNED_N_K_BINS = 60  # |k| bins of the binned estimator used as a cross-check of the Bayes estimator; not specified in the paper

# ---------------------------------------------------------------- exp_4 (Section 5 coin counterexample)
COIN_V_A = (2.0, 3.0, 1.0)  # variance on the unit intervals of [0,3], path A; Section 5
COIN_V_B = (2.0, 1.0, 3.0)  # variance on the unit intervals of [0,3], path B; Section 5
COIN_T = 3.0  # horizon (years); Section 5
EXP4_ALPHAS = (0.25, 1.0, 4.0, 16.0)  # variance scales for the slice-shape checks; Section 5 states "every variance scale"
EXP4_SLICE_TIMES = (0.5, 1.25, 1.5, 1.75, 2.25, 2.5, 2.75, 3.0)  # maturities of the slice checks; not specified in the paper
EXP4_K_MAX = 6.0  # half-width of the |k| grid of the slice checks; not specified in the paper
EXP4_N_K = 1201  # number of k nodes; not specified in the paper
EXP4_MC_N_PATHS = 4_000_000  # Monte Carlo paths of the regression cross-check of lambda; not specified in the paper
EXP4_MC_N_BINS = 40  # |k| bins of the Monte Carlo regression; not specified in the paper
EXP4_SMILE_STRIKES_LOG = (0.1, 0.25, 0.5, 1.0)  # |k| values of the implied-volatility symmetry check; not specified in the paper
EXP4_LV_N_PATHS_PAPER = 1_000_000  # local-volatility paths (experiment protocol)
EXP4_LV_N_PATHS_RUN = 1_000_000  # executed paths
EXP4_LV_N_STEPS_PAPER = 3000  # Euler steps over [0,3] (experiment protocol: >= 3000)
EXP4_LV_N_STEPS_RUN = 3000  # executed Euler steps
EXP4_LV_BATCH = 250_000  # paths per batch; not specified in the paper
EXP4_BOOTSTRAP_REPS = 200  # bootstrap replications for the confidence intervals; not specified in the paper

# ---------------------------------------------------------------- exp_5 (Remark after Theorem 2.1)
THREEPT_I = (1.5, 2.0, 3.0)  # values of I_1; Remark after Theorem 2.1
THREEPT_V = (2.0, 1.0, 2.0)  # corresponding values of V_1; Remark after Theorem 2.1
THREEPT_A = ((1.0, 3.0), (0.0, 12.0), (1.0, 21.0))  # (A_1, A_2) realising the three values; Remark after Theorem 2.1
EXP5_ALPHAS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 4.0, 8.0, 16.0)  # variance scales examined; the paper does not state which fail
EXP5_K_MAX = 10.0  # |k| grid half-width; experiment protocol
EXP5_N_K = 2001  # number of |k| grid points; experiment protocol
EXP5_MC_N_PATHS = 2_000_000  # optional Monte Carlo sanity check of the alpha=1 slice; not specified in the paper
