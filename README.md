# (Convex) Order Restored: Gatheral's Conjecture in Uncorrelated Models

Replication of Vladimir Lucic, *(Convex) Order Restored: Gatheral's Conjecture in Uncorrelated Models*,
arXiv:2612.07824 (q-fin.MF, December 2026).

The paper shows that in stochastic-volatility models whose variance `V` is independent of the spot Brownian motion,
local-volatility slices are U-shaped at every variance scale `alpha` if and only if `E[V_t | I_t = i]` is nondecreasing
in the integrated variance `I_t` (Theorem 2.1). Under this condition `I_T^LV <=_cx I_T` (Theorem 3.1); the condition
holds for Heston under the Feller condition (Theorem 4.1, Corollary 4.3); it fails in the independent-coin
counterexample of Section 5.

All experiments are numerical verifications on simulated or exactly computed models; no market data is used.

| Experiment | Script | Content |
|---|---|---|
| exp_1 | `python -m exp.exp1` | Theorem 2.1: Bayes formula (4), U-shaped slices for all `alpha`, limit (11), covariance identity |
| exp_2 | `python -m exp.exp2` | Theorem 4.1: Laplace inversion (14)/(16), log-concavity of `p_t`, monotone `m_t`, series (15), Monte Carlo |
| exp_3 | `python -m exp.exp3` | Corollary 4.3: convex order `I_T^LV <=_cx I_T` in Heston, regularity of Lemma 4.2, scaled family |
| exp_4 | `python -m exp.exp4` | Section 5: coin counterexample, inverted-U slices, symmetric smile, strict reverse order |
| exp_5 | `python -m exp.exp5` | Remark after Theorem 2.1: three-point example |

## Usage

```
pip install -r requirements.txt
python -m pytest                          # unit and reduced-size experiment tests
python -m exp.exp1                        # likewise exp2 ... exp5; outputs go to results/
./reproduce.sh                            # tests and all experiments
```

Each of `exp1`-`exp4` accepts `--full` to use the paper-scale configuration (`*_PAPER` values in `src/config.py`).
The executed configuration (`*_RUN`) equals the paper-scale one for all sample sizes. Approximate runtimes of the
default run on 4 CPUs: exp1 3 min, exp2 3.5 min, exp3 3 min, exp4 4 min, exp5 seconds; the test suite about 5 min.

Layout: `src/` library modules, `exp/` experiment scripts, `tests/` pytest suite, `results/` aggregate tables, metrics
and static figures plus `RESULTS.md` (findings, deviations, items not reproduced), `data/generate_synthetic.py` the
exact simulators of the variance and log-spot models.
