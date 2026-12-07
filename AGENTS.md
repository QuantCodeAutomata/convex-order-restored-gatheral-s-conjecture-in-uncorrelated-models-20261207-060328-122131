# Guide for coding agents

Implements the numerical verifications of Lucic, "(Convex) Order Restored: Gatheral's Conjecture in Uncorrelated
Models" (arXiv:2612.07824). Synthetic models only; no market data and no API keys are needed.

Layout
- `src/config.py`: every experiment parameter (module-level variables, each commented with meaning and source).
- `src/`: flat modules: `bayes` (formula (4), slices, covariance identity), `heston_laplace` (transform (14), identity (16),
  Laplace inversion, series (15)), `local_vol` (lambda surface, local-volatility Euler scheme), `coin`, `three_point`,
  `implied_vol`, `report` (writers for `results/`).
- `data/generate_synthetic.py`: exact CIR / log-spot simulation used by all experiments.
- `exp/exp1.py` ... `exp/exp5.py`: experiments, run as `python -m exp.expN [--full]`.
- `tests/`: `test_src.py` unit tests; `test_exp.py` reduced-size experiment workflows.
- `results/`: aggregate tables (`.csv`/`.json`) and `.png` figures; `RESULTS.md` has the findings.

Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -m "not market_data"` (no test uses market data)
- Experiments: `python -m exp.exp1` ... `python -m exp.exp5`; paper-scale configuration with `--full`; everything via `./reproduce.sh`.

Conventions
- Parameters only in `src/config.py`; no `sys.path` edits; no time series, caches or `.html` files in the repository.
- Experiment commands overwrite the files in `results/`; the numbers and verdicts in `results/RESULTS.md` must be
  checked against the new files and updated by hand after a rerun.
- API keys, if ever needed, live in an uncommitted `.env`.
