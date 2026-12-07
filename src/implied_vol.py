"""Black-Scholes prices and implied volatility for zero rates and S_0 = 1 (scipy brentq)."""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_call_total_variance(strike: float, total_variance: float) -> float:
    """Call price E[(e^X - K)^+] for X ~ N(-w/2, w), w = total variance (forward 1)."""
    if total_variance <= 0:
        return max(1.0 - strike, 0.0)
    sd = np.sqrt(total_variance)
    d1 = (-np.log(strike) + 0.5 * total_variance) / sd
    return float(norm.cdf(d1) - strike * norm.cdf(d1 - sd))


def mixture_call_price(strike: float, total_variances: list[float], probs: list[float]) -> float:
    """Call price of a mixture of lognormal laws with forward 1 (e.g. the coin model, Section 5)."""
    return float(sum(p * bs_call_total_variance(strike, w) for p, w in zip(probs, total_variances)))


def implied_total_variance(price: float, strike: float) -> float:
    """Black-Scholes total variance sigma^2 T reproducing `price` at `strike` (forward 1)."""
    lo, hi = 1e-10, 50.0
    return float(brentq(lambda w: bs_call_total_variance(strike, w) - price, lo, hi, xtol=1e-14, rtol=1e-13))


def implied_vol(price: float, strike: float, maturity: float) -> float:
    """Implied volatility sqrt(w/T)."""
    return float(np.sqrt(implied_total_variance(price, strike) / maturity))
