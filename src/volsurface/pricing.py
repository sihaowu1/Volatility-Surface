"""European Black prices and inverse prices, using discounted forwards."""

import math

from scipy.optimize import brentq
from scipy.special import ndtr


def price(
    forward: float, strike: float, years: float, discount: float, iv: float, side: str
) -> float:
    """Price a call or put. IV is annualized and expressed as a decimal."""
    if side not in ("call", "put") or min(forward, strike, years, discount) <= 0 or iv < 0:
        raise ValueError("Invalid option parameters")
    sign = 1 if side == "call" else -1
    if iv == 0:
        return discount * max(sign * (forward - strike), 0.0)
    scale = iv * math.sqrt(years)
    d1 = math.log(forward / strike) / scale + scale / 2
    d2 = d1 - scale
    return float(discount * sign * (forward * ndtr(sign * d1) - strike * ndtr(sign * d2)))


def implied_vol(
    premium: float, forward: float, strike: float, years: float, discount: float, side: str
) -> float:
    """Return NaN for out-of-bounds prices or IVs above the 1000% solver cap."""

    def residual(iv):
        return price(forward, strike, years, discount, iv, side) - premium

    ceiling = discount * (forward if side == "call" else strike)
    if not math.isfinite(premium) or premium >= ceiling or residual(0) >= 0 or residual(10) < 0:
        return math.nan
    return brentq(residual, 0.0, 10.0, xtol=1e-10)
