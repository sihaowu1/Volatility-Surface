"""Independent raw SVI fits in forward log-moneyness and total variance."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SVI:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def variance(self, k):
        x = k - self.m
        return self.a + self.b * (self.rho * x + np.hypot(x, self.sigma))

    def density_factor(self, k):
        """Gatheral and Jacquier (2014), equation 2.1. Negative implies negative density."""
        x = k - self.m
        z = np.hypot(x, self.sigma)
        w = self.variance(k)
        dw = self.b * (self.rho + x / z)
        ddw = self.b * self.sigma**2 / z**3
        return (1 - k * dw / (2 * w)) ** 2 - dw**2 * (1 / w + 0.25) / 4 + ddw / 2


def _unpack(params, t):
    # Fit the minimum annual variance and annual slope for conditioning across maturities.
    minimum, slope, rho, m, sigma = params
    a = minimum - slope * sigma * np.sqrt(1 - rho**2)
    return SVI(t * a, t * slope, rho, m, sigma)


def fit(quotes: pd.DataFrame) -> SVI:
    t = quotes.t.iloc[0]
    k, iv = quotes.k.to_numpy(), quotes.iv.to_numpy()
    scale = np.maximum((quotes.ask_iv - quotes.bid_iv).to_numpy() / 2, 0.001)

    def residual(params):
        return (np.sqrt(_unpack(params, t).variance(k) / t) - iv) / scale

    result = least_squares(
        residual,
        [np.median(iv) ** 2, 0.1, -0.3, 0, 0.15],
        bounds=([1e-10, 0, -0.999, -0.5, 0.001], [101, 20, 0.999, 0.5, 1]),
        loss="soft_l1",
        max_nfev=1000,
        x_scale="jac",
        ftol=1e-7,
    )
    if not result.success:
        raise RuntimeError("SVI did not converge")
    return _unpack(result.x, t)


def holdout(quotes):
    """Benchmark every fifth interior strike. Both methods see the same training set."""
    mask = np.arange(len(quotes)) % 5 == 2
    mask[-1] = False
    train, test = quotes[~mask], quotes[mask].copy()
    model = fit(train)
    test["svi"] = np.sqrt(model.variance(test.k) / test.t)
    test["linear"] = np.interp(test.k, train.k, train.iv)
    return test[["expiry", "strike", "k", "iv", "svi", "linear"]]
