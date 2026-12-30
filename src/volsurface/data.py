"""Sources share a flat snapshot schema so a run can be replayed from CSV."""

from datetime import UTC, datetime
from math import exp

import numpy as np
import pandas as pd

from .pricing import price

COLUMNS = ["ticker", "asof", "spot", "expiry", "side", "strike", "bid", "ask"]


def demo() -> pd.DataFrame:
    """Deterministic fictional equity. Smooth non-SVI smile with noisy, rounded quotes."""
    rng = np.random.default_rng(42)
    asof = pd.Timestamp("2025-01-03T21:00:00Z")
    rows = []
    for weeks in (1, 2, 3, 4, 6, 8, 10, 13, 17, 21, 26, 35, 43, 52, 65, 78):
        expiry = (asof + pd.Timedelta(weeks=weeks)).date().isoformat()
        t = (expiry_close(pd.Series([expiry])).iloc[0] - asof).total_seconds() / 31536000
        forward = 100 * exp(0.03 * t)
        step = 0.5 if weeks <= 2 else (1.0 if weeks < 10 else 2.0)
        for strike in np.arange(60, 146, step):
            k = np.log(strike / forward)
            smile = 0.205 + 0.06 * exp(-6 * t) - 0.14 * k + 0.65 * k * k / (1 + t)
            for side in ("put", "call"):
                iv = smile + rng.normal(0, 0.002)
                mid = price(forward, strike, t, exp(-0.04 * t), iv, side)
                spread = 0.015 + 0.012 * mid + rng.uniform(0, 0.01)
                bid = round(max(0, mid - spread), 2)
                ask = round(mid + spread, 2)
                rows.append(("DEMO", asof.isoformat(), 100, expiry, side, strike, bid, ask))
    return pd.DataFrame(rows, columns=COLUMNS)


def expiry_close(dates: pd.Series) -> pd.Series:
    """Approximate regular US equity option close in local wall time, including DST."""
    local = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce") + pd.Timedelta(hours=16)
    return local.dt.tz_localize("America/New_York").dt.tz_convert("UTC")


def fetch(ticker: str) -> pd.DataFrame:
    """Fetch each expiration once. Keep provider IV for reference only."""
    import yfinance as yf

    asset = yf.Ticker(ticker)
    closes = asset.history(period="5d", auto_adjust=False)["Close"].dropna()
    if closes.empty:
        raise ValueError(f"No underlying close for {ticker}")
    asof = datetime.now(UTC).isoformat()
    parts = []
    for expiry in asset.options:
        chain = asset.option_chain(expiry)
        for side, frame in [("call", chain.calls), ("put", chain.puts)]:
            if frame is not None and not frame.empty:
                parts.append(frame.assign(side=side, expiry=expiry))
    if not parts:
        raise ValueError(f"No option chain for {ticker}")
    quotes = pd.concat(parts, ignore_index=True)
    quotes = quotes.assign(ticker=ticker.upper(), asof=asof, spot=float(closes.iloc[-1]))
    return quotes[COLUMNS + ["impliedVolatility", "volume", "openInterest", "lastTradeDate"]]
