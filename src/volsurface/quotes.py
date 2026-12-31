"""Audit a single, consistently timestamped option chain."""

import numpy as np
import pandas as pd

from .data import COLUMNS, expiry_close
from .pricing import implied_vol


def clean(
    raw: pd.DataFrame, rate: float = 0.04, dividend: float = 0.01, max_spread: float = 0.25
) -> pd.DataFrame:
    """Retain every row with a single rejection reason or an 'accepted' label."""
    if missing := set(COLUMNS) - set(raw.columns):
        raise ValueError(f"Missing snapshot columns: {sorted(missing)}")
    if raw.empty or any(
        raw[c].nunique() != 1 or raw[c].isna().any() for c in ("spot", "asof", "ticker")
    ):
        raise ValueError("Expected one ticker, spot and timestamp for the whole snapshot")
    if not np.isfinite([rate, dividend, max_spread]).all() or max_spread <= 0:
        raise ValueError("Use finite carry inputs and a positive maximum spread")
    df = raw.reset_index(drop=True).copy()
    asof = pd.Timestamp(df.at[0, "asof"])
    spot = float(df.at[0, "spot"])
    if asof.tzinfo is None or not np.isfinite(spot) or spot <= 0:
        raise ValueError("Expected a timezone-aware asof and positive spot")
    for col in ("bid", "ask", "strike"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["t"] = (expiry_close(df.expiry) - asof).dt.total_seconds() / 31536000
    df["forward"] = spot * np.exp((rate - dividend) * df.t)
    df["mid"] = (df.bid + df.ask) / 2
    df["spread"] = (df.ask - df.bid) / df.mid.where(df.mid > 0)
    df["k"] = np.log(df.strike.where(df.strike > 0) / df.forward)
    df["reason"] = "accepted"

    def reject(mask, reason):
        df.loc[mask & df.reason.eq("accepted"), "reason"] = reason

    reject(~np.isfinite(df.t) | (df.t <= 0), "expired or invalid date")
    reject(
        ~np.isfinite(df[["strike", "bid", "ask", "k"]]).all(axis=1)
        | ~df.side.isin(["put", "call"]),
        "invalid contract",
    )
    reject((df.bid <= 0) | (df.ask < df.bid), "empty or crossed")
    reject(df.spread > max_spread, "wide spread")
    reject((df.side.eq("call") & (df.k < 0)) | (df.side.eq("put") & (df.k >= 0)), "ITM or ATM put")
    vols = np.full((len(df), 3), np.nan)
    for row in df[df.reason == "accepted"].itertuples():
        args = (row.forward, row.strike, row.t, np.exp(-rate * row.t), row.side)
        vols[row.Index] = [implied_vol(p, *args) for p in (row.bid, row.mid, row.ask)]
    df[["bid_iv", "iv", "ask_iv"]] = vols
    reject(~np.isfinite(df[["bid_iv", "iv", "ask_iv"]]).all(axis=1), "unpriceable")
    best = df[df.reason == "accepted"].sort_values("spread", kind="stable")
    duplicate = best.duplicated(["expiry", "strike"])
    df.loc[best.index[duplicate], "reason"] = "duplicate"
    return df
