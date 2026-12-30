"""Calibrate eligible smiles and report numerical checks on their observed support."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .model import SVI, fit, holdout
from .quotes import clean


@dataclass
class Analysis:
    audit: pd.DataFrame
    smiles: pd.DataFrame
    grid: pd.DataFrame
    validation: pd.DataFrame
    summary: dict


def parity_reference(chain: pd.DataFrame, rate: float) -> tuple[float, int]:
    """Independent carry diagnostic, never used to fit or select quotes."""
    eligible = chain[chain.reason.isin(["accepted", "ITM or ATM put"])]
    pairs = (
        eligible.sort_values("spread", kind="stable")
        .drop_duplicates(["strike", "side"])
        .pivot(index="strike", columns="side", values="mid")
        .reindex(columns=["call", "put"])
        .dropna()
    )
    difference = pairs.call - pairs.put
    nearest = difference.abs().nsmallest(5).index
    if len(nearest) < 3:
        return np.nan, len(nearest)
    forwards = nearest.to_numpy() + np.exp(rate * chain.t.iloc[0]) * difference.loc[nearest]
    return float(forwards.median()), len(nearest)


def grid_checks(smiles: pd.DataFrame, size: int = 121) -> pd.DataFrame:
    """Sample g(k) and changes in w(k) against the preceding fitted expiry."""
    frames = []
    previous = None
    for row in smiles.sort_values("t").itertuples():
        model = SVI(row.a, row.b, row.rho, row.m, row.sigma)
        k = np.linspace(row.left, row.right, size)
        w = model.variance(k)
        delta = np.full_like(k, np.nan)
        if previous is not None:
            prior, left, right = previous
            # Round-off in linspace can move an endpoint a few ulps past the boundary.
            inside = (k >= left - 1e-12) & (k <= right + 1e-12)
            delta[inside] = w[inside] - prior.variance(np.clip(k[inside], left, right))
        frames.append(
            pd.DataFrame(
                dict(
                    expiry=row.expiry,
                    t=row.t,
                    k=k,
                    iv=np.sqrt(w / row.t),
                    variance=w,
                    density=model.density_factor(k),
                    calendar=delta,
                )
            )
        )
        previous = model, row.left, row.right
    return pd.concat(frames, ignore_index=True)


def analyze(raw: pd.DataFrame, rate=0.04, dividend=0.01, max_spread=0.25) -> Analysis:
    audit = clean(raw, rate, dividend, max_spread)
    audit["fitted"] = np.nan
    accepted = audit[audit.reason == "accepted"]
    rows, tests, skipped = [], [], {}
    for expiry, group in accepted.groupby("expiry"):
        quotes = group.sort_values("k")
        left, right = quotes.k.iloc[[0, -1]]
        if len(quotes) < 12 or not left < 0 < right:
            skipped[expiry] = "need 12 strikes spanning the forward"
            continue
        try:
            test = holdout(quotes)
            model = fit(quotes)
        except RuntimeError as error:
            skipped[expiry] = str(error)
            continue
        t = quotes.t.iloc[0]
        reference, pairs = parity_reference(audit[audit.expiry == expiry], rate)
        fitted = np.sqrt(model.variance(quotes.k) / t)
        audit.loc[quotes.index, "fitted"] = fitted
        rows.append(
            dict(
                expiry=expiry,
                t=t,
                left=left,
                right=right,
                count=len(quotes),
                svi_rmse=float(100 * np.sqrt(np.mean((test.svi - test.iv) ** 2))),
                linear_rmse=float(100 * np.sqrt(np.mean((test.linear - test.iv) ** 2))),
                forward=quotes.forward.iloc[0],
                parity_forward=reference,
                parity_pairs=pairs,
                atm=np.sqrt(model.variance(0) / t),
                **asdict(model),
            )
        )
        tests.append(test)
    if not rows:
        raise ValueError("No usable expiries. Need 12 liquid OTM strikes spanning the forward.")
    validation = pd.concat(tests, ignore_index=True)
    smiles = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    grid = grid_checks(smiles)
    used = audit.dropna(subset=["fitted"])
    summary = dict(
        ticker=str(raw.ticker.iloc[0]),
        spot=float(raw.spot.iloc[0]),
        asof=pd.Timestamp(raw["asof"].iloc[0]).isoformat(),
        rate=rate,
        dividend=dividend,
        max_spread=max_spread,
        input_rows=len(raw),
        reasons=audit.reason.value_counts().to_dict(),
        skipped=skipped,
        fitted_quotes=len(used),
        expiries=len(smiles),
        holdout_count=len(validation),
        in_spread=float(used.fitted.between(used.bid_iv, used.ask_iv).mean()),
        butterfly_fails=int((grid.density < -1e-9).sum()),
        butterfly_checks=len(grid),
        calendar_fails=int((grid.calendar < -1e-9).sum()),
        calendar_checks=int(grid.calendar.count()),
    )
    for name in ("svi", "linear"):
        errors = (validation[name] - validation.iv) * 100
        summary[f"{name}_rmse"] = float(np.sqrt(np.mean(errors**2)))
        summary[f"{name}_mae"] = float(errors.abs().mean())
    return Analysis(audit, smiles, grid, validation, summary)
