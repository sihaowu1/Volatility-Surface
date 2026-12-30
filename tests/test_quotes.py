from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from volsurface.data import COLUMNS, demo, expiry_close, fetch
from volsurface.pricing import implied_vol, price
from volsurface.quotes import clean


@pytest.mark.parametrize("side", ["call", "put"])
@pytest.mark.parametrize("years", [1 / 365, 0.5, 2])
def test_inversion(side, years):
    args = (100, 101, years, 0.98)
    mid = price(*args, 0.29, side)
    assert implied_vol(mid, *args, side) == pytest.approx(0.29)
    assert np.isnan(implied_vol(100, *args, side))
    assert np.isnan(implied_vol(0, *args, side))


def test_reference_and_parity():
    assert price(100, 100, 1, 1, 0.2, "call") == pytest.approx(7.965567455)
    args = (105, 97, 0.5, 0.99, 0.3)
    assert price(*args, "call") - price(*args, "put") == pytest.approx(0.99 * 8)


def test_clock():
    assert expiry_close(pd.Series(["2025-01-03", "2025-07-11"])).dt.hour.tolist() == [21, 20]


def test_filter_and_atm_tie():
    rows = [
        ("X", "2025-01-03T17:00Z", 100, "2025-01-03", side, 100, bid, ask)
        for side, bid, ask in [
            ("put", 0.2, 0.21),
            ("call", 0.2, 0.22),
            ("call", 0.2, 0.21),
            ("call", 0.2, 0.1),
            ("call", 0.01, 0.05),
            ("call", 110, 111),
            ("call", np.nan, 0.1),
        ]
    ]
    df = clean(pd.DataFrame(rows, columns=COLUMNS), rate=0, dividend=0)
    assert df.reason.tolist() == [
        "ITM or ATM put",
        "duplicate",
        "accepted",
        "empty or crossed",
        "wide spread",
        "unpriceable",
        "invalid contract",
    ]
    assert df.bid_iv[2] < df.iv[2] < df.ask_iv[2]


def test_snapshot():
    data = demo()
    pd.testing.assert_frame_equal(data, demo())
    data.loc[0, "ticker"] = "other"
    with pytest.raises(ValueError, match="one ticker"):
        clean(data)


def test_fetch_once_per_expiry(monkeypatch):
    import yfinance

    requests = []

    def chain(date):
        requests.append(date)
        side = pd.DataFrame(
            [
                dict(
                    strike=100,
                    bid=1,
                    ask=2,
                    impliedVolatility=0.2,
                    volume=2,
                    openInterest=4,
                    lastTradeDate=date,
                )
            ]
        )
        return SimpleNamespace(calls=side, puts=side)

    asset = SimpleNamespace(
        history=lambda **kwargs: pd.DataFrame({"Close": [100]}),
        options=["2027-01-01", "2027-01-08"],
        option_chain=chain,
    )
    monkeypatch.setattr(yfinance, "Ticker", lambda _: asset)
    assert len(fetch("XYZ")) == 4
    assert requests == asset.options
