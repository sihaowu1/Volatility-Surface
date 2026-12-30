import numpy as np
import pandas as pd
import pytest

from volsurface.analysis import analyze, grid_checks, parity_reference
from volsurface.data import demo
from volsurface.model import SVI, _iv_jacobian, _unpack, fit, holdout


@pytest.fixture(scope="module")
def result():
    return analyze(demo())


def test_recover_smile():
    model = SVI(0.02, 0.04, -0.4, 0, 0.15)
    k = np.linspace(-0.3, 0.3, 41)
    iv = np.sqrt(model.variance(k) / 0.5)
    quotes = pd.DataFrame(dict(k=k, t=0.5, iv=iv, bid_iv=iv - 0.001, ask_iv=iv + 0.001))
    np.testing.assert_allclose(fit(quotes).variance(k), model.variance(k), atol=1e-7)


def test_jacobian():
    params = np.array([0.025, 0.16, -0.6, 0.02, 0.21])
    k = np.linspace(-0.45, 0.45, 17)

    def vol(p):
        return np.sqrt(_unpack(p, 1).variance(k))

    h = 1e-6
    numerical = np.column_stack(
        [(vol(params + d) - vol(params - d)) / (2 * h) for d in h * np.eye(5)]
    )
    np.testing.assert_allclose(_iv_jacobian(params, k), numerical, atol=1e-8)


def test_holdout_is_independent(result):
    quotes = result.audit[result.audit.fitted.notna()]
    quotes = quotes[quotes.expiry == result.smiles.expiry.iloc[0]].sort_values("k").copy()
    test = holdout(quotes)
    assert test.index.is_unique and len(test) == len(quotes) - 2
    hidden = test.index[test.fold == 2]
    quotes.loc[hidden, "iv"] += 0.005
    assert test.k.min() > quotes.k.min() and test.k.max() < quotes.k.max()
    cols = ["svi", "linear"]
    pd.testing.assert_frame_equal(holdout(quotes).loc[hidden, cols], test.loc[hidden, cols])


def test_detect_inversion_and_mask_outside_overlap():
    rows = [
        dict(t=t, expiry=str(t), a=a, b=0, rho=0, m=0, sigma=0.1, left=-t, right=t)
        for t, a in [(0.1, 0.02), (0.2, 0.01)]
    ]
    grid = grid_checks(pd.DataFrame(rows), size=5)
    assert grid.calendar.count() == 3
    assert (grid.calendar.dropna() < 0).all()
    assert (grid.density == 1).all()


def test_butterfly_violation():
    assert SVI(0.001, 2, 0, 0, 0.01).density_factor(0.1) < 0


def test_parity_reference():
    chain = pd.DataFrame(
        dict(
            strike=[98, 98, 100, 100, 102, 102],
            side=["call", "put"] * 3,
            mid=[4, 2, 3, 3, 2, 4],
            reason="accepted",
            spread=0.01,
            t=1,
        )
    )
    assert parity_reference(chain, 0) == (100, 3)
    assert np.isnan(parity_reference(chain.iloc[:4], 0)[0])
    assert parity_reference(chain[chain.side == "put"], 0)[1] == 0


def test_surface_support_and_metrics(result):
    assert result.summary["expiries"] == 16
    assert result.summary["holdout_count"] > 50
    assert result.summary["svi_rmse"] < 0.6
    for smile in result.smiles.itertuples():
        grid = result.grid.query("expiry == @smile.expiry")
        assert grid.k.between(smile.left, smile.right).all()
    assert (result.grid.variance > 0).all()
    assert result.audit.reason.value_counts().sum() == len(result.audit)


def test_empty_and_sparse():
    with pytest.raises(ValueError, match="Missing"):
        analyze(pd.DataFrame())
    with pytest.raises(ValueError, match="No usable"):
        analyze(demo().head(6))
