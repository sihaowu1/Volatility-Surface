# Volatility Surface Lab

**Does fitting a smooth volatility smile improve interpolation at unseen strikes?** This Python project takes a chain of bid and ask quotes, solves for implied volatility, and compares a five-parameter SVI smile with linear interpolation on identical held-out strikes.

Run the [walkthrough notebook](volatility_surface.ipynb) or generate an interactive, self-contained HTML report. The default experiment uses a fixed seed and needs no market data connection.

```sh
uv run --locked volsurface
```

Open `reports/latest/index.html`. Select an expiry on the surface, heatmap or term structure to inspect the underlying quotes and fitted smile. Expand the table at the bottom to compare models and forward prices by expiry.

![Synthetic demo showing the fitted surface, quote-level smile, term structure and error diagnostics](docs/report.png)

## Results

Five-fold cross-validation holds out every interior strike exactly once. Errors are pooled across held-out contracts in **volatility points**. An error from 20% to 21% is one point. Lower RMSE is better.

| Snapshot | Fitted quotes | Expiries | Held out | SVI RMSE | Linear RMSE | Expiries won by SVI |
|---|---:|---:|---:|---:|---:|---:|
| Seeded synthetic | 494 | 16 | 462 | **0.219** | 0.236 | 12 / 16 |
| AAPL, Dec 30, 2026 | 556 | 17 | 522 | 0.570 | **0.307** | 1 / 17 |

SVI improved on the baseline in the smooth, noisy simulation. In the AAPL snapshot, linear interpolation reproduced local quote variation more accurately at 16 of 17 expiries. SVI had its highest RMSE at the longest expiry, where the assumed carry forward was USD 366.02 and the matched call–put estimate was USD 373.74. That gap warrants checking rates, dividends and early exercise before interpreting the smile. It does not establish the cause of the error.

The AAPL run used 2,835 contracts retrieved through [yfinance](https://github.com/ranaroussi/yfinance) at 23:40 UTC with the same constant 4% rate and 1% dividend yield as the simulation. These are illustrative assumptions. Only aggregate findings are included here. Live results will change. This experiment measures cross-sectional interpolation on one snapshot at a time. It cannot establish forecasting performance.

## Run an experiment

Install [uv](https://docs.astral.sh/uv/) and run from the repository root. The project pins Python 3.13 and includes a lockfile. The first run installs dependencies.

```sh
# Fetch a fresh US equity chain
uv run --locked volsurface --ticker AAPL --out reports/aapl

# Replay the same quotes under different assumptions
uv run --locked volsurface --csv reports/aapl/snapshot.csv --rate 0.035 --dividend 0.005 --max-spread 0.20 --out reports/scenario

# Explore the equations, plots and model comparison in Jupyter
uv run --locked --group notebook jupyter lab volatility_surface.ipynb
```

Use a distinct output directory for each experiment. Repeating a run in the same directory replaces its outputs. Changing the carry or spread filter can change the set of strikes under evaluation. Compare matching contracts when studying sensitivity.

### Input and outputs

A CSV contains one ticker, one positive spot and one timezone-aware timestamp. Use ISO dates, lowercase option sides and premiums per share. Each fitted expiry needs at least 12 distinct eligible strikes spanning the forward.

```csv
ticker,asof,spot,expiry,side,strike,bid,ask
DEMO,2025-01-03T21:00:00+00:00,100,2025-04-04,call,105,2.54,2.62
```

| Output | What to inspect |
|---|---|
| `index.html` | Linked charts and diagnostics, with all data and scripts embedded |
| `snapshot.csv` | Input quotes for offline replay |
| `audit.csv` | Filter decisions, forward, log-moneyness, bid/mid/ask IV and full-fit IV |
| `smiles.csv` | SVI parameters, observed support, ATM volatility, per-expiry RMSE and parity comparison |
| `grid.csv` | Total variance, IV, density factor and changes in total variance |
| `validation.csv` | Fold assignment, observed IV and both out-of-fold predictions |
| `summary.json` | Assumptions, rejection counts, skipped expiries, error metrics and grid failures |

## Method

1. **Audit quotes.** Use ACT/365 to an assumed 4 p.m. New York close. Reject invalid and expired contracts, nonpositive bids, crossed markets and relative spreads above 25% by default. Set $F=S e^{(r-q)T}$ and $k=\log(K/F)$. Select puts below the forward and calls at or above it. Resolve duplicate strikes by the tightest relative spread.
2. **Recover IV.** Invert discounted European Black prices separately at the bid, mid and ask with Brent's method. Reject premiums outside strict price bounds or beyond the 1,000% IV cap. Provider IV is retained only for reference.
3. **Fit raw SVI.** Fit total variance $w(k)=a+b[\rho(k-m)+\sqrt{(k-m)^2+\sigma^2}]$ independently per expiry. Optimize the positive minimum annual variance and annual slope for numerical conditioning. Use bounded nonlinear least squares, an analytic Jacobian and soft-L1 loss on IV residuals scaled by the IV half-spread with a 0.001 floor.
4. **Test interpolation.** Sort by strike and rotate every fifth interior observation through the test set. Both models always train on the two endpoints. The baseline interpolates IV linearly in $k$. Refit SVI on all eligible strikes for display. The share inside bid–ask measures this full-sample fit.
5. **Check the grid.** At 121 locations per fitted expiry, flag a negative density factor or decreasing total variance versus the preceding expiry at common $k$, using a tolerance of $10^{-9}$. See [Gatheral and Jacquier, equation 2.1](https://arxiv.org/abs/1204.0646). These checks sample the observed support. Independent fits have no global arbitrage guarantee.
6. **Check carry independently.** For each expiry, take the median of $K+e^{rT}(C-P)$ across up to five matched mids with the smallest absolute call–put differences. Require at least three pairs. This [parity-based estimate](https://cdn.cboe.com/resources/vix/VIX_Methodology.pdf) only appears in diagnostics.

### Scope and limitations

- The generator uses a time-dependent quadratic smile, independent Gaussian IV noise and cent-rounded premiums. Its dates are fictional weekly offsets without holiday adjustments.
- [US equity options](https://www.theocc.com/clearance-and-settlement/clearing/equity-options-product-specifications) permit early exercise. European inversion and parity are approximations. The clock omits early closes and the model omits discrete dividends and rate curves.
- Live collection uses the latest unadjusted daily close and one retrieval timestamp across sequential chain requests. Quotes can be stale or asynchronous. A positive bid and tight spread cannot guarantee freshness.
- The mesh joins fitted slices for display. Only listed expiries are calibrated. The heatmap uses categorical rows, and the term chart uses actual time. Sparse wings and parameters near optimization bounds warrant caution.

## Development

```sh
uv sync --locked --group notebook
uv run --no-sync pytest -q
uv run --no-sync ruff check
uv run --no-sync ruff format --check
uv build
```

[CI](.github/workflows/checks.yml) runs offline tests, generates the demo, executes the notebook and uploads the report as a build artifact. The tests cover reference option prices, inversion, quote filtering, parameter recovery, numerical derivatives, held-out data isolation, deliberate arbitrage violations and CSV replay.
