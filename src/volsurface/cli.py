"""Command line entry point."""

import argparse
from pathlib import Path

import pandas as pd

from .analysis import analyze
from .data import demo, fetch
from .report import export


def main(argv=None):
    parser = argparse.ArgumentParser(description="Calibrate and audit a volatility surface")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ticker", help="Download US equity options using yfinance")
    source.add_argument(
        "--csv", type=Path, help="Replay an existing snapshot (default: synthetic demo)"
    )
    parser.add_argument("--out", type=Path, default=Path("reports/latest"))
    parser.add_argument("--rate", type=float, default=0.04, help="Continuous rate, decimal")
    parser.add_argument("--dividend", type=float, default=0.01, help="Continuous yield, decimal")
    parser.add_argument("--max-spread", type=float, default=0.25, help="Max bid-ask spread / mid")
    args = parser.parse_args(argv)
    if args.ticker:
        try:
            raw = fetch(args.ticker)
        except Exception as error:
            parser.error(
                f"Could not fetch {args.ticker}: {error}. Try offline mode without --ticker."
            )
        source_name = "Yahoo Finance"
    else:
        try:
            raw = pd.read_csv(args.csv, float_precision="round_trip") if args.csv else demo()
        except (OSError, ValueError) as error:
            parser.error(str(error))
        source_name = "CSV replay" if args.csv else "Synthetic demo"
    try:
        result = analyze(raw, args.rate, args.dividend, args.max_spread)
        result.summary["source"] = source_name
        export(args.out, raw, result)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    s = result.summary
    print(f"{s['ticker']} | {s['fitted_quotes']} quotes | {s['expiries']} expiries")
    print(f"Held-out RMSE (vol points): SVI {s['svi_rmse']:.3f} | linear {s['linear_rmse']:.3f}")
    print(f"Grid failures: {s['butterfly_fails']} butterfly | {s['calendar_fails']} calendar")
    print((args.out / "index.html").resolve().as_uri())


if __name__ == "__main__":
    main()
