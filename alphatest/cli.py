"""Command line entry: python -m alphatest.cli [--csv file] [--strategy sma|rsi]"""
import argparse

import numpy as np

from . import backtest, gbm, load_csv, rsi_reversion, sma_cross


def main(argv=None):
    ap = argparse.ArgumentParser(description="Backtest a simple rule on price data")
    ap.add_argument("--csv", help="CSV file with a 'close' column (default: synthetic data)")
    ap.add_argument("--strategy", choices=["sma", "rsi"], default="sma")
    ap.add_argument("--cost-bps", type=float, default=5.0)
    a = ap.parse_args(argv)

    prices = load_csv(a.csv) if a.csv else gbm()
    pos = sma_cross(prices) if a.strategy == "sma" else rsi_reversion(prices)
    res = backtest(prices, pos, cost_bps=a.cost_bps)
    bh = backtest(prices, np.ones(len(prices)), cost_bps=0.0)

    print(f"{'':16}{'strategy':>12}{'buy&hold':>12}")
    for k in res.metrics:
        print(f"{k:16}{res.metrics[k]:12.3f}{bh.metrics[k]:12.3f}")
    print(f"trades: {res.trades}")


if __name__ == "__main__":
    main()
