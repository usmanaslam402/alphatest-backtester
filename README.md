# alphatest

A small backtesting library for rule-based trading ideas. You write a function that turns a price series into positions, and alphatest runs it against history and reports return, volatility, Sharpe ratio and drawdown next to a buy-and-hold baseline.

Two strategies are included: a moving-average crossover and an RSI mean-reversion rule.

## Design choices

Positions are applied one bar after the signal, so a rule never trades on a price it could not have seen yet. Every change in position pays a transaction cost, set in basis points. Metrics use 252 periods per year by default.

The built-in demo data is a seeded geometric Brownian motion path. Results on it show that the code works, not that a strategy has an edge, since random walks have none to find. Use `--csv` with real prices for anything meaningful.

## Usage

```
pip install numpy pytest
python -m alphatest.cli --strategy sma
python -m alphatest.cli --csv prices.csv --strategy rsi --cost-bps 10
```

`prices.csv` needs a `close` column.

From Python:

```python
from alphatest import gbm, sma_cross, backtest

prices = gbm()
result = backtest(prices, sma_cross(prices, 20, 50), cost_bps=5)
print(result.metrics)
```

## Tests

```
pytest
```

## License

MIT
