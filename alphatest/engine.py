"""Rule-based backtesting engine.

A strategy maps a price series to a target position series (0 = flat, 1 = long).
The engine applies positions with a one-bar delay to avoid look-ahead bias,
charges costs on every change of position, and reports standard metrics.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Result:
    equity: np.ndarray
    returns: np.ndarray
    positions: np.ndarray
    trades: int
    metrics: dict


def sma(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if n <= len(x):
        c = np.cumsum(np.insert(x, 0, 0.0))
        out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def rsi(x: np.ndarray, n: int = 14) -> np.ndarray:
    d = np.diff(x, prepend=x[0])
    gain, loss = np.clip(d, 0, None), np.clip(-d, 0, None)
    out = np.full(len(x), np.nan)
    ag, al = gain[1:n + 1].mean(), loss[1:n + 1].mean()
    for i in range(n, len(x)):
        if i > n:
            ag = (ag * (n - 1) + gain[i]) / n
            al = (al * (n - 1) + loss[i]) / n
        out[i] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return out


def sma_cross(prices: np.ndarray, fast: int = 20, slow: int = 50) -> np.ndarray:
    if fast >= slow:
        raise ValueError("fast window must be shorter than slow window")
    f, s = sma(prices, fast), sma(prices, slow)
    pos = np.where(f > s, 1.0, 0.0)
    pos[np.isnan(s)] = 0.0
    return pos


def rsi_reversion(prices: np.ndarray, n: int = 14, low: float = 30, high: float = 55) -> np.ndarray:
    r = rsi(prices, n)
    pos = np.zeros(len(prices))
    holding = 0.0
    for i, v in enumerate(r):
        if np.isnan(v):
            continue
        if v < low:
            holding = 1.0
        elif v > high:
            holding = 0.0
        pos[i] = holding
    return pos


def backtest(prices, positions, cost_bps: float = 5.0, periods_per_year: int = 252) -> Result:
    prices = np.asarray(prices, dtype=float)
    positions = np.asarray(positions, dtype=float)
    if len(prices) != len(positions):
        raise ValueError("prices and positions must have the same length")
    rets = np.zeros(len(prices))
    rets[1:] = prices[1:] / prices[:-1] - 1.0
    held = np.zeros(len(prices))
    held[1:] = positions[:-1]  # trade on the next bar
    turnover = np.abs(np.diff(held, prepend=0.0))
    strat = held * rets - turnover * cost_bps / 1e4
    equity = np.cumprod(1.0 + strat)
    return Result(equity, strat, held, int((turnover > 0).sum()),
                  metrics(equity, strat, periods_per_year))


def metrics(equity, rets, periods_per_year=252) -> dict:
    n = len(rets)
    total = float(equity[-1] - 1.0)
    years = max(n / periods_per_year, 1e-9)
    cagr = float(equity[-1] ** (1 / years) - 1.0)
    vol = float(rets.std(ddof=1) * np.sqrt(periods_per_year)) if n > 1 else 0.0
    sharpe = float(rets.mean() / rets.std(ddof=1) * np.sqrt(periods_per_year)) if vol > 0 else 0.0
    peak = np.maximum.accumulate(equity)
    max_dd = float(((equity - peak) / peak).min())
    return {"total_return": total, "cagr": cagr, "volatility": vol,
            "sharpe": sharpe, "max_drawdown": max_dd}
