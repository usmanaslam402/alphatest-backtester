import numpy as np
import pytest

from alphatest import backtest, gbm, metrics, rsi, rsi_reversion, sma, sma_cross


def test_sma_matches_manual_average():
    x = np.arange(1.0, 11.0)
    out = sma(x, 3)
    assert np.isnan(out[:2]).all()
    assert out[2] == pytest.approx(2.0)
    assert out[-1] == pytest.approx(9.0)


def test_rsi_is_100_on_pure_uptrend():
    assert rsi(np.arange(1.0, 40.0))[-1] == pytest.approx(100.0)


def test_always_long_matches_buy_and_hold():
    p = gbm(500)
    res = backtest(p, np.ones(len(p)), cost_bps=0)
    assert res.equity[-1] == pytest.approx(p[-1] / p[0])


def test_positions_are_delayed_one_bar():
    p = np.array([100.0, 110.0, 99.0, 120.0])
    pos = np.array([0.0, 1.0, 0.0, 0.0])  # decide at bar 1, earn bar 2 return
    res = backtest(p, pos, cost_bps=0)
    assert res.equity[1] == pytest.approx(1.0)
    assert res.equity[2] == pytest.approx(99.0 / 110.0)
    assert res.equity[3] == pytest.approx(99.0 / 110.0)


def test_costs_reduce_final_equity():
    p = gbm(800)
    pos = sma_cross(p, 5, 20)
    free = backtest(p, pos, cost_bps=0)
    paid = backtest(p, pos, cost_bps=25)
    assert paid.equity[-1] < free.equity[-1]
    assert paid.trades == free.trades > 0


def test_drawdown_is_never_positive_and_flat_series_has_none():
    r = backtest(np.full(50, 100.0), np.ones(50), cost_bps=0)
    assert r.metrics["max_drawdown"] == 0.0
    p = gbm(600)
    assert backtest(p, sma_cross(p)).metrics["max_drawdown"] <= 0.0


def test_no_signal_before_slow_window_is_filled():
    p = gbm(200)
    assert (sma_cross(p, 10, 50)[:49] == 0).all()


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        sma_cross(gbm(100), 50, 20)
    with pytest.raises(ValueError):
        backtest([1, 2, 3], [1, 1])


def test_rsi_strategy_outputs_binary_positions():
    pos = rsi_reversion(gbm(1000, seed=3))
    assert set(np.unique(pos)) <= {0.0, 1.0}


def test_metrics_keys():
    r = np.array([0.01, -0.02, 0.015, 0.0])
    m = metrics(np.cumprod(1 + r), r)
    assert set(m) == {"total_return", "cagr", "volatility", "sharpe", "max_drawdown"}
