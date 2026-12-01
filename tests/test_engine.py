from __future__ import annotations

import pandas as pd
import pytest

from desk.backtest.engine import Backtester, Signal
from desk.config import AccountConfig, CostConfig


def make_bars(rows: list[tuple[float, float, float, float]], freq: str = "5min") -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(rows), freq=freq, tz="UTC")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 1.0
    return df


def flat(n: int, price: float = 100.0) -> list[tuple[float, float, float, float]]:
    return [(price, price * 1.001, price * 0.999, price) for _ in range(n)]


def run(rows, signals, funding=None, costs=None):
    bars = make_bars(rows)
    bt = Backtester(
        bars,
        funding=funding,
        account=AccountConfig(margin_usd=100, risk_usd=10, max_leverage=25),
        costs=costs or CostConfig(),
    )
    result = bt.run(signals)
    return bars, result


def test_market_long_hits_target():
    rows = flat(3) + [(100, 103, 99.8, 102.5)] + flat(3, 102.5)
    bars, res = run(rows, [Signal(ts=make_bars(rows).index[2], direction=1, stop_frac=0.01, rr=2.0)])
    trade = res.trades.iloc[0]
    assert trade["exit_reason"] == "target"
    assert trade["leverage"] == 10
    assert trade["net"] > 18
    assert res.metrics["trades"] == 1
    assert res.metrics["win_rate"] == 1.0


def test_stop_wins_when_both_barriers_hit_same_bar():
    rows = flat(3) + [(100, 105, 95, 100)] + flat(2)
    bars = make_bars(rows)
    _, res = run(rows, [Signal(ts=bars.index[2], direction=1, stop_frac=0.01, rr=2.0)])
    trade = res.trades.iloc[0]
    assert trade["exit_reason"] == "stop"
    assert trade["net"] < -9


def test_short_hits_target():
    rows = flat(3) + [(100, 100.2, 97, 97.5)] + flat(2, 97.5)
    bars = make_bars(rows)
    _, res = run(rows, [Signal(ts=bars.index[2], direction=-1, stop_frac=0.01, rr=2.0)])
    trade = res.trades.iloc[0]
    assert trade["exit_reason"] == "target"
    assert trade["net"] > 18


def test_limit_entry_fills_and_uses_entry_price():
    rows = [
        (100, 100.1, 99.9, 100),
        (100, 100.1, 99.9, 100),
        (100, 100.1, 98.8, 99.0),
        (99, 102, 98.9, 101.5),
        (101.5, 101.6, 101.4, 101.5),
    ]
    bars = make_bars(rows)
    sig = Signal(
        ts=bars.index[1],
        direction=1,
        stop_frac=0.01,
        rr=2.0,
        entry_mode="limit",
        limit_offset=0.01,
        expiry_bars=3,
    )
    _, res = run(rows, [sig])
    trade = res.trades.iloc[0]
    assert trade["entry_mode"] == "limit"
    assert trade["entry_px"] == pytest.approx(99.0)
    assert trade["exit_reason"] == "target"
    assert res.limit_filled == 1
    assert res.fill_rate == 1.0


def test_limit_not_filled_is_counted():
    rows = flat(8, 100)
    bars = make_bars(rows)
    sig = Signal(
        ts=bars.index[1],
        direction=1,
        stop_frac=0.01,
        rr=2.0,
        entry_mode="limit",
        limit_offset=0.01,
        expiry_bars=2,
    )
    _, res = run(rows, [sig])
    assert res.trades.empty
    assert res.unfilled == 1
    assert res.fill_rate == 0.0


def test_stop_gap_fills_at_open():
    rows = flat(2) + [(100, 100.5, 99.5, 100)] + [(98, 98.5, 97.5, 98)] + flat(2, 98)
    bars = make_bars(rows)
    _, res = run(rows, [Signal(ts=bars.index[1], direction=1, stop_frac=0.01, rr=2.0)])
    trade = res.trades.iloc[0]
    assert trade["exit_reason"] == "stop_gap"
    assert trade["exit_px"] < 98.1


def test_long_pays_positive_funding():
    rows = (
        flat(2)
        + [(100, 100.5, 99.5, 100), (100, 101, 99.9, 100.5), (100.5, 103, 100.4, 102.5)]
        + flat(2, 102.5)
    )
    bars = make_bars(rows)
    funding = pd.Series([0.001], index=pd.DatetimeIndex([bars.index[3]], tz="UTC"))
    sig = Signal(ts=bars.index[1], direction=1, stop_frac=0.01, rr=2.0)

    _, no_funding = run(rows, [sig], funding=None)
    _, with_funding = run(rows, [sig], funding=funding)
    assert no_funding.trades.iloc[0]["exit_reason"] == "target"
    diff = no_funding.trades.iloc[0]["net"] - with_funding.trades.iloc[0]["net"]
    assert diff == pytest.approx(1000 * 0.001, rel=1e-6)


def test_only_one_position_at_a_time():
    rows = (
        flat(2)
        + [(100, 100.2, 99.8, 100), (100, 100.3, 99.9, 100), (100, 100.4, 99.95, 100)]
        + [(100, 103, 99.9, 102.5)]
        + flat(2, 102.5)
    )
    bars = make_bars(rows)
    signals = [Signal(ts=bars.index[i], direction=1, stop_frac=0.01, rr=2.0) for i in (1, 2, 3)]
    _, res = run(rows, signals)
    assert len(res.trades) == 1
