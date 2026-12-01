from __future__ import annotations

import pytest

from desk.backtest.sizing import size_position, stop_price, target_price


def test_leverage_is_derived_from_stop():
    s = size_position(price=60_000, stop_frac=0.005, margin_usd=100, risk_usd=10, max_leverage=25)
    assert s.leverage == 20
    assert s.notional == pytest.approx(2_000)
    assert s.risk_usd == pytest.approx(10)
    assert s.size == pytest.approx(2_000 / 60_000)


def test_tighter_stop_allows_more_leverage():
    s = size_position(price=60_000, stop_frac=0.004, margin_usd=100, risk_usd=10, max_leverage=25)
    assert s.leverage == 25
    assert s.risk_usd == pytest.approx(10)


def test_leverage_cap_reduces_risk():
    s = size_position(price=60_000, stop_frac=0.003, margin_usd=100, risk_usd=10, max_leverage=25)
    assert s.leverage == 25
    assert s.risk_usd == pytest.approx(7.5)


def test_wide_stop_lowers_leverage():
    s = size_position(price=60_000, stop_frac=0.01, margin_usd=100, risk_usd=10, max_leverage=25)
    assert s.leverage == 10
    assert s.risk_usd == pytest.approx(10)


def test_stop_too_wide_is_infeasible():
    s = size_position(price=60_000, stop_frac=0.15, margin_usd=100, risk_usd=10, max_leverage=25)
    assert not s.feasible
    assert s.leverage == 1
    assert s.risk_usd == pytest.approx(15)


def test_stop_and_target_prices():
    assert stop_price(100, 1, 0.01) == pytest.approx(99)
    assert stop_price(100, -1, 0.01) == pytest.approx(101)
    assert target_price(100, 1, 0.01, 2.0) == pytest.approx(102)
    assert target_price(100, -1, 0.01, 2.0) == pytest.approx(98)
