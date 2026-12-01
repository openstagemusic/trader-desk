from __future__ import annotations

import pandas as pd

from desk.backtest.sizing import size_position
from desk.live.core import CORE, Decision, format_card, _is_slot


def _decision(leverage: int = 13) -> Decision:
    return Decision(
        ts=pd.Timestamp("2026-12-01 20:00", tz="UTC"),
        direction=1,
        score=0.441,
        threshold=0.323,
        excess=0.118,
        mid=60_500.0,
        limit=60_469.75,
        stop=59_562.7,
        target=62_283.8,
        leverage=leverage,
        notional=50.0 * leverage,
        size=650.0 / 60_469.75,
        risk_usd=9.75,
        expiry_ts=pd.Timestamp("2026-12-01 20:25", tz="UTC"),
        slot=True,
    )


def test_slot_grid_is_every_two_hours() -> None:
    assert _is_slot(pd.Timestamp("2026-12-01 20:00", tz="UTC"))
    assert not _is_slot(pd.Timestamp("2026-12-01 21:00", tz="UTC"))
    assert not _is_slot(pd.Timestamp("2026-12-01 20:05", tz="UTC"))


def test_core_sizing_is_thirteen_x_within_risk_budget() -> None:
    sizing = size_position(
        price=60_500.0,
        stop_frac=CORE["stop"],
        margin_usd=50.0,
        risk_usd=10.0,
        max_leverage=25,
    )
    assert sizing.leverage == 13
    assert abs(sizing.risk_usd - 9.75) < 1e-9
    assert sizing.risk_usd <= 10.0


def test_card_shows_every_level() -> None:
    card = format_card(_decision(), paper=False)
    assert "ENTRATA LIMITE" in card
    assert "stop:" in card
    assert "target:" in card
    assert "13x" in card
    assert "OPERATIVO" in card
    assert "LEVA OLTRE 15x" not in card


def test_card_warns_above_fifteen_x() -> None:
    card = format_card(_decision(leverage=20), paper=False)
    assert "LEVA OLTRE 15x" in card
