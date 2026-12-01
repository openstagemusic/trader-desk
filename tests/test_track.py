from __future__ import annotations

import numpy as np
import pandas as pd

from desk.live import track


def _bars() -> pd.DataFrame:
    idx = pd.date_range("2026-12-01 00:00", periods=40, freq="5min", tz="UTC")
    close = 60_000 + np.arange(40) * 5.0
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 20,
            "low": close - 20,
            "close": close,
            "volume": 10.0,
        },
        index=idx,
    )


def test_unknown_signal_bar_stays_pending() -> None:
    sig = {"signal_ts": "2026-11-01 00:00:00+00:00", "direction": 1}
    assert track.evaluate(sig, _bars(), pd.Series(dtype="float64"))["state"] == "pending"


def test_limit_entry_fills_on_pullback() -> None:
    bars = _bars().copy()
    # Force a deep pullback two bars after the signal.
    bars.iloc[2, bars.columns.get_loc("low")] = 59_000
    bars.iloc[2, bars.columns.get_loc("open")] = 59_900
    sig = {
        "signal_ts": bars.index[0].isoformat(),
        "direction": 1,
        "limit": 59_970.0,
        "score": 0.5,
    }
    ev = track.evaluate(sig, bars, pd.Series(dtype="float64"))
    assert ev["state"] in {"open", "closed"}
    assert ev["trade"]["entry_px"] <= 59_970.0


def test_close_message_totals_history() -> None:
    hist = [{"net": 19.5}, {"net": -10.15}]
    trade = {
        "direction": -1,
        "exit_reason": "target",
        "exit_px": 58_000.0,
        "net": 19.5,
        "r_multiple": 2.0,
    }
    text = track.format_close(trade, hist)
    assert "TARGET" in text
    assert "+9,35" in text
    assert "2 trade" in text
