from __future__ import annotations

import numpy as np
import pandas as pd

from desk.backtest.engine import Signal
from desk.features import add_features


def align_trend(
    df: pd.DataFrame,
    direction: int = -1,
    stop_frac: float = 0.0125,
    rr: float = 2.0,
    max_bars: int = 192,
    tag: str = "align",
) -> list[Signal]:
    """Trade in the direction confirmed by BOTH the 4h and 1h trend.

    The only edge that survived the drift-adjusted train/test gate: enter on the
    close of any bar where both higher timeframes agree, hold through the
    barriers or up to `max_bars` (192 bars of 5m = 16h).
    """
    if direction not in (1, -1):
        raise ValueError("direction must be +1 or -1")
    f = add_features(df)
    cond = (f["trend_4h"].to_numpy() == direction) & (f["trend_1h"].to_numpy() == direction)
    idx = np.flatnonzero(cond)
    return [
        Signal(
            ts=f.index[i],
            direction=direction,
            stop_frac=stop_frac,
            rr=rr,
            entry_mode="market",
            max_bars=max_bars,
            tag=tag,
        )
        for i in idx
    ]
