from __future__ import annotations

import numpy as np
import pandas as pd

from desk.backtest.engine import Signal
from desk.features import add_features


def trend_pullback(
    df: pd.DataFrame,
    rr: float = 2.0,
    max_bars: int = 48,
    buffer_atr: float = 0.2,
    min_stop: float = 0.0015,
    max_stop: float = 0.012,
    tag: str = "trend_pullback",
) -> list[Signal]:
    """Enter in the 4h trend direction on a pullback to the 5m EMA20."""
    f = add_features(df)
    close = f["close"].to_numpy()
    low = f["low"].to_numpy()
    high = f["high"].to_numpy()
    ema20 = f["ema20"].to_numpy()
    rsi = f["rsi14"].to_numpy()
    atr = f["atr14"].to_numpy()
    atr_pct = f["atr_pct"].to_numpy()
    trend = f["trend_4h"].to_numpy()
    low5 = f["low"].rolling(5).min().to_numpy()
    high5 = f["high"].rolling(5).max().to_numpy()

    warmup = 60
    long_ok = (
        (trend == 1)
        & (low <= ema20)
        & (close > ema20)
        & (rsi >= 40)
        & (rsi <= 68)
        & (atr_pct > 0.0005)
        & (atr_pct < 0.008)
    )
    short_ok = (
        (trend == -1)
        & (high >= ema20)
        & (close < ema20)
        & (rsi >= 32)
        & (rsi <= 60)
        & (atr_pct > 0.0005)
        & (atr_pct < 0.008)
    )

    signals: list[Signal] = []
    for i in range(warmup, len(f)):
        if long_ok[i]:
            stop = low5[i] - buffer_atr * atr[i]
            raw = (close[i] - stop) / close[i]
            if raw <= max_stop:
                signals.append(
                    Signal(
                        ts=f.index[i],
                        direction=1,
                        stop_frac=float(np.clip(raw, min_stop, max_stop)),
                        rr=rr,
                        entry_mode="market",
                        max_bars=max_bars,
                        tag=tag,
                    )
                )
        elif short_ok[i]:
            stop = high5[i] + buffer_atr * atr[i]
            raw = (stop - close[i]) / close[i]
            if raw <= max_stop:
                signals.append(
                    Signal(
                        ts=f.index[i],
                        direction=-1,
                        stop_frac=float(np.clip(raw, min_stop, max_stop)),
                        rr=rr,
                        entry_mode="market",
                        max_bars=max_bars,
                        tag=tag,
                    )
                )
    return signals


def donchian_breakout(
    df: pd.DataFrame,
    lookback: int = 24,
    rr: float = 2.0,
    max_bars: int = 36,
    volume_factor: float = 1.15,
    min_stop: float = 0.003,
    max_stop: float = 0.01,
    limit_offset: float = 0.0,
    expiry_bars: int = 6,
    tag: str = "donchian",
) -> list[Signal]:
    """Breakout of the prior N-bar range, optionally entered on a retest limit."""
    f = add_features(df)
    close = f["close"].to_numpy()
    high = f["high"].to_numpy()
    low = f["low"].to_numpy()
    atr_pct = f["atr_pct"].to_numpy()
    volume = f["volume"].to_numpy()
    vol_sma = f["vol_sma20"].to_numpy()
    trend = f["trend_4h"].to_numpy()

    prior_high = f["high"].rolling(lookback).max().shift(1).to_numpy()
    prior_low = f["low"].rolling(lookback).min().shift(1).to_numpy()

    warmup = lookback + 30
    long_ok = (close > prior_high) & (volume > vol_sma * volume_factor) & (atr_pct < 0.01)
    short_ok = (close < prior_low) & (volume > vol_sma * volume_factor) & (atr_pct < 0.01)

    signals: list[Signal] = []
    for i in range(warmup, len(f)):
        if long_ok[i] and trend[i] >= 0:
            stop_frac = float(np.clip(0.5 * atr_pct[i], min_stop, max_stop))
            signals.append(
                Signal(
                    ts=f.index[i],
                    direction=1,
                    stop_frac=stop_frac,
                    rr=rr,
                    entry_mode="limit" if limit_offset > 0 else "market",
                    limit_offset=limit_offset,
                    expiry_bars=expiry_bars,
                    max_bars=max_bars,
                    tag=tag,
                )
            )
        elif short_ok[i] and trend[i] <= 0:
            stop_frac = float(np.clip(0.5 * atr_pct[i], min_stop, max_stop))
            signals.append(
                Signal(
                    ts=f.index[i],
                    direction=-1,
                    stop_frac=stop_frac,
                    rr=rr,
                    entry_mode="limit" if limit_offset > 0 else "market",
                    limit_offset=limit_offset,
                    expiry_bars=expiry_bars,
                    max_bars=max_bars,
                    tag=tag,
                )
            )
    return signals
