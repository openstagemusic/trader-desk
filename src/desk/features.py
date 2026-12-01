from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = (-delta).clip(lower=0.0)
    avg_up = up.ewm(alpha=1 / period, adjust=False).mean()
    avg_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_up / avg_down.replace(0.0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def session_vwap(df: pd.DataFrame) -> pd.Series:
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    day = df.index.floor("D")
    pv = (typical * df["volume"]).groupby(day).cumsum()
    vv = df["volume"].groupby(day).cumsum().replace(0.0, np.nan)
    return (pv / vv).ffill()


def trend_bias(
    df: pd.DataFrame,
    rule: str = "4h",
    fast: int = 50,
    slow: int = 200,
) -> pd.Series:
    """Direction of the last *completed* higher-timeframe bar (+1/-1)."""
    higher = df["close"].resample(rule).last().shift(1).dropna()
    if len(higher) < max(fast, slow) + 1:
        return pd.Series(0, index=df.index, dtype="int8")
    bias = np.where(ema(higher, fast) > ema(higher, slow), 1, -1).astype("int8")
    out = pd.Series(bias, index=higher.index)
    return out.reindex(df.index, method="ffill").fillna(0).astype("int8")


def add_orderflow(out: pd.DataFrame) -> pd.DataFrame:
    """Order-flow features from Binance taker buy/sell volume.

    `ofi` is the signed share of aggressive volume: +1 = all market buys,
    -1 = all market sells. It is the cleanest short-horizon information that
    is available historically (unlike open interest, capped to 30 days).
    """
    if "taker_buy_base" not in out.columns:
        return out
    vol = out["volume"].replace(0.0, np.nan)
    out["taker_ratio"] = out["taker_buy_base"] / vol
    out["ofi"] = 2.0 * out["taker_ratio"] - 1.0
    for span in (3, 12, 48):
        roll = out["ofi"].rolling(span)
        mean = roll.mean()
        std = roll.std().replace(0.0, np.nan)
        out[f"ofi_z{span}"] = (out["ofi"] - mean) / std
        out[f"ofi_m{span}"] = mean

    delta = 2.0 * out["taker_buy_base"] - out["volume"]
    out["cvd"] = delta.cumsum()
    cvd_roll = out["cvd"].rolling(288)
    out["cvd_z"] = (out["cvd"] - cvd_roll.mean()) / cvd_roll.std().replace(0.0, np.nan)

    vroll = out["volume"].rolling(20)
    out["vol_z"] = (out["volume"] - vroll.mean()) / vroll.std().replace(0.0, np.nan)
    out["trades_z"] = (out["trades"] - out["trades"].rolling(20).mean()) / out[
        "trades"
    ].rolling(20).std().replace(0.0, np.nan)
    return out


def add_liquidation_proxy(out: pd.DataFrame) -> pd.DataFrame:
    """Proxy for forced-liquidation cascades, reconstructed from price action.

    Historical liquidation prints are not on free APIs, so we flag bars with a
    large adverse move, abnormal volume and a long rejection wick: the classic
    signature of a stop/liquidation cascade that then reverts.
    """
    if "atr_pct" not in out.columns or "vol_z" not in out.columns:
        return out
    rng = (out["high"] - out["low"]).replace(0.0, np.nan)
    body_low = out[["open", "close"]].min(axis=1)
    body_high = out[["open", "close"]].max(axis=1)
    wick_dn = ((body_low - out["low"]) / rng).fillna(0.0)
    wick_up = ((out["high"] - body_high) / rng).fillna(0.0)
    ret = out["ret1"].fillna(0.0)
    atr = out["atr_pct"].replace(0.0, np.nan)
    volz = out["vol_z"].clip(lower=0.0).fillna(0.0)
    out["wick_dn"] = wick_dn
    out["wick_up"] = wick_up
    down_stress = np.clip(-ret / atr, 0.0, None).fillna(0.0)
    up_stress = np.clip(ret / atr, 0.0, None).fillna(0.0)
    out["liq_dn"] = down_stress * volz * (wick_dn > 0.35)
    out["liq_up"] = up_stress * volz * (wick_up > 0.35)
    return out


def add_basis(out: pd.DataFrame, spot: pd.DataFrame | None) -> pd.DataFrame:
    """Spot-perp basis: where the perp trades relative to spot, normalised.

    Extreme positive basis = crowded longs paying up; extreme negative = panic.
    """
    if spot is None or spot.empty or "close" not in spot.columns:
        return out
    s = spot["close"].reindex(out.index).ffill()
    out = out.copy()
    out["basis"] = out["close"] / s - 1.0
    for span in (12, 288):
        roll = out["basis"].rolling(span)
        out[f"basis_z{span}"] = (out["basis"] - roll.mean()) / roll.std().replace(0.0, np.nan)
    out["basis_chg"] = out["basis"] - out["basis"].shift(12)
    return out


def add_funding(out: pd.DataFrame, funding: pd.Series | None) -> pd.DataFrame:
    """Attach the current funding rate and its 30-day z-score (8h cadence)."""
    if funding is None or len(funding) == 0:
        return out
    fr = funding.sort_index()
    out = out.copy()
    out["funding_rate"] = fr.reindex(out.index, method="ffill")
    roll = fr.rolling(90)  # 90 funding points ~ 30 days
    z = (fr - roll.mean()) / roll.std().replace(0.0, np.nan)
    out["funding_z"] = z.reindex(out.index, method="ffill")
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    out["ema20"] = ema(close, 20)
    out["ema50"] = ema(close, 50)
    out["rsi14"] = rsi(close, 14)
    out["atr14"] = atr(out, 14)
    out["atr_pct"] = out["atr14"] / close
    out["vwap"] = session_vwap(out)
    out["vwap_dist_atr"] = (close - out["vwap"]) / out["atr14"].replace(0.0, np.nan)
    out["vol_sma20"] = out["volume"].rolling(20).mean()
    out["trend_4h"] = trend_bias(out, "4h", 50, 200)
    out["trend_1h"] = trend_bias(out, "1h", 20, 50)
    out["ret1"] = close.pct_change()
    out["ret3"] = close.pct_change(3)
    out = add_orderflow(out)
    out = add_liquidation_proxy(out)
    return out
