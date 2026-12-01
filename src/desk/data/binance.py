from __future__ import annotations

import time

import pandas as pd
import requests

FAPI = "https://fapi.binance.com"
SPOT = "https://api.binance.com"

_INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

_session = requests.Session()
_session.headers.update({"User-Agent": "desk/0.1"})


def _get(path: str, params: dict, retries: int = 5, base: str = FAPI) -> list:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = _session.get(base + path, params=params, timeout=20)
            if resp.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001 - network layer
            last = exc
            time.sleep(1.5 * (attempt + 1))
    resp = _session.get(base + path, params=params, timeout=20)
    if resp.status_code != 200:
        raise RuntimeError(
            f"Binance request failed: {path} status={resp.status_code} body={(resp.text or '')[:200]!r} {params}"
        )
    raise RuntimeError(f"Binance request failed: {path} {params}") from last


def fetch_klines(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int | None = None,
    limit: int = 1500,
) -> pd.DataFrame:
    """Download USDT-M futures klines from Binance, paginated.

    Index is the bar open time in UTC. The last (possibly open) bar is kept:
    callers that need closed bars only must drop it themselves.
    """
    if interval not in _INTERVAL_MS:
        raise ValueError(f"unsupported interval {interval}")
    step = _INTERVAL_MS[interval]
    end_ms = end_ms or int(time.time() * 1000)

    rows: list[list] = []
    cursor = start_ms
    while cursor < end_ms:
        batch = _get(
            "/fapi/v1/klines",
            {
                "symbol": symbol,
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": limit,
            },
        )
        if not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        cursor = last_open + step
        if len(batch) < limit:
            break
        time.sleep(0.08)

    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = pd.DataFrame(
        rows,
        columns=[
            "ts",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )
    df = df[
        [
            "ts",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
        ]
    ].copy()
    df["ts"] = df["ts"].astype("int64")
    for col in (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trades",
        "taker_buy_base",
        "taker_buy_quote",
    ):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().drop_duplicates("ts").sort_values("ts")
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.set_index("ts")


def fetch_spot_klines(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int | None = None,
    limit: int = 1000,
) -> pd.DataFrame:
    """Spot klines from Binance (same layout as USDT-M futures klines)."""
    if interval not in _INTERVAL_MS:
        raise ValueError(f"unsupported interval {interval}")
    step = _INTERVAL_MS[interval]
    end_ms = end_ms or int(time.time() * 1000)

    rows: list[list] = []
    cursor = start_ms
    while cursor < end_ms:
        batch = _get(
            "/api/v3/klines",
            {
                "symbol": symbol,
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": limit,
            },
            base=SPOT,
        )
        if not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        cursor = last_open + step
        if len(batch) < limit:
            break
        time.sleep(0.08)

    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = pd.DataFrame(
        rows,
        columns=[
            "ts",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )
    df = df[
        [
            "ts",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
        ]
    ].copy()
    df["ts"] = df["ts"].astype("int64")
    for col in (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trades",
        "taker_buy_base",
        "taker_buy_quote",
    ):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).drop_duplicates("ts").sort_values("ts")
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.set_index("ts")


def fetch_funding(
    symbol: str,
    start_ms: int,
    end_ms: int | None = None,
) -> pd.Series:
    """Historical funding rates (8h cadence) as a Series indexed by UTC time."""
    end_ms = end_ms or int(time.time() * 1000)
    out: list[dict] = []
    cursor = start_ms
    while cursor < end_ms:
        batch = _get(
            "/fapi/v1/fundingRate",
            {
                "symbol": symbol,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            },
        )
        if not batch:
            break
        out.extend(batch)
        cursor = int(batch[-1]["fundingTime"]) + 1
        if len(batch) < 1000:
            break
        time.sleep(0.08)

    if not out:
        return pd.Series(dtype="float64", name="funding")

    frame = pd.DataFrame(out)
    frame["ts"] = pd.to_datetime(frame["fundingTime"].astype("int64"), unit="ms", utc=True)
    frame["funding"] = pd.to_numeric(frame["fundingRate"], errors="coerce")
    frame = frame.dropna().drop_duplicates("ts").sort_values("ts")
    return frame.set_index("ts")["funding"].astype("float64")
