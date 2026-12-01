from __future__ import annotations

import time

import pandas as pd
import requests

INFO_URL = "https://api.hyperliquid.xyz/info"

_session = requests.Session()
_session.headers.update({"Content-Type": "application/json", "User-Agent": "desk/0.1"})

# Hyperliquid only serves the most recent 5000 candles per interval, so this
# module is used for live/recent validation, not for long backtests.
_INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}


def _info(payload: dict, retries: int = 5) -> list | dict:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = _session.post(INFO_URL, json=payload, timeout=20)
            if resp.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001 - network layer
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Hyperliquid request failed: {payload}") from last


def fetch_candles(
    coin: str,
    interval: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    """Recent candles from Hyperliquid, index = bar open time (UTC)."""
    if interval not in _INTERVAL_MS:
        raise ValueError(f"unsupported interval {interval}")
    step = _INTERVAL_MS[interval]

    rows: list[dict] = []
    cursor = start_ms
    while cursor < end_ms:
        batch = _info(
            {
                "type": "candleSnapshot",
                "req": {
                    "coin": coin,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": end_ms,
                },
            }
        )
        if not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1]["t"])
        cursor = last_open + step
        if len(batch) < 2:
            break
        time.sleep(0.1)

    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["t"].astype("int64"), unit="ms", utc=True)
    for src, dst in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"), ("v", "volume")):
        df[dst] = pd.to_numeric(df[src], errors="coerce")
    df = (
        df[["ts", "open", "high", "low", "close", "volume"]]
        .dropna()
        .drop_duplicates("ts")
        .sort_values("ts")
    )
    return df.set_index("ts")


def fetch_funding(coin: str, start_ms: int, end_ms: int) -> pd.Series:
    """Hourly funding history from Hyperliquid (paginated)."""
    out: list[dict] = []
    cursor = start_ms
    while cursor < end_ms:
        batch = _info(
            {
                "type": "fundingHistory",
                "coin": coin,
                "startTime": cursor,
                "endTime": end_ms,
            }
        )
        if not batch:
            break
        out.extend(batch)
        cursor = int(batch[-1]["time"]) + 1
        if len(batch) < 500:
            break
        time.sleep(0.1)

    if not out:
        return pd.Series(dtype="float64", name="funding")

    frame = pd.DataFrame(out)
    frame["ts"] = pd.to_datetime(frame["time"].astype("int64"), unit="ms", utc=True)
    frame["funding"] = pd.to_numeric(frame["fundingRate"], errors="coerce")
    frame = frame.dropna().drop_duplicates("ts").sort_values("ts")
    return frame.set_index("ts")["funding"].astype("float64")


def fetch_l2_book(coin: str = "BTC") -> dict:
    """Live order book snapshot (levels[0] = bids, levels[1] = asks)."""
    return _info({"type": "l2Book", "coin": coin})


def fetch_asset_ctx(coin: str = "BTC") -> dict:
    """Live context: mark price, funding, open interest, day volume."""
    meta, ctxs = _info({"type": "metaAndAssetCtxs"})
    universe = [u["name"] for u in meta["universe"]]
    idx = universe.index(coin)
    return {"coin": coin, "ctx": ctxs[idx], "universe": universe}
