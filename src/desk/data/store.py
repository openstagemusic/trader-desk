from __future__ import annotations

from pathlib import Path

import pandas as pd

from desk.config import DATA_DIR


def _path(kind: str, source: str, symbol: str, interval: str) -> Path:
    folder = DATA_DIR / kind / source
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{symbol}_{interval}.parquet"


def save_bars(df: pd.DataFrame, source: str, symbol: str, interval: str) -> Path:
    path = _path("bars", source, symbol, interval)
    df.to_parquet(path, engine="pyarrow")
    return path


def load_bars(source: str, symbol: str, interval: str) -> pd.DataFrame:
    path = _path("bars", source, symbol, interval)
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; run: desk download --source {source} --interval {interval}"
        )
    return pd.read_parquet(path)


def save_funding(series: pd.Series, source: str, symbol: str) -> Path:
    path = _path("funding", source, symbol, "8h")
    series.to_frame("funding").to_parquet(path, engine="pyarrow")
    return path


def load_funding(source: str, symbol: str) -> pd.Series:
    path = _path("funding", source, symbol, "8h")
    if not path.exists():
        return pd.Series(dtype="float64", name="funding")
    return pd.read_parquet(path)["funding"]
