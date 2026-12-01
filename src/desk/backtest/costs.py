from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from desk.config import CostConfig


@dataclass
class FundingSchedule:
    """Funding accrual helper. Long pays a positive rate, short receives it."""

    times_ns: np.ndarray
    rates: np.ndarray

    @classmethod
    def from_series(cls, series: pd.Series | None) -> "FundingSchedule":
        if series is None or series.empty:
            return cls(times_ns=np.array([], dtype="int64"), rates=np.array([], dtype="float64"))
        ordered = series.sort_index()
        times = ordered.index.to_numpy(dtype="datetime64[ns]").astype("int64")
        return cls(times_ns=times, rates=ordered.to_numpy("float64"))

    def cost(self, entry_ns: int, exit_ns: int, direction: int, notional: float) -> float:
        if self.times_ns.size == 0 or notional <= 0:
            return 0.0
        lo = np.searchsorted(self.times_ns, entry_ns, side="right")
        hi = np.searchsorted(self.times_ns, exit_ns, side="right")
        if hi <= lo:
            return 0.0
        return float(direction * notional * self.rates[lo:hi].sum())


def fee(notional: float, rate: float) -> float:
    return abs(notional) * rate


@dataclass(frozen=True)
class FeeModel:
    costs: CostConfig

    def entry_rate(self, mode: str) -> float:
        return self.costs.taker if mode == "market" else self.costs.maker

    @property
    def exit_rate(self) -> float:
        return self.costs.taker

    @property
    def slippage(self) -> float:
        return self.costs.slippage_bps / 10_000.0
