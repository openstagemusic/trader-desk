from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from desk.backtest.costs import FeeModel, FundingSchedule
from desk.backtest.sizing import size_position, stop_price, target_price
from desk.config import DEFAULT_ACCOUNT, DEFAULT_COSTS, AccountConfig, CostConfig

_UNSET = -1


@dataclass
class Signal:
    """A decision taken at the close of bar `ts`; execution starts next bar."""

    ts: pd.Timestamp
    direction: int  # +1 long, -1 short
    stop_frac: float
    rr: float = 2.0
    entry_mode: str = "market"  # market | limit
    limit_offset: float = 0.0  # distance from close, e.g. 0.0035 = 0.35%
    expiry_bars: int = 6  # limit order lifetime
    max_bars: int = 48  # time barrier
    tag: str = ""
    prob: float | None = None

    def __post_init__(self) -> None:
        if self.direction not in (1, -1):
            raise ValueError("direction must be +1 or -1")
        if self.entry_mode not in ("market", "limit"):
            raise ValueError("entry_mode must be 'market' or 'limit'")
        if self.stop_frac <= 0:
            raise ValueError("stop_frac must be positive")
        if self.entry_mode == "limit" and self.limit_offset <= 0:
            raise ValueError("limit orders need a positive limit_offset")


@dataclass
class Trade:
    signal_ts: pd.Timestamp
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    direction: int
    entry_mode: str
    entry_px: float
    exit_px: float
    stop_px: float
    target_px: float
    leverage: int
    notional: float
    size: float
    risk_usd: float
    gross: float
    fees: float
    funding: float
    net: float
    r_multiple: float
    return_on_margin: float
    bars_held: int
    exit_reason: str
    mfe_r: float
    mae_r: float
    tag: str
    prob: float | None


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    metrics: dict
    limit_signals: int = 0
    limit_filled: int = 0
    unfilled: int = 0
    skipped: int = 0

    @property
    def fill_rate(self) -> float:
        return self.limit_filled / self.limit_signals if self.limit_signals else 0.0


@dataclass
class _Pending:
    signal: Signal
    signal_idx: int
    start_idx: int
    limit_px: float | None


@dataclass
class _Position:
    signal: Signal
    entry_idx: int
    entry_ts: int
    entry_px: float
    stop_px: float
    target_px: float
    leverage: int
    notional: float
    size: float
    risk_usd: float
    entry_mode: str
    entry_fee: float
    max_high: float
    min_low: float


class Backtester:
    def __init__(
        self,
        bars: pd.DataFrame,
        funding: pd.Series | None = None,
        account: AccountConfig = DEFAULT_ACCOUNT,
        costs: CostConfig = DEFAULT_COSTS,
        start_equity: float | None = None,
    ) -> None:
        required = {"open", "high", "low", "close"}
        if not required.issubset(bars.columns):
            raise ValueError(f"bars missing columns: {required - set(bars.columns)}")
        self.bars = bars.sort_index()
        self.account = account
        self.costs = costs
        self.fees = FeeModel(costs)
        self.funding = FundingSchedule.from_series(funding)
        self.start_equity = float(start_equity if start_equity is not None else account.start_equity)

        self._open = self.bars["open"].to_numpy("float64")
        self._high = self.bars["high"].to_numpy("float64")
        self._low = self.bars["low"].to_numpy("float64")
        self._close = self.bars["close"].to_numpy("float64")
        self._index = self.bars.index
        self._ts_ns = self._index.to_numpy(dtype="datetime64[ns]").astype("int64")
        self._n = len(self.bars)
        self._blocked = False

    # ------------------------------------------------------------------ run
    def run(self, signals: list[Signal]) -> BacktestResult:
        if self._n < 3:
            raise ValueError("need at least 3 bars")

        positions = {ts: i for i, ts in enumerate(self._index)}
        by_idx: dict[int, Signal] = {}
        for sig in sorted(signals, key=lambda s: s.ts):
            idx = positions.get(sig.ts)
            if idx is None or idx >= self._n - 1:
                continue
            by_idx.setdefault(idx, sig)

        trades: list[Trade] = []
        equity = self.start_equity
        equity_ts: list[pd.Timestamp] = [self._index[0]]
        equity_vals: list[float] = [equity]
        pending: _Pending | None = None
        pos: _Position | None = None
        limit_signals = limit_filled = unfilled = skipped = 0

        for i in range(self._n):
            # 1) manage an open position
            if pos is not None:
                reason = self._exit(pos, i, allow_open_gap=True)
                if reason is not None:
                    trade = self._close_trade(pos, reason, i, equity)
                    equity += trade.net
                    trades.append(trade)
                    equity_ts.append(self._index[i])
                    equity_vals.append(equity)
                    pos = None

            # 2) try to fill a pending order
            if pos is None and pending is not None:
                filled = self._try_fill(pending, i)
                if filled is not None:
                    pos = filled
                    if pending.signal.entry_mode == "limit":
                        limit_filled += 1
                    pending = None
                    reason = self._exit(pos, i, allow_open_gap=(pos.entry_mode == "market"))
                    if reason is not None:
                        trade = self._close_trade(pos, reason, i, equity)
                        equity += trade.net
                        trades.append(trade)
                        equity_ts.append(self._index[i])
                        equity_vals.append(equity)
                        pos = None
                elif self._blocked:
                    pending = None
                    skipped += 1
                elif i - pending.start_idx >= pending.signal.expiry_bars - 1:
                    if pending.signal.entry_mode == "limit":
                        unfilled += 1
                    pending = None

            # 3) queue a new signal (decision at this bar's close)
            if pos is None and pending is None and i in by_idx:
                sig = by_idx[i]
                if sig.entry_mode == "limit":
                    limit_signals += 1
                    limit_px = self._close[i] * (1 - sig.direction * sig.limit_offset)
                else:
                    limit_px = None
                pending = _Pending(sig, i, i + 1, limit_px)

        # 4) close whatever is still open at the last bar
        if pos is not None:
            trade = self._close_trade(pos, ("eod", self._close[-1]), self._n - 1, equity)
            equity += trade.net
            trades.append(trade)
            equity_ts.append(self._index[-1])
            equity_vals.append(equity)
        if pending is not None and pending.signal.entry_mode == "limit":
            unfilled += 1

        trades_df = pd.DataFrame([t.__dict__ for t in trades])
        equity_series = pd.Series(equity_vals, index=pd.DatetimeIndex(equity_ts), name="equity")
        metrics = _metrics(trades_df, self.start_equity, equity, limit_signals, limit_filled, unfilled, skipped)
        return BacktestResult(
            trades=trades_df,
            equity=equity_series,
            metrics=metrics,
            limit_signals=limit_signals,
            limit_filled=limit_filled,
            unfilled=unfilled,
            skipped=skipped,
        )

    # ------------------------------------------------------------- execution
    def _try_fill(self, pending: _Pending, i: int) -> _Position | None:
        sig = pending.signal
        op = self._open[i]
        slip = self.fees.slippage
        self._blocked = False

        if sig.entry_mode == "market":
            entry_px = op * (1 + sig.direction * slip)
        else:
            limit_px = pending.limit_px
            assert limit_px is not None
            if sig.direction == 1:
                if self._low[i] > limit_px - 1e-9:
                    return None
                entry_px = min(op, limit_px)
            else:
                if self._high[i] < limit_px + 1e-9:
                    return None
                entry_px = max(op, limit_px)

        sizing = size_position(
            price=entry_px,
            stop_frac=sig.stop_frac,
            margin_usd=self.account.margin_usd,
            risk_usd=self.account.risk_usd,
            min_leverage=self.account.min_leverage,
            max_leverage=self.account.max_leverage,
        )
        if not sizing.feasible:
            self._blocked = True
            return None

        rate = self.fees.entry_rate(sig.entry_mode)
        return _Position(
            signal=sig,
            entry_idx=i,
            entry_ts=int(self._ts_ns[i]),
            entry_px=entry_px,
            stop_px=stop_price(entry_px, sig.direction, sig.stop_frac),
            target_px=target_price(entry_px, sig.direction, sig.stop_frac, sig.rr),
            leverage=sizing.leverage,
            notional=sizing.notional,
            size=sizing.size,
            risk_usd=sizing.risk_usd,
            entry_mode=sig.entry_mode,
            entry_fee=sizing.notional * rate,
            max_high=entry_px,
            min_low=entry_px,
        )

    def _exit(self, pos: _Position, i: int, allow_open_gap: bool) -> tuple[str, float] | None:
        high, low, op = self._high[i], self._low[i], self._open[i]
        pos.max_high = max(pos.max_high, high)
        pos.min_low = min(pos.min_low, low)
        d = pos.signal.direction

        if allow_open_gap:
            if d == 1 and op <= pos.stop_px:
                return ("stop_gap", op)
            if d == -1 and op >= pos.stop_px:
                return ("stop_gap", op)
            if d == 1 and op >= pos.target_px:
                return ("target_gap", op)
            if d == -1 and op <= pos.target_px:
                return ("target_gap", op)

        hit_stop = low <= pos.stop_px if d == 1 else high >= pos.stop_px
        hit_target = high >= pos.target_px if d == 1 else low <= pos.target_px
        # Conservative: when both barriers are inside the same bar, the stop wins.
        if hit_stop:
            return ("stop", pos.stop_px)
        if hit_target:
            return ("target", pos.target_px)
        if i - pos.entry_idx >= pos.signal.max_bars:
            return ("timeout", self._close[i])
        return None

    def _close_trade(
        self,
        pos: _Position,
        exit_info: tuple[str, float],
        i: int,
        equity_before: float,
    ) -> Trade:
        reason, raw_px = exit_info
        d = pos.signal.direction
        slip = self.fees.slippage
        op = self._open[i]

        if reason.startswith("stop"):
            px = (min(op, raw_px) if d == 1 else max(op, raw_px)) * (1 - d * slip)
        elif reason.startswith("target"):
            px = max(op, raw_px) if d == 1 else min(op, raw_px)
        else:  # timeout / eod
            px = raw_px * (1 - d * slip)

        exit_ts = int(self._ts_ns[i])
        exit_notional = pos.size * px
        exit_fee = exit_notional * self.fees.exit_rate
        funding_cost = (
            self.funding.cost(pos.entry_ts, exit_ts, d, pos.notional) if self.costs.funding else 0.0
        )
        gross = d * (px - pos.entry_px) * pos.size
        net = gross - pos.entry_fee - exit_fee - funding_cost

        denom = pos.entry_px * pos.signal.stop_frac
        if d == 1:
            mfe_r = (pos.max_high - pos.entry_px) / denom
            mae_r = (pos.min_low - pos.entry_px) / denom
        else:
            mfe_r = (pos.entry_px - pos.min_low) / denom
            mae_r = (pos.entry_px - pos.max_high) / denom

        return Trade(
            signal_ts=pos.signal.ts,
            entry_ts=self._index[pos.entry_idx],
            exit_ts=self._index[i],
            direction=d,
            entry_mode=pos.entry_mode,
            entry_px=pos.entry_px,
            exit_px=px,
            stop_px=pos.stop_px,
            target_px=pos.target_px,
            leverage=pos.leverage,
            notional=pos.notional,
            size=pos.size,
            risk_usd=pos.risk_usd,
            gross=gross,
            fees=pos.entry_fee + exit_fee,
            funding=funding_cost,
            net=net,
            r_multiple=net / pos.risk_usd if pos.risk_usd else 0.0,
            return_on_margin=net / self.account.margin_usd,
            bars_held=i - pos.entry_idx,
            exit_reason=reason,
            mfe_r=mfe_r,
            mae_r=mae_r,
            tag=pos.signal.tag,
            prob=pos.signal.prob,
        )


def _metrics(
    trades: pd.DataFrame,
    start_equity: float,
    end_equity: float,
    limit_signals: int,
    limit_filled: int,
    unfilled: int,
    skipped: int,
) -> dict:
    n = len(trades)
    base = {
        "trades": n,
        "start_equity": start_equity,
        "end_equity": end_equity,
        "total_net": end_equity - start_equity,
        "limit_signals": limit_signals,
        "limit_filled": limit_filled,
        "unfilled": unfilled,
        "skipped": skipped,
        "fill_rate": limit_filled / limit_signals if limit_signals else 0.0,
    }
    if n == 0:
        return base

    net = trades["net"].astype(float)
    wins = net > 0
    gross_profit = float(net[wins].sum())
    gross_loss = float(-net[~wins].sum())
    eq = start_equity + net.cumsum()
    curve = pd.concat([pd.Series([start_equity]), eq], ignore_index=True)
    peak = curve.cummax()
    dd = curve - peak
    dd_pct = dd / peak

    r = trades["r_multiple"].astype(float)
    returns = net / (eq.shift(1).fillna(start_equity).to_numpy())

    base.update(
        {
            "win_rate": float(wins.mean()),
            "avg_net": float(net.mean()),
            "median_net": float(net.median()),
            "expectancy_r": float(r.mean()),
            "avg_r": float(r.mean()),
            "std_r": float(r.std(ddof=1)) if n > 1 else 0.0,
            "sharpe_trade": float(r.mean() / r.std(ddof=1)) if n > 1 and r.std(ddof=1) > 0 else 0.0,
            "profit_factor": gross_profit / gross_loss if gross_loss > 0 else float("inf"),
            "max_drawdown_usd": float(dd.min()),
            "max_drawdown_pct": float(dd_pct.min()),
            "total_fees": float(trades["fees"].sum()),
            "total_funding": float(trades["funding"].sum()),
            "avg_leverage": float(trades["leverage"].mean()),
            "avg_bars": float(trades["bars_held"].mean()),
            "stop_rate": float((trades["exit_reason"].str.startswith("stop")).mean()),
            "target_rate": float((trades["exit_reason"].str.startswith("target")).mean()),
            "timeout_rate": float(trades["exit_reason"].isin(["timeout", "eod"]).mean()),
            "avg_mfe_r": float(trades["mfe_r"].mean()),
            "avg_mae_r": float(trades["mae_r"].mean()),
            "avg_return_on_margin": float(returns.mean()),
            "best_trade": float(net.max()),
            "worst_trade": float(net.min()),
        }
    )
    return base
