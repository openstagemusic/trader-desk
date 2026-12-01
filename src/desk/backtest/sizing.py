from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sizing:
    leverage: int
    notional: float
    size: float
    risk_usd: float
    stop_frac: float
    feasible: bool
    reason: str = ""

    @property
    def margin(self) -> float:
        return self.notional / self.leverage if self.leverage else 0.0


def size_position(
    price: float,
    stop_frac: float,
    margin_usd: float = 100.0,
    risk_usd: float = 10.0,
    min_leverage: int = 1,
    max_leverage: int = 25,
) -> Sizing:
    """Fixed-margin, fixed-risk sizing.

    The max loss is the binding constraint: notional * stop_frac <= risk_usd.
    Leverage is therefore an OUTPUT of the stop distance, capped by the user's
    exchange limit. Example: stop 0.5%, margin 100$, risk 10$ -> 20x.
    """
    if price <= 0:
        raise ValueError("price must be positive")
    if stop_frac <= 0:
        raise ValueError("stop_frac must be positive")
    if not 0 < min_leverage <= max_leverage:
        raise ValueError("invalid leverage bounds")

    raw = risk_usd / (margin_usd * stop_frac)
    lev = int(min(raw, max_leverage))
    if lev < min_leverage:
        # Stop too wide for the risk budget at the minimum leverage.
        lev = min_leverage
        notional = margin_usd * lev
        return Sizing(
            leverage=lev,
            notional=notional,
            size=notional / price,
            risk_usd=notional * stop_frac,
            stop_frac=stop_frac,
            feasible=False,
            reason=f"stop {stop_frac:.2%} too wide for {risk_usd:.0f}$ risk at {min_leverage}x",
        )

    notional = margin_usd * lev
    return Sizing(
        leverage=lev,
        notional=notional,
        size=notional / price,
        risk_usd=notional * stop_frac,
        stop_frac=stop_frac,
        feasible=True,
    )


def stop_price(entry: float, direction: int, stop_frac: float) -> float:
    return entry * (1 - direction * stop_frac)


def target_price(entry: float, direction: int, stop_frac: float, rr: float) -> float:
    return entry * (1 + direction * stop_frac * rr)
