from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"

SYMBOL = "BTCUSDT"
HL_COIN = "BTC"

# Hyperliquid perp fee schedule (tier 0, no staking discount).
TAKER_FEE = 0.00045
MAKER_FEE = 0.00015


@dataclass(frozen=True)
class AccountConfig:
    """Francesco's sizing rules: fixed margin per trade, fixed max loss."""

    margin_usd: float = 50.0
    risk_usd: float = 10.0
    min_leverage: int = 1
    max_leverage: int = 25
    start_equity: float = 1_000.0

    def __post_init__(self) -> None:
        if self.margin_usd <= 0:
            raise ValueError("margin_usd must be positive")
        if self.risk_usd <= 0:
            raise ValueError("risk_usd must be positive")
        if not 0 < self.min_leverage <= self.max_leverage:
            raise ValueError("invalid leverage bounds")


@dataclass(frozen=True)
class CostConfig:
    taker: float = TAKER_FEE
    maker: float = MAKER_FEE
    slippage_bps: float = 1.0  # market orders, per side
    funding: bool = True


DEFAULT_ACCOUNT = AccountConfig()
DEFAULT_COSTS = CostConfig()
