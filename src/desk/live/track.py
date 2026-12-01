"""Live ledger: follows each signal through fill, stop, target and timeout.

It reuses the same backtest engine and cost model as the research, so the
tracked results stay comparable with the walk-forward statistics.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from desk.backtest.engine import Backtester, Signal
from desk.config import DEFAULT_COSTS, SYMBOL, AccountConfig
from desk.data import store
from desk.live.core import CORE, LIVE_DIR

LEDGER_PATH = LIVE_DIR / "ledger.json"
ACCOUNT = AccountConfig(margin_usd=50.0, risk_usd=10.0, max_leverage=25)


def load_ledger() -> dict:
    if LEDGER_PATH.exists():
        with open(LEDGER_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    return {"signal": None, "history": []}


def save_ledger(ledger: dict) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER_PATH, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=2)


def evaluate(signal: dict, bars: pd.DataFrame, funding: pd.Series) -> dict:
    """Replay one recorded signal with the real engine up to the last closed bar."""
    start = pd.Timestamp(signal["signal_ts"])
    if start not in bars.index:
        return {"state": "pending"}
    window = bars.loc[start:]
    if len(window) < 3:
        return {"state": "pending"}

    sig = Signal(
        ts=start,
        direction=int(signal["direction"]),
        stop_frac=CORE["stop"],
        rr=CORE["rr"],
        entry_mode="limit",
        limit_offset=CORE["limit_offset"],
        expiry_bars=4,
        max_bars=CORE["horizon"],
        tag="live",
        prob=signal.get("score"),
    )
    res = Backtester(window, funding=funding, account=ACCOUNT, costs=DEFAULT_COSTS).run([sig])

    if len(res.trades):
        trade = res.trades.iloc[-1].to_dict()
        if trade["exit_reason"] == "eod":
            mark = float(window["close"].iloc[-1])
            d = int(trade["direction"])
            unreal = d * (mark - float(trade["entry_px"])) * float(trade["size"])
            return {"state": "open", "trade": trade, "mark": mark, "unrealized": unreal}
        return {"state": "closed", "trade": trade}
    if res.unfilled:
        return {"state": "unfilled"}
    return {"state": "pending"}


def _money(value: float) -> str:
    return f"{value:+.2f}".replace(".", ",")


def _price(value: float) -> str:
    return f"{value:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")


def format_fill(trade: dict, score: float | None) -> str:
    side = "LONG" if int(trade["direction"]) == 1 else "SHORT"
    return (
        f"<b>RIEMPITO {side}</b> a {_price(float(trade['entry_px']))}\n"
        f"stop {_price(float(trade['stop_px']))} | target {_price(float(trade['target_px']))}\n"
        f"leva {int(trade['leverage'])}x | rischio {float(trade['risk_usd']):.2f}$"
        + (f" | score {score:.3f}" if score is not None else "")
    )


def format_close(trade: dict, history: list[dict]) -> str:
    side = "LONG" if int(trade["direction"]) == 1 else "SHORT"
    reason = str(trade["exit_reason"])
    label = {
        "target": "TARGET",
        "stop": "STOP",
        "stop_gap": "STOP (gap)",
        "target_gap": "TARGET (gap)",
        "timeout": "TIMEOUT 24h",
    }.get(reason, reason.upper())
    total = sum(float(t["net"]) for t in history)
    wins = sum(1 for t in history if float(t["net"]) > 0)
    return (
        f"<b>CHIUSO {side} — {label}</b> a {_price(float(trade['exit_px']))}\n"
        f"esito {_money(float(trade['net']))}$ ({float(trade['r_multiple']):+.2f}R)\n"
        f"cumulato {_money(total)}$ su {len(history)} trade ({wins} vinti)\n"
        f"<i>prezzi di riferimento Binance; esecuzione reale su Hyperliquid</i>"
    )


def format_unfilled(signal: dict) -> str:
    side = "LONG" if int(signal["direction"]) == 1 else "SHORT"
    return (
        f"Limite {side} {_price(float(signal['limit']))} non riempito in "
        f"{CORE['expiry_minutes']} minuti: ordine annullato, nessun trade."
    )


def summary(ledger: dict) -> str:
    hist = ledger.get("history", [])
    if not hist:
        return "nessun trade chiuso"
    total = sum(float(t["net"]) for t in hist)
    wins = sum(1 for t in hist if float(t["net"]) > 0)
    return f"{len(hist)} trade chiusi | netto {_money(total)}$ | vinti {wins} ({wins/len(hist):.0%})"
