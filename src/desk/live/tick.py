"""Stateless single tick for scheduled runners (GitHub Actions).

One invocation = one cycle:
  * rebuild features from live Binance APIs (no local history)
  * follow any open signal through fill / stop / target / timeout
  * emit a new card on a 2h slot bar if flat
  * persist everything in `state/ledger.json`; send Telegram if configured

All effects (state + messages) are derivable again next run, so a missed run
only delays announcements; it never corrupts the ledger.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from desk import notify
from desk.live import track
from desk.live.core import (
    CORE,
    _is_slot,
    decision_from_frame,
    fetch_live_frame,
    format_card,
)

DEFAULT_MODEL = Path("model.json")


def load_model(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _mid() -> float | None:
    try:
        from desk.data import hyperliquid

        book = hyperliquid.fetch_l2_book("BTC")
        return (float(book["levels"][0][0]["px"]) + float(book["levels"][1][0]["px"])) / 2.0
    except Exception:  # noqa: BLE001 - fall back to Binance close
        return None


def _send(text: str, sender=notify.send) -> None:
    print(text.replace("<b>", "").replace("</b>", "").replace("<i>", "").replace("</i>", ""))
    if notify.configured():
        try:
            sender(text)
        except Exception as exc:  # noqa: BLE001 - never lose state on delivery errors
            print(f"invio Telegram fallito: {exc}")


def tick(
    model_path: Path = DEFAULT_MODEL,
    ledger_path: Path = Path("state/ledger.json"),
    paper: bool = False,
    days: int = 45,
    sender=notify.send,
) -> dict:
    model = load_model(Path(model_path))
    f, funding = fetch_live_frame(days=days)

    ledger_path = Path(ledger_path)
    if ledger_path.exists():
        with open(ledger_path, encoding="utf-8") as fh:
            ledger = json.load(fh)
    else:
        ledger = {"signal": None, "history": []}
    ledger.setdefault("history", [])

    events: list[str] = []

    def emit(text: str) -> None:
        events.append(text)
        _send(text, sender=sender)

    # --- follow an open signal
    sig = ledger.get("signal")
    if sig:
        ev = track.evaluate(sig, f, funding)
        if ev["state"] == "closed":
            trade = ev["trade"]
            ledger["history"].append(trade)
            emit(track.format_close(trade, ledger["history"]))
            ledger["signal"] = None
        elif ev["state"] == "unfilled":
            emit(track.format_unfilled(sig))
            ledger["signal"] = None
        elif ev["state"] == "open" and not sig.get("fill_announced"):
            emit(track.format_fill(ev["trade"], sig.get("score")))
            sig["fill_announced"] = True
            sig["entry_px"] = float(ev["trade"]["entry_px"])

    # --- new signal on a 2h slot bar, only if flat
    last_ts = f.index[-1]
    last_bar = ledger.get("last_bar_ts")
    new_bar = last_bar != last_ts.isoformat()
    if ledger.get("signal") is None and _is_slot(last_ts) and new_bar:
        px = _mid()
        dec = decision_from_frame(f, model, mid=px if px is not None else float(f["close"].iloc[-1]))
        if dec is not None:
            emit(format_card(dec, paper=paper))
            ledger["signal"] = {
                "signal_ts": dec.ts.isoformat(),
                "direction": dec.direction,
                "limit": dec.limit,
                "stop": dec.stop,
                "target": dec.target,
                "score": dec.score,
                "fill_announced": False,
            }

    ledger["last_bar_ts"] = last_ts.isoformat()

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=2)

    return ledger
