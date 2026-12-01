"""Live decision core: refresh data, train the model, produce one decision."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from desk.backtest.sizing import size_position, stop_price, target_price
from desk.config import DATA_DIR, SYMBOL
from desk.data import binance, store
from desk.features import add_basis, add_features, add_funding
from desk.research.base_rates import barrier_times
from desk.research.ml import _fit_direction_models, _predict, feature_frame

MODEL_DIR = DATA_DIR / "models"
LIVE_DIR = DATA_DIR / "live"

# The only configuration that survived the walk-forward backtest:
# 5m bars, 1.5% stop, 2R target, 24h horizon, signals every 2h,
# limit entry 0.05% away from the market, valid 20 minutes.
CORE = {
    "interval": "5m",
    "stop": 0.015,
    "rr": 2.0,
    "horizon": 288,        # 24 hours
    "stride": 24,          # one decision every 2 hours
    "quantile": 0.95,      # top 5% of the model's training scores
    "limit_offset": 0.0005,
    "expiry_minutes": 20,
    "train_days": 400,     # ~13 months, matching the walk-forward window
    "train_stride": 6,
}

# Backtest statistics of the core configuration (walk-forward, out of sample).
BACKTEST = {
    "period": "2023-02 -> 2026-12",
    "trades": 602,
    "net_usd": 680.41,
    "avg_usd": 1.13,
    "win_rate": 0.447,
    "target_rate": 0.261,
    "stop_rate": 0.440,
    "timeout_rate": 0.299,
    "t_stat": 2.26,
    "max_drawdown_usd": -239.11,
    "fill_rate": 0.82,
}


def _model_path() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return MODEL_DIR / "core.json"


def refresh_market_data(buffer_days: int = 2) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load local history, fetch the recent gap from Binance, merge and save."""
    bars = store.load_bars("binance", SYMBOL, CORE["interval"])
    spot = store.load_bars("binance_spot", SYMBOL, CORE["interval"])
    funding = store.load_funding("binance", SYMBOL)

    now = pd.Timestamp.now(tz="UTC")
    start = min(bars.index.max(), now) - pd.Timedelta(days=buffer_days)
    start_ms = int(start.timestamp() * 1000)

    new_bars = binance.fetch_klines(SYMBOL, CORE["interval"], start_ms)
    if len(new_bars):
        bars = pd.concat([bars, new_bars])
        bars = bars[~bars.index.duplicated(keep="last")].sort_index()
        store.save_bars(bars, "binance", SYMBOL, CORE["interval"])

    new_spot = binance.fetch_spot_klines(SYMBOL, CORE["interval"], start_ms)
    if len(new_spot):
        spot = pd.concat([spot, new_spot])
        spot = spot[~spot.index.duplicated(keep="last")].sort_index()
        store.save_bars(spot, "binance_spot", SYMBOL, CORE["interval"])

    fund_start = (
        int(funding.index.max().timestamp() * 1000) - 86_400_000
        if len(funding)
        else start_ms
    )
    new_funding = binance.fetch_funding(SYMBOL, fund_start)
    if len(new_funding):
        funding = pd.concat([funding, new_funding])
        funding = funding[~funding.index.duplicated(keep="last")].sort_index()
        store.save_funding(funding, "binance", SYMBOL)

    return bars, spot, funding


def fetch_live_frame(days: int = 45) -> tuple[pd.DataFrame, pd.Series]:
    """Stateless feature frame built purely from live Binance APIs.

    Returns (feature frame on closed bars, raw funding series). Used by `desk
    tick` where no local history exists. `days` must cover the longest warm-up:
    EMA-200 on 4h needs 33 days, funding_z needs 30 days of 8h funding.
    """
    now = pd.Timestamp.now(tz="UTC")
    start_ms = int((now - pd.Timedelta(days=days)).timestamp() * 1000)
    bars = binance.fetch_klines(SYMBOL, CORE["interval"], start_ms)
    spot = binance.fetch_spot_klines(SYMBOL, CORE["interval"], start_ms)
    fund_start = int((now - pd.Timedelta(days=days + 31)).timestamp() * 1000)
    funding = binance.fetch_funding(SYMBOL, fund_start)

    closed = bars.iloc[:-1]
    f = add_features(closed)
    f = add_basis(f, spot)
    f = add_funding(f, funding)
    return f, funding


def build_frame(
    bars: pd.DataFrame | None = None,
    spot: pd.DataFrame | None = None,
    funding: pd.Series | None = None,
) -> pd.DataFrame:
    """Full feature frame on closed bars only (the forming bar is dropped)."""
    if bars is None:
        bars = store.load_bars("binance", SYMBOL, CORE["interval"])
    if spot is None:
        spot = store.load_bars("binance_spot", SYMBOL, CORE["interval"])
    if funding is None:
        funding = store.load_funding("binance", SYMBOL)
    closed = bars.iloc[:-1]
    f = add_features(closed)
    f = add_basis(f, spot)
    f = add_funding(f, funding)
    return f


def train_core(days: int | None = None, verbose: bool = True) -> dict:
    """Fit the two directional models on the recent history and save the artifact."""
    days = int(days or CORE["train_days"])
    f = build_frame()
    features = feature_frame(f).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)

    cut = f.index.max() - pd.Timedelta(days=days)
    entries = np.arange(int(np.searchsorted(f.index, cut)), len(f) - CORE["horizon"], CORE["train_stride"], dtype=np.int64)

    close = f["close"].to_numpy("float64")
    high = f["high"].to_numpy("float64")
    low = f["low"].to_numpy("float64")
    Xtr = features.iloc[entries].to_numpy("float64")

    models, thresholds, aucs = _fit_direction_models(
        Xtr, close, high, low, entries, CORE["stop"], CORE["rr"], CORE["horizon"], CORE["quantile"]
    )

    artifact = {
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "config": CORE,
        "features": list(features.columns),
        "train_start": str(f.index[entries[0]]),
        "train_end": str(f.index[entries[-1]]),
        "n_train": int(len(entries)),
        "auc": {str(d): float(aucs[d]) for d in (1, -1)},
        "threshold": {str(d): float(thresholds[d]) for d in (1, -1)},
        "models": {
            str(d): {
                "mu": models[d][0].tolist(),
                "sd": models[d][1].tolist(),
                "w": models[d][2].tolist(),
                "b": float(models[d][3]),
            }
            for d in (1, -1)
        },
    }
    path = _model_path()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=2)
    if verbose:
        print(
            f"modello addestrato  {artifact['train_start']} -> {artifact['train_end']}  "
            f"n={artifact['n_train']:,}"
        )
        print(
            f"AUC in-sample long={aucs[1]:.4f} short={aucs[-1]:.4f}  "
            f"soglie: long={thresholds[1]:.3f} short={thresholds[-1]:.3f}"
        )
        print(f"saved -> {path}")
    return artifact


def load_model() -> dict:
    path = _model_path()
    if not path.exists():
        raise FileNotFoundError("nessun modello: lancia prima 'desk train-core'")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _is_slot(ts: pd.Timestamp) -> bool:
    """Decision grid: bars opening on even hours, i.e. every 2 hours."""
    return ts.minute == 0 and ts.hour % 2 == 0


@dataclass
class Decision:
    ts: pd.Timestamp
    direction: int
    score: float
    threshold: float
    excess: float
    mid: float
    limit: float
    stop: float
    target: float
    leverage: int
    notional: float
    size: float
    risk_usd: float
    expiry_ts: pd.Timestamp
    slot: bool

    @property
    def side(self) -> str:
        return "LONG" if self.direction == 1 else "SHORT"

    def to_dict(self) -> dict:
        out = asdict(self)
        out["ts"] = self.ts.isoformat()
        out["expiry_ts"] = self.expiry_ts.isoformat()
        out["side"] = self.side
        return out


def _mid_price() -> float:
    from desk.data import hyperliquid

    book = hyperliquid.fetch_l2_book("BTC")
    bid = float(book["levels"][0][0]["px"])
    ask = float(book["levels"][1][0]["px"])
    return (bid + ask) / 2.0


def score_frame(f: pd.DataFrame, model: dict) -> tuple[pd.Series, pd.Series]:
    """Score every bar of a feature frame with the saved model."""
    features = feature_frame(f).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    X = features[model["features"]].to_numpy("float64")
    out: dict[int, np.ndarray] = {}
    for d in (1, -1):
        m = model["models"][str(d)]
        mu = np.asarray(m["mu"])
        sd = np.asarray(m["sd"])
        w = np.asarray(m["w"])
        out[d] = _predict(np.clip((X - mu) / sd, -5, 5), w, m["b"])
    return pd.Series(out[1], index=f.index), pd.Series(out[-1], index=f.index)


def decision_from_frame(
    f: pd.DataFrame,
    model: dict,
    mid: float | None = None,
    check_slot: bool = False,
) -> Decision | None:
    """Score the last closed bar of a ready frame; build a Decision or None."""
    last_ts = f.index[-1]
    if check_slot and not _is_slot(last_ts):
        return None
    p_long, p_short = score_frame(f, model)
    thr = {d: float(model["threshold"][str(d)]) for d in (1, -1)}
    scores = {1: float(p_long.iloc[-1]), -1: float(p_short.iloc[-1])}
    excess = {d: scores[d] - thr[d] for d in (1, -1)}
    if max(excess.values()) <= 0:
        return None
    d = max(excess, key=excess.get)

    px = _mid_price() if mid is None else mid
    limit = px * (1 - d * CORE["limit_offset"])
    sizing = size_position(
        price=limit,
        stop_frac=CORE["stop"],
        margin_usd=50.0,
        risk_usd=10.0,
        max_leverage=25,
    )
    if not sizing.feasible:
        raise RuntimeError(f"sizing non fattibile: {sizing.reason}")
    expiry = last_ts + pd.Timedelta(minutes=5 + CORE["expiry_minutes"])

    return Decision(
        ts=last_ts,
        direction=d,
        score=scores[d],
        threshold=thr[d],
        excess=excess[d],
        mid=px,
        limit=float(limit),
        stop=float(stop_price(limit, d, CORE["stop"])),
        target=float(target_price(limit, d, CORE["stop"], CORE["rr"])),
        leverage=sizing.leverage,
        notional=sizing.notional,
        size=sizing.size,
        risk_usd=sizing.risk_usd,
        expiry_ts=expiry,
        slot=_is_slot(last_ts),
    )


def decide(force: bool = False, mid: float | None = None) -> Decision | None:
    """Score the last closed bar and return a decision, or None if no signal."""
    model = load_model()
    f = build_frame()
    if not force and not _is_slot(f.index[-1]):
        return None
    return decision_from_frame(f, model, mid=mid, check_slot=False)


def _pid_alive(pid: int) -> bool:
    """True if a process with this PID is still running (Windows-safe)."""
    import ctypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


class InstanceLock:
    """Prevent two desks from running at once (scheduled task + manual start)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> "InstanceLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                pid = int(self.path.read_text(encoding="utf-8").strip())
            except ValueError:
                pid = 0
            if pid and _pid_alive(pid):
                raise SystemExit(f"desk gia' in esecuzione (pid {pid}); esco.")
        self.path.write_text(str(os.getpid()), encoding="utf-8")
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            if self.path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                self.path.unlink()
        except FileNotFoundError:
            pass


def _fmt(value: float) -> str:
    return f"{value:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _money(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def format_card(dec: Decision, paper: bool) -> str:
    lev_note = ""
    if dec.leverage > 15:
        lev_note = "\nATTENZIONE: LEVA OLTRE 15x - valuta di dimezzare il margine."
    tag = "PAPER" if paper else "OPERATIVO"
    target_pct = CORE["stop"] * CORE["rr"]
    # Distances are signed relative to the entry: the stop sits below on longs
    # and above on shorts, the target the other way round.
    stop_sign = -1 if dec.direction == 1 else 1
    target_sign = -stop_sign
    relation = "sotto" if dec.direction == 1 else "sopra"
    return (
        f"<b>BTC {dec.side}</b>  [{tag}]\n"
        f"segnale: {dec.ts.strftime('%d/%m %H:%M')} UTC\n\n"
        f"<b>ENTRATA LIMITE {_fmt(dec.limit)}</b>\n"
        f"valido {CORE['expiry_minutes']} min (fino a {dec.expiry_ts.strftime('%H:%M')} UTC)\n"
        f"prezzo ora: {_fmt(dec.mid)}\n\n"
        f"stop:  {_fmt(dec.stop)}  ({stop_sign * CORE['stop'] * 100:+.2f}%, {relation})\n"
        f"target: {_fmt(dec.target)}  ({target_sign * target_pct * 100:+.2f}% = {CORE['rr']:.0f}R)\n\n"
        f"leva {dec.leverage}x | margine 50$ | size {dec.size:.4f} BTC\n"
        f"rischio max {_money(dec.risk_usd)}$ | profitto target ~{_money(dec.risk_usd*CORE['rr'])}$"
        f"{lev_note}\n\n"
        f"score modello {dec.score:.3f} (soglia {dec.threshold:.3f})\n"
        f"storico: {BACKTEST['target_rate']*100:.0f}% target, {BACKTEST['stop_rate']*100:.0f}% stop, "
        f"{BACKTEST['timeout_rate']*100:.0f}% timeout | atteso +{_money(BACKTEST['avg_usd'])}$/trade\n\n"
        f"<i>Ordine limite: se non viene riempito entro l'orario indicato, annullalo. "
        f"Al fill imposta subito stop e target.</i>"
    )
