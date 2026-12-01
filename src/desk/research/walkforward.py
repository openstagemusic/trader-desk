from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from desk.backtest.engine import Backtester, Signal
from desk.config import DEFAULT_COSTS, REPORTS_DIR, SYMBOL, AccountConfig
from desk.data import store
from desk.features import add_features

STOPS = (0.008, 0.010, 0.0125, 0.015, 0.020)
RRS = (1.0, 1.5, 2.0, 3.0)
MAX_HOURS = (8, 16, 32, 48)
MARGIN = 50.0
RISK = 10.0

_BAR_MIN = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240}


def bar_minutes(interval: str) -> int:
    if interval not in _BAR_MIN:
        raise ValueError(f"unsupported interval {interval}")
    return _BAR_MIN[interval]


def _split_metrics(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0, "net": 0.0, "avg": 0.0, "win": 0.0, "pf": 0.0}
    net = trades["net"].astype(float)
    gp = float(net[net > 0].sum())
    gl = float(-net[net < 0].sum())
    return {
        "trades": len(trades),
        "net": float(net.sum()),
        "avg": float(net.mean()),
        "win": float((net > 0).mean()),
        "pf": gp / gl if gl > 0 else float("inf"),
    }


def run_walkforward(interval: str = "5m", out: str | Path | None = None) -> pd.DataFrame:
    bars = store.load_bars("binance", SYMBOL, interval).iloc[:-1]
    funding = store.load_funding("binance", SYMBOL)
    f = add_features(bars)

    bar_min = bar_minutes(interval)
    max_bars_list = [int(h * 60 / bar_min) for h in MAX_HOURS]

    t4 = f["trend_4h"].to_numpy()
    t1 = f["trend_1h"].to_numpy()
    index = f.index
    conds = {
        1: np.flatnonzero((t4 == 1) & (t1 == 1)),
        -1: np.flatnonzero((t4 == -1) & (t1 == -1)),
    }
    split_ts = index[int(len(index) * 0.70)]
    account = AccountConfig(margin_usd=MARGIN, risk_usd=RISK, max_leverage=25)
    print(f"interval={interval} bars={len(bars):,} split={split_ts}  margin={MARGIN:.0f}$ risk={RISK:.0f}$")

    rows: list[dict] = []
    for direction in (1, -1):
        idx = conds[direction]
        for stop in STOPS:
            for rr in RRS:
                for mb in max_bars_list:
                    signals = [
                        Signal(
                            ts=index[i],
                            direction=direction,
                            stop_frac=stop,
                            rr=rr,
                            entry_mode="market",
                            max_bars=mb,
                            tag="align",
                        )
                        for i in idx
                    ]
                    bt = Backtester(bars, funding=funding, account=account, costs=DEFAULT_COSTS)
                    res = bt.run(signals)
                    tr = res.trades
                    if tr.empty:
                        continue
                    train = tr[tr["signal_ts"] < split_ts]
                    test = tr[tr["signal_ts"] >= split_ts]
                    m_tr = _split_metrics(train)
                    m_te = _split_metrics(test)
                    rows.append(
                        {
                            "interval": interval,
                            "direction": "long" if direction == 1 else "short",
                            "stop": stop,
                            "rr": rr,
                            "max_bars": mb,
                            "max_h": mb * bar_min / 60,
                            "leverage": int(res.metrics.get("avg_leverage", 0)),
                            "trades_all": m_tr["trades"] + m_te["trades"],
                            "trades_tr": m_tr["trades"],
                            "net_tr": m_tr["net"],
                            "avg_tr": m_tr["avg"],
                            "win_tr": m_tr["win"],
                            "trades_te": m_te["trades"],
                            "net_te": m_te["net"],
                            "avg_te": m_te["avg"],
                            "win_te": m_te["win"],
                            "net_all": m_tr["net"] + m_te["net"],
                            "avg_all": (m_tr["net"] + m_te["net"]) / max(1, m_tr["trades"] + m_te["trades"]),
                        }
                    )

    df = pd.DataFrame(rows)
    path = Path(out) if out else REPORTS_DIR / f"walkforward_align_{interval}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"saved -> {path}  rows={len(df)}")

    _print(df)
    return df


def _print(df: pd.DataFrame) -> None:
    print("\n=== Tutti i setup, ordinati per net totale (tutto il campione) ===\n")
    cols = ["direction", "stop", "rr", "max_h", "leverage", "trades_all", "win_tr", "avg_tr", "win_te", "avg_te", "avg_all", "net_all"]
    view = df.sort_values("net_all", ascending=False).head(20)[cols].copy()
    for c in ("stop",):
        view[c] = view[c].map(lambda v: f"{v:.2%}")
    for c in ("win_tr", "win_te"):
        view[c] = view[c].map(lambda v: f"{v:.1%}")
    for c in ("avg_tr", "avg_te", "avg_all", "net_all"):
        view[c] = view[c].map(lambda v: f"{v:+.2f}")
    print(view.to_string(index=False))

    print("\n=== Quanti setup sono positivi in train E in test? ===")
    both = df[(df.avg_tr > 0) & (df.avg_te > 0) & (df.trades_tr >= 30) & (df.trades_te >= 15)]
    print(f"positivi in entrambi: {len(both)} / {len(df)}")
    if not both.empty:
        v2 = both.sort_values("avg_all", ascending=False).head(15)[cols].copy()
        for c in ("stop",):
            v2[c] = v2[c].map(lambda v: f"{v:.2%}")
        for c in ("win_tr", "win_te"):
            v2[c] = v2[c].map(lambda v: f"{v:.1%}")
        for c in ("avg_tr", "avg_te", "avg_all", "net_all"):
            v2[c] = v2[c].map(lambda v: f"{v:+.2f}")
        print(v2.to_string(index=False))
