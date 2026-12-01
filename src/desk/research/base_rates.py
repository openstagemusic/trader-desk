from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from desk.config import (
    DEFAULT_ACCOUNT,
    DEFAULT_COSTS,
    REPORTS_DIR,
    SYMBOL,
    TAKER_FEE,
    MAKER_FEE,
)
from desk.data import store
from desk.features import add_features

STOPS = (0.004, 0.005, 0.0067, 0.010)
RRS = (1.0, 2.0, 3.0)
HORIZONS = (12, 24, 48)  # 5m bars: 1h, 2h, 4h
SLIPPAGE = DEFAULT_COSTS.slippage_bps / 10_000
MIN_TRAIN = 300
MIN_TEST = 150


def barrier_times(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    entries: np.ndarray,
    stop_frac: float,
    rr: float,
    horizon: int,
    direction: int,
) -> tuple[np.ndarray, np.ndarray]:
    """First bar index (1..horizon) where stop/target is touched.

    Entry is the close of bar `entries`; future bars start at entries+1.
    Conservative rule: if stop and target are inside the same bar, stop wins.
    """
    c = close[entries]
    if direction == 1:
        stop_px = c * (1 - stop_frac)
        tgt_px = c * (1 + stop_frac * rr)
    else:
        stop_px = c * (1 + stop_frac)
        tgt_px = c * (1 - stop_frac * rr)

    unset = horizon + 1
    first_s = np.full(len(entries), unset, dtype=np.int16)
    first_t = np.full(len(entries), unset, dtype=np.int16)

    for k in range(1, horizon + 1):
        idx = entries + k
        if direction == 1:
            hit_s = low[idx] <= stop_px
            hit_t = high[idx] >= tgt_px
        else:
            hit_s = high[idx] >= stop_px
            hit_t = low[idx] <= tgt_px
        alive = (first_s == unset) & (first_t == unset)
        hit_s = hit_s & alive
        hit_t = hit_t & alive & ~hit_s
        first_s[hit_s] = k
        first_t[hit_t] = k
    return first_s, first_t


def retrace_prob(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    entries: np.ndarray,
    pct: float,
    horizon: int,
    direction: int,
) -> float:
    """P(price retraces `pct` within `horizon` bars).

    direction=+1 means the market is extended UP and we measure a pullback;
    direction=-1 means extended DOWN and we measure a bounce.
    """
    if len(entries) == 0:
        return float("nan")
    target = close[entries] * (1 - direction * pct)
    hit = np.zeros(len(entries), dtype=bool)
    for k in range(1, horizon + 1):
        idx = entries + k
        if direction == 1:
            hit |= low[idx] <= target
        else:
            hit |= high[idx] >= target
    return float(hit.mean())


def _ev_block(p_target: float, p_stop: float, p_timeout: float, avg_timeout_ret: float,
              stop_frac: float, rr: float) -> dict:
    acc = DEFAULT_ACCOUNT
    lev = int(min(acc.risk_usd / (acc.margin_usd * stop_frac), acc.max_leverage))
    lev = max(lev, acc.min_leverage)
    notional = acc.margin_usd * lev
    fee = notional * (TAKER_FEE * 2 + SLIPPAGE * 2)
    win = notional * stop_frac * rr
    loss = -notional * stop_frac
    ev = p_target * win + p_stop * loss + p_timeout * avg_timeout_ret * notional - fee
    p_be = (fee - loss) / (win - loss) if win > loss else float("nan")
    return {
        "leverage": lev,
        "notional": notional,
        "fee_roundtrip": fee,
        "ev_usd": ev,
        "p_breakeven": p_be,
        "edge": p_target - p_be,
    }


def _stats(fs: np.ndarray, ft: np.ndarray, ret: np.ndarray, mask: np.ndarray,
           horizon: int, stop: float, rr: float) -> dict | None:
    n = int(mask.sum())
    if n < 150:
        return None
    f_s, f_t, r = fs[mask], ft[mask], ret[mask]
    p_t = float((f_t < f_s).mean())
    p_s = float((f_s < f_t).mean())
    timeout = (f_s > horizon) & (f_t > horizon)
    p_to = float(timeout.mean())
    avg_to = float(r[timeout].mean()) if timeout.any() else 0.0
    out = {"n": n, "p_target": p_t, "p_stop": p_s, "p_timeout": p_to, "avg_timeout_ret": avg_to}
    out.update(_ev_block(p_t, p_s, p_to, avg_to, stop, rr))
    return out


def run_research(interval: str = "5m", stride: int = 3, out: str | Path | None = None) -> pd.DataFrame:
    bars = store.load_bars("binance", SYMBOL, interval).iloc[:-1]
    f = add_features(bars)
    close = f["close"].to_numpy("float64")
    high = f["high"].to_numpy("float64")
    low = f["low"].to_numpy("float64")
    trend4 = f["trend_4h"].to_numpy()
    trend1 = f["trend_1h"].to_numpy()
    rsi = f["rsi14"].to_numpy()
    vwap_dist = f["vwap_dist_atr"].to_numpy()
    atr_pct = f["atr_pct"].to_numpy()
    ret3 = f["ret3"].to_numpy()
    hours = f.index.tz_convert("Europe/Rome").hour.to_numpy()
    dow = f.index.tz_convert("Europe/Rome").dayofweek.to_numpy()

    max_h = max(HORIZONS)
    warmup = 400
    entries = np.arange(warmup, len(f) - max_h, stride, dtype=np.int64)
    split = int(len(f) * 0.70)
    is_train = entries < split
    is_test = ~is_train
    print(f"bars={len(f):,}  entries={len(entries):,}  train={is_train.sum():,}  test={is_test.sum():,}")

    ret_by_h = {h: close[entries + h] / close[entries] - 1.0 for h in HORIZONS}

    e = {name: arr[entries] for name, arr in {
        "rsi": rsi, "vwap": vwap_dist, "atr": atr_pct, "trend4": trend4,
        "trend1": trend1, "hour": hours, "ret3": ret3, "dow": dow,
    }.items()}
    q1, q2 = np.quantile(e["atr"], [1 / 3, 2 / 3])
    m1, m2 = np.quantile(e["ret3"], [1 / 3, 2 / 3])

    ones = np.ones(len(entries), dtype=bool)
    groups: dict[str, np.ndarray] = {
        "all": ones,
        "trend_up": e["trend4"] == 1,
        "trend_down": e["trend4"] == -1,
        "align_up": (e["trend4"] == 1) & (e["trend1"] == 1),
        "align_down": (e["trend4"] == -1) & (e["trend1"] == -1),
        "rsi<30": e["rsi"] < 30,
        "rsi30-40": (e["rsi"] >= 30) & (e["rsi"] < 40),
        "rsi40-50": (e["rsi"] >= 40) & (e["rsi"] < 50),
        "rsi50-60": (e["rsi"] >= 50) & (e["rsi"] < 60),
        "rsi60-70": (e["rsi"] >= 60) & (e["rsi"] < 70),
        "rsi>70": e["rsi"] >= 70,
        "vwap<-2": e["vwap"] < -2,
        "vwap-2..-1": (e["vwap"] >= -2) & (e["vwap"] < -1),
        "vwap-1..0": (e["vwap"] >= -1) & (e["vwap"] < 0),
        "vwap0..1": (e["vwap"] >= 0) & (e["vwap"] < 1),
        "vwap1..2": (e["vwap"] >= 1) & (e["vwap"] < 2),
        "vwap>2": e["vwap"] >= 2,
        "vol_low": e["atr"] < q1,
        "vol_mid": (e["atr"] >= q1) & (e["atr"] < q2),
        "vol_high": e["atr"] >= q2,
        "mom_down": e["ret3"] < m1,
        "mom_mid": (e["ret3"] >= m1) & (e["ret3"] < m2),
        "mom_up": e["ret3"] >= m2,
        "asia": (e["hour"] >= 0) & (e["hour"] < 8),
        "london": (e["hour"] >= 8) & (e["hour"] < 13),
        "ny": (e["hour"] >= 13) & (e["hour"] < 21),
        "late": e["hour"] >= 21,
        "weekday": e["dow"] < 5,
    }

    rows: list[dict] = []
    for horizon in HORIZONS:
        for stop in STOPS:
            for rr in RRS:
                for direction in (1, -1):
                    fs, ft = barrier_times(close, high, low, entries, stop, rr, horizon, direction)
                    ret = direction * ret_by_h[horizon]
                    for name, mask in groups.items():
                        stats = _stats(fs, ft, ret, mask, horizon, stop, rr)
                        if stats is None:
                            continue
                        train = _stats(fs, ft, ret, mask & is_train, horizon, stop, rr)
                        test = _stats(fs, ft, ret, mask & is_test, horizon, stop, rr)
                        rows.append(
                            {
                                "horizon": horizon,
                                "horizon_min": horizon * 5,
                                "stop": stop,
                                "rr": rr,
                                "direction": "long" if direction == 1 else "short",
                                "group": name,
                                **stats,
                                "n_train": train["n"] if train else 0,
                                "p_target_train": train["p_target"] if train else np.nan,
                                "ev_train": train["ev_usd"] if train else np.nan,
                                "n_test": test["n"] if test else 0,
                                "p_target_test": test["p_target"] if test else np.nan,
                                "ev_test": test["ev_usd"] if test else np.nan,
                            }
                        )

    df = pd.DataFrame(rows)
    out_path = Path(out) if out else REPORTS_DIR / "base_rates.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"saved -> {out_path}  rows={len(df):,}")

    _print_hurdles()
    _print_direction_summary(df)
    _print_gate(df)
    _print_retrace(close, high, low, entries, vwap_dist, rsi)
    return df


def _print_hurdles() -> None:
    print("\n=== Costo che l'edge deve battere (rischio 10$, margine 100$) ===")
    acc = DEFAULT_ACCOUNT
    print(f"{'stop':>6} {'lev':>4} {'notional':>9} {'fee mkt':>8} {'fee lmt':>8} "
          f"{'p_be rr1':>9} {'p_be rr2':>9} {'p_be rr3':>9}")
    for stop in STOPS:
        lev = max(1, int(min(acc.risk_usd / (acc.margin_usd * stop), acc.max_leverage)))
        notional = acc.margin_usd * lev
        fee_mkt = notional * (TAKER_FEE * 2 + SLIPPAGE * 2)
        fee_lmt = notional * (MAKER_FEE + TAKER_FEE + SLIPPAGE * 2)
        row = [f"{stop:6.2%}", f"{lev:4d}", f"{notional:9,.0f}", f"{fee_mkt:8.2f}", f"{fee_lmt:8.2f}"]
        for rr in RRS:
            loss, win = -notional * stop, notional * stop * rr
            p_be = (fee_lmt - loss) / (win - loss)
            row.append(f"{p_be:9.1%}")
        print(" ".join(row))


def _print_direction_summary(df: pd.DataFrame) -> None:
    print("\n=== P(target first) per direzione e trend 4h (stop 0.5%) ===")
    sub = df[(df["group"].isin(["trend_up", "trend_down"])) & (df["stop"] == 0.005)]
    for group in ("trend_up", "trend_down"):
        g = sub[sub["group"] == group]
        if g.empty:
            continue
        pivot = g.pivot_table(index=["direction", "rr"], columns="horizon_min", values="p_target", aggfunc="mean")
        print(f"\n{group}:")
        print(pivot.round(3).to_string())


def _print_gate(df: pd.DataFrame) -> None:
    print("\n=== Gate out-of-sample: combinazioni con EV>0 in train E in test ===")
    sub = df[(df["n_train"] >= MIN_TRAIN) & (df["n_test"] >= MIN_TEST)].copy()
    pos_train = int((sub["ev_train"] > 0).sum())
    both = sub[(sub["ev_train"] > 0) & (sub["ev_test"] > 0)].sort_values("ev_test", ascending=False)
    print(f"righe valutabili: {len(sub):,} | EV>0 in train: {pos_train:,} | EV>0 in entrambi: {len(both):,}")
    cols = ["direction", "group", "horizon_min", "stop", "rr", "n_train", "ev_train", "n_test", "ev_test", "edge"]
    if both.empty:
        print("Nessuna. Il miglior EV out-of-sample resta negativo:")
        best = sub.sort_values("ev_test", ascending=False).head(10)
        _fmt_best(best, cols)
    else:
        _fmt_best(both.head(20), cols)


def _fmt_best(view: pd.DataFrame, cols: list[str]) -> None:
    view = view[cols].copy()
    for col in ("stop", "edge", "p_target", "p_breakeven"):
        if col in view:
            view[col] = view[col].map(lambda v: f"{v:.1%}" if pd.notna(v) else "-")
    for col in ("ev_train", "ev_test"):
        view[col] = view[col].map(lambda v: f"{v:+.2f}$" if pd.notna(v) else "-")
    print(view.to_string(index=False))


def _print_retrace(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    entries: np.ndarray,
    vwap_dist: np.ndarray,
    rsi: np.ndarray,
) -> None:
    print("\n=== Timing: P(ritraccio) dopo estensione dal VWAP (5m, 30 min) ===")
    buckets = [(1.5, 2.0), (2.0, 2.5), (2.5, 99.0)]
    for direction, label, base in (
        (1, "esteso SU (ritraccio)", vwap_dist > 1.5),
        (-1, "esteso GIU' (rimbalzo)", vwap_dist < -1.5),
    ):
        dist = vwap_dist * direction
        cond = base & ((rsi > 65) if direction == 1 else (rsi < 35))
        print(f"\n{label}:")
        for lo, hi in buckets:
            mask = cond & (dist >= lo) & (dist < hi)
            idx = entries[mask[entries]]
            if len(idx) == 0:
                continue
            p35 = retrace_prob(close, high, low, idx, 0.0035, 6, direction)
            p50 = retrace_prob(close, high, low, idx, 0.0050, 6, direction)
            print(f"  |dist| {lo:.1f}-{hi:.1f} ATR: n={len(idx):6,}  "
                  f"P(0.35% in 30m)={p35:.1%}  P(0.50%)={p50:.1%}")
