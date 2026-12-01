from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from desk.config import (
    DEFAULT_ACCOUNT,
    DEFAULT_COSTS,
    MAKER_FEE,
    REPORTS_DIR,
    SYMBOL,
    TAKER_FEE,
)
from desk.data import store
from desk.features import add_features
from desk.research.base_rates import barrier_times

STOPS = (0.010, 0.020, 0.030, 0.040)
HORIZONS = (48, 96, 192, 384)  # 5m bars: 4h, 8h, 16h, 32h
RRS = (1.0, 1.5, 2.0)
SLIP = DEFAULT_COSTS.slippage_bps / 10_000
FEE_MKT = TAKER_FEE * 2 + SLIP * 2
FEE_LMT = MAKER_FEE + TAKER_FEE + SLIP * 2


def _lev(stop: float) -> int:
    acc = DEFAULT_ACCOUNT
    return max(acc.min_leverage, int(min(acc.risk_usd / (acc.margin_usd * stop), acc.max_leverage)))


def _hurdle(stop: float, fee_rate: float) -> float:
    """Fee burden expressed in units of risk (i.e. in 'probability points')."""
    lev = _lev(stop)
    notional = DEFAULT_ACCOUNT.margin_usd * lev
    return notional * fee_rate / (notional * stop)


def _first_passage(close, high, low, entries, stop, rr, direction) -> tuple[np.ndarray, np.ndarray]:
    return barrier_times(close, high, low, entries, stop, rr, max(HORIZONS), direction)


def _stats(fs, ft, ret, mask, horizon: int, stop: float, rr: float) -> dict | None:
    n = int(mask.sum())
    if n < 150:
        return None
    f_s, f_t, r = fs[mask], ft[mask], ret[mask]
    hit_s = f_s <= horizon
    hit_t = f_t <= horizon
    t_first = hit_t & (f_t < f_s)
    s_first = hit_s & (f_s < f_t)
    out = (f_s > horizon) & (f_t > horizon)
    p_t = float(t_first.mean())
    p_s = float(s_first.mean())
    p_to = float(out.mean())
    avg_to = float(r[out].mean()) if out.any() else 0.0
    return {
        "n": n,
        "p_target": p_t,
        "p_stop": p_s,
        "p_timeout": p_to,
        "asym": p_t - p_s,
        "avg_timeout_ret": avg_to,
    }


def build_groups(f: pd.DataFrame, entries: np.ndarray) -> dict[str, np.ndarray]:
    rsi = f["rsi14"].to_numpy()[entries]
    vwap = f["vwap_dist_atr"].to_numpy()[entries]
    atr = f["atr_pct"].to_numpy()[entries]
    ret3 = f["ret3"].to_numpy()[entries]
    t4 = f["trend_4h"].to_numpy()[entries]
    t1 = f["trend_1h"].to_numpy()[entries]
    hour = f.index.tz_convert("Europe/Rome").hour.to_numpy()[entries]
    q1, q2 = np.quantile(atr, [1 / 3, 2 / 3])
    m1, m2 = np.quantile(ret3, [1 / 3, 2 / 3])
    return {
        "all": np.ones(len(entries), bool),
        "trend_up": t4 == 1,
        "trend_down": t4 == -1,
        "align_up": (t4 == 1) & (t1 == 1),
        "align_down": (t4 == -1) & (t1 == -1),
        "rsi<30": rsi < 30,
        "rsi<40": rsi < 40,
        "rsi>60": rsi >= 60,
        "rsi>70": rsi >= 70,
        "vwap<-2": vwap < -2,
        "vwap>2": vwap > 2,
        "vol_low": atr < q1,
        "vol_high": atr >= q2,
        "mom_down": ret3 < m1,
        "mom_up": ret3 >= m2,
        "asia": (hour >= 0) & (hour < 8),
        "london": (hour >= 8) & (hour < 13),
        "ny": (hour >= 13) & (hour < 21),
        "late": hour >= 21,
    }


def run_structure(interval: str = "5m", stride: int = 8, out: str | Path | None = None) -> pd.DataFrame:
    bars = store.load_bars("binance", SYMBOL, interval).iloc[:-1]
    f = add_features(bars)
    close = f["close"].to_numpy("float64")
    high = f["high"].to_numpy("float64")
    low = f["low"].to_numpy("float64")

    entries = np.arange(500, len(f) - max(HORIZONS), stride, dtype=np.int64)
    split = int(len(f) * 0.70)
    is_tr = entries < split
    is_te = ~is_tr
    groups = build_groups(f, entries)
    print(f"entries={len(entries):,}  train={is_tr.sum():,}  test={is_te.sum():,}  stride={stride}")

    ret_by_h = {h: close[entries + h] / close[entries] - 1.0 for h in HORIZONS}

    rows: list[dict] = []
    for stop in STOPS:
        h_mkt = _hurdle(stop, FEE_MKT)
        h_lmt = _hurdle(stop, FEE_LMT)
        for rr in RRS:
            for direction in (1, -1):
                fs, ft = _first_passage(close, high, low, entries, stop, rr, direction)
                ret = direction * ret_by_h[max(HORIZONS)]
                for horizon in HORIZONS:
                    r = direction * ret_by_h[horizon]
                    for name, mask in groups.items():
                        full = _stats(fs, ft, r, mask, horizon, stop, rr)
                        if full is None:
                            continue
                        tr = _stats(fs, ft, r, mask & is_tr, horizon, stop, rr)
                        te = _stats(fs, ft, r, mask & is_te, horizon, stop, rr)
                        if tr is None or te is None:
                            continue
                        rows.append(
                            {
                                "stop": stop,
                                "rr": rr,
                                "direction": "long" if direction == 1 else "short",
                                "horizon": horizon,
                                "horizon_h": horizon * 5 / 60,
                                "group": name,
                                "n_train": tr["n"],
                                "n_test": te["n"],
                                "asym_train": tr["asym"],
                                "asym_test": te["asym"],
                                "p_target_test": te["p_target"],
                                "hurdle_mkt": h_mkt,
                                "hurdle_lmt": h_lmt,
                                "gap_mkt": te["asym"] - h_mkt,
                                "gap_lmt": te["asym"] - h_lmt,
                                "ev_test_mkt": (te["asym"] - h_mkt) * DEFAULT_ACCOUNT.risk_usd,
                                "ev_test_lmt": (te["asym"] - h_lmt) * DEFAULT_ACCOUNT.risk_usd,
                                "p_timeout_test": te["p_timeout"],
                                "leverage": _lev(stop),
                            }
                        )

    df = pd.DataFrame(rows)
    path = Path(out) if out else REPORTS_DIR / "structure.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"saved -> {path}  rows={len(df):,}")

    _print_hurdle_table()
    _print_best(df)
    _print_by_stop(df)
    return df


def _print_hurdle_table() -> None:
    acc = DEFAULT_ACCOUNT
    print("\n=== Hurdle: quanto deve superare p_target - p_stop, per stop ===\n")
    print(f"{'stop':>6} {'lev':>4} {'notional':>9} {'fee mkt':>8} {'fee lmt':>8} {'hurdle mkt':>11} {'hurdle lmt':>11}")
    for stop in (0.004, 0.005, 0.01, 0.02, 0.03, 0.04):
        lev = _lev(stop)
        notional = acc.margin_usd * lev
        fm = notional * FEE_MKT
        fl = notional * FEE_LMT
        print(
            f"{stop:6.2%} {lev:4d} {notional:9,.0f} {fm:8.2f} {fl:8.2f} "
            f"{_hurdle(stop, FEE_MKT):10.1%} {_hurdle(stop, FEE_LMT):10.1%}"
        )


def _print_best(df: pd.DataFrame, n: int = 15) -> None:
    print("\n=== Top per gap out-of-sample (asimmetria test meno hurdle taker) ===\n")
    sub = df[(df.n_train >= 300) & (df.n_test >= 200)].sort_values("gap_lmt", ascending=False).head(n)
    view = sub[
        ["direction", "group", "horizon_h", "stop", "rr", "leverage",
         "asym_train", "asym_test", "hurdle_lmt", "gap_lmt", "ev_test_lmt", "p_timeout_test"]
    ].copy()
    for c in ("stop", "asym_train", "asym_test", "hurdle_lmt", "gap_lmt", "p_timeout_test"):
        view[c] = view[c].map(lambda v: f"{v:.1%}")
    view["ev_test_lmt"] = view["ev_test_lmt"].map(lambda v: f"{v:+.2f}$")
    print(view.to_string(index=False))


def _print_by_stop(df: pd.DataFrame) -> None:
    print("\n=== Miglior asimmetria test per stop (maker) e horizon ===\n")
    sub = df[(df.n_train >= 300) & (df.n_test >= 200)]
    agg = (
        sub.groupby(["stop", "horizon_h"])
        .agg(best_asym=("asym_test", "max"), median_asym=("asym_test", "median"))
        .reset_index()
    )
    agg["hurdle_lmt"] = agg["stop"].map(lambda s: _hurdle(s, FEE_LMT))
    agg["best_gap"] = agg["best_asym"] - agg["hurdle_lmt"]
    print(agg.pivot_table(index="stop", columns="horizon_h", values="best_gap").map(lambda v: f"{v:+.1%}").to_string())
    print("\n(positivo = il miglior filtro batte i costi maker in quel quadrante)")
