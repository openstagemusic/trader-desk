from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from desk.config import (
    DEFAULT_COSTS,
    MAKER_FEE,
    REPORTS_DIR,
    SYMBOL,
    TAKER_FEE,
)
from desk.data import store
from desk.features import add_basis, add_features, add_funding
from desk.research.base_rates import barrier_times

# Stop grid covers the whole feasible range: 0.8% (=25x with 50$ margin / 10$ risk)
# up to 5% (1x-ish). Leverage is derived, never assumed.
STOPS = (0.008, 0.010, 0.0125, 0.015, 0.020, 0.025, 0.030, 0.040)
HORIZONS = (24, 48, 96, 192, 384)  # 5m bars: 2h, 4h, 8h, 16h, 32h
RRS = (1.0, 1.5, 2.0)
SLIP = DEFAULT_COSTS.slippage_bps / 10_000
FEE_MKT = TAKER_FEE * 2 + SLIP * 2
FEE_LMT = MAKER_FEE + TAKER_FEE + SLIP * 2
MAX_LEV = 25


def leverage_for(stop: float, margin: float, risk: float) -> int:
    return max(1, int(min(risk / (margin * stop), MAX_LEV)))


def _load_spot(interval: str) -> pd.DataFrame | None:
    try:
        return store.load_bars("binance_spot", SYMBOL, interval)
    except FileNotFoundError:
        return None


def hurdle(stop: float, margin: float, risk: float, fee_rate: float) -> float:
    lev = leverage_for(stop, margin, risk)
    notional = margin * lev
    return notional * fee_rate / (notional * stop)


def _stats(
    fs: np.ndarray,
    ft: np.ndarray,
    ret: np.ndarray,
    mask: np.ndarray,
    horizon: int,
    stop: float,
    rr: float,
) -> dict | None:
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
        "avg_timeout_ret": avg_to,
        "asym": p_t - p_s,
        # Expected P&L as a fraction of risk (before fees/funding).
        "gross_norm": p_t * rr - p_s + p_to * (avg_to / stop),
    }


def build_groups(f: pd.DataFrame, entries: np.ndarray) -> dict[str, np.ndarray]:
    close = f["close"].to_numpy()[entries]
    ema20 = f["ema20"].to_numpy()[entries]
    rsi = f["rsi14"].to_numpy()[entries]
    vwap = f["vwap_dist_atr"].to_numpy()[entries]
    atr = f["atr_pct"].to_numpy()[entries]
    ret3 = f["ret3"].to_numpy()[entries]
    t4 = f["trend_4h"].to_numpy()[entries]
    t1 = f["trend_1h"].to_numpy()[entries]
    hour = f.index.tz_convert("Europe/Rome").hour.to_numpy()[entries]
    dow = f.index.tz_convert("Europe/Rome").dayofweek.to_numpy()[entries]
    q1, q2 = np.quantile(atr, [1 / 3, 2 / 3])
    m1, m2 = np.quantile(ret3, [1 / 3, 2 / 3])
    groups: dict[str, np.ndarray] = {
        "all": np.ones(len(entries), bool),
        "trend_up": t4 == 1,
        "trend_down": t4 == -1,
        "align_up": (t4 == 1) & (t1 == 1),
        "align_down": (t4 == -1) & (t1 == -1),
        "pull_long": (t4 == 1) & (close < ema20),
        "pull_short": (t4 == -1) & (close > ema20),
        "ext_up": (vwap > 1.5) & (rsi > 65),
        "ext_dn": (vwap < -1.5) & (rsi < 35),
        "rsi<30": rsi < 30,
        "rsi<35": rsi < 35,
        "rsi>65": rsi >= 65,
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
        "weekday": dow < 5,
    }

    if "ofi_m12" in f.columns:
        ofi12 = f["ofi_m12"].to_numpy()[entries]
        ofi3 = f["ofi_m3"].to_numpy()[entries]
        ofiz = f["ofi_z12"].to_numpy()[entries]
        cvd = f["cvd_z"].to_numpy()[entries]
        volz = f["vol_z"].to_numpy()[entries]
        ret1 = f["ret1"].to_numpy()[entries]
        o1, o2 = np.quantile(ofi12[~np.isnan(ofi12)], [1 / 3, 2 / 3])
        c1, c2 = np.quantile(cvd[~np.isnan(cvd)], [1 / 3, 2 / 3])
        groups.update(
            {
                "ofi_buy": ofi12 >= o2,
                "ofi_sell": ofi12 <= o1,
                "ofi_buy_fast": ofi3 >= np.nanquantile(ofi3, 2 / 3),
                "ofi_sell_fast": ofi3 <= np.nanquantile(ofi3, 1 / 3),
                "ofi_z_hi": ofiz > 1,
                "ofi_z_lo": ofiz < -1,
                "cvd_hi": cvd >= c2,
                "cvd_lo": cvd <= c1,
                "div_bear": (ret1 > 0) & (ofi12 < 0),
                "div_bull": (ret1 < 0) & (ofi12 > 0),
                "buy_on_vol": (ofi12 >= o2) & (volz > 1),
                "sell_on_vol": (ofi12 <= o1) & (volz > 1),
            }
        )

    if "funding_rate" in f.columns:
        fr = f["funding_rate"].to_numpy()[entries]
        groups["fund_pos"] = fr > 0
        groups["fund_neg"] = fr < 0
    if "funding_z" in f.columns:
        fz = f["funding_z"].to_numpy()[entries]
        groups["funding_z_hi"] = fz > 1
        groups["funding_z_lo"] = fz < -1
    if "basis_z288" in f.columns:
        bz = f["basis_z288"].to_numpy()[entries]
        bz12 = f["basis_z12"].to_numpy()[entries]
        bchg = f["basis_chg"].to_numpy()[entries]
        groups["basis_hi"] = bz > 1
        groups["basis_lo"] = bz < -1
        groups["basis_hi_fast"] = bz12 > 1.5
        groups["basis_lo_fast"] = bz12 < -1.5
        groups["basis_rising"] = bchg > 0
        groups["basis_falling"] = bchg < 0

    return groups


def run_grid(
    interval: str = "5m",
    stride: int = 8,
    margin_usd: float = 50.0,
    risk_usd: float = 10.0,
    out: str | Path | None = None,
) -> pd.DataFrame:
    bars = store.load_bars("binance", SYMBOL, interval).iloc[:-1]
    f = add_features(bars)
    close = f["close"].to_numpy("float64")
    high = f["high"].to_numpy("float64")
    low = f["low"].to_numpy("float64")

    funding = store.load_funding("binance", SYMBOL)
    # Average funding per 8h, used as an expected carry cost.
    mean_funding_8h = float(funding.mean()) if len(funding) else 0.0
    f = add_funding(f, funding)
    spot = _load_spot(interval)
    f = add_basis(f, spot)

    entries = np.arange(500, len(f) - max(HORIZONS), stride, dtype=np.int64)
    split = int(len(f) * 0.70)
    is_tr = entries < split
    is_te = ~is_tr
    groups = build_groups(f, entries)

    max_h = max(HORIZONS)
    ret_by_h = {h: close[entries + h] / close[entries] - 1.0 for h in HORIZONS}
    print(
        f"margin={margin_usd:.0f}$ risk={risk_usd:.0f}$ entries={len(entries):,} "
        f"train={is_tr.sum():,} test={is_te.sum():,} mean_funding/8h={mean_funding_8h:.5%}"
    )

    rows: list[dict] = []
    for stop in STOPS:
        lev = leverage_for(stop, margin_usd, risk_usd)
        h_mkt = hurdle(stop, margin_usd, risk_usd, FEE_MKT)
        h_lmt = hurdle(stop, margin_usd, risk_usd, FEE_LMT)
        for rr in RRS:
            for direction in (1, -1):
                fs, ft = barrier_times(close, high, low, entries, stop, rr, max_h, direction)
                for horizon in HORIZONS:
                    h_hours = horizon * 5 / 60
                    funding_norm = direction * mean_funding_8h * (h_hours / 8.0) / stop
                    r = direction * ret_by_h[horizon]
                    for name, mask in groups.items():
                        full = _stats(fs, ft, r, mask, horizon, stop, rr)
                        tr = _stats(fs, ft, r, mask & is_tr, horizon, stop, rr)
                        te = _stats(fs, ft, r, mask & is_te, horizon, stop, rr)
                        if full is None or tr is None or te is None:
                            continue
                        ev_mkt = full["gross_norm"] - h_mkt - funding_norm
                        ev_lmt = full["gross_norm"] - h_lmt - funding_norm
                        ev_mkt_te = te["gross_norm"] - h_mkt - funding_norm
                        ev_lmt_te = te["gross_norm"] - h_lmt - funding_norm
                        ev_mkt_tr = tr["gross_norm"] - h_mkt - funding_norm
                        ev_lmt_tr = tr["gross_norm"] - h_lmt - funding_norm
                        rows.append(
                            {
                                "margin": margin_usd,
                                "risk": risk_usd,
                                "stop": stop,
                                "leverage": lev,
                                "notional": margin_usd * lev,
                                "rr": rr,
                                "direction": "long" if direction == 1 else "short",
                                "horizon": horizon,
                                "horizon_h": h_hours,
                                "group": name,
                                "n_train": tr["n"],
                                "n_test": te["n"],
                                "p_target_test": te["p_target"],
                                "p_stop_test": te["p_stop"],
                                "p_timeout_test": te["p_timeout"],
                                "asym_test": te["asym"],
                                "hurdle_mkt": h_mkt,
                                "hurdle_lmt": h_lmt,
                                "ev_mkt": ev_mkt,
                                "ev_lmt": ev_lmt,
                                "ev_mkt_test": ev_mkt_te,
                                "ev_lmt_test": ev_lmt_te,
                                "ev_mkt_train": ev_mkt_tr,
                                "ev_lmt_train": ev_lmt_tr,
                                "ev_usd_mkt": ev_mkt * risk_usd,
                                "ev_usd_lmt": ev_lmt * risk_usd,
                                "ev_usd_test": ev_lmt_te * risk_usd,
                            }
                        )

    df = pd.DataFrame(rows)
    path = Path(out) if out else REPORTS_DIR / f"grid_margin{int(margin_usd)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"saved -> {path}  rows={len(df):,}")

    _print_hurdles(margin_usd, risk_usd)
    _print_by_leverage(df)
    _print_gate(df)
    return df


def _print_hurdles(margin: float, risk: float) -> None:
    print("\n=== Hurdle per stop (margine %.0f$, rischio %.0f$) ===\n" % (margin, risk))
    print(f"{'stop':>7} {'lev':>4} {'notional':>9} {'fee mkt':>8} {'fee lmt':>8} {'hurdle mkt':>11} {'hurdle lmt':>11}")
    for stop in (0.004, 0.008, 0.010, 0.0125, 0.015, 0.020, 0.030, 0.040):
        lev = leverage_for(stop, margin, risk)
        notional = margin * lev
        print(
            f"{stop:7.2%} {lev:4d} {notional:9,.0f} {notional*FEE_MKT:8.2f} {notional*FEE_LMT:8.2f} "
            f"{hurdle(stop, margin, risk, FEE_MKT):10.1%} {hurdle(stop, margin, risk, FEE_LMT):10.1%}"
        )


def _print_by_leverage(df: pd.DataFrame) -> None:
    print("\n=== Miglior EV out-of-sample per leva (con EV train della stessa riga) ===\n")
    risk = float(df["risk"].iloc[0])
    sub = df[(df.n_train >= 300) & (df.n_test >= 200)]
    out = []
    for lev, g in sub.groupby("leverage"):
        row = g.loc[g.ev_usd_test.idxmax()]
        out.append(
            {
                "leverage": int(lev),
                "stop": f"{row['stop']:.2%}",
                "horizon_h": row["horizon_h"],
                "direction": row["direction"],
                "group": row["group"],
                "ev_train": f"{row['ev_lmt_train'] * risk:+.2f}$",
                "ev_test": f"{row['ev_usd_test']:+.2f}$",
            }
        )
    print(pd.DataFrame(out).sort_values("leverage", ascending=False).to_string(index=False))


def _print_gate(df: pd.DataFrame) -> None:
    print("\n=== Gate: EV>0 in train E in test (maker entry, P&L completo) ===\n")
    sub = df[(df.n_train >= 300) & (df.n_test >= 200)].copy()
    both = sub[(sub.ev_lmt_train > 0) & (sub.ev_lmt_test > 0)]
    print(f"righe valutabili: {len(sub):,} | EV>0 train: {int((sub.ev_lmt_train>0).sum()):,} | EV>0 train E test: {len(both):,}")
    if both.empty:
        print("Nessuna. Migliori 10 per EV test:")
        both = sub.sort_values("ev_usd_test", ascending=False).head(10)
    else:
        both = both.sort_values("ev_usd_test", ascending=False).head(20)
    cols = ["direction", "group", "horizon_h", "stop", "leverage", "rr", "n_test",
            "p_target_test", "p_timeout_test", "ev_lmt_train", "ev_usd_test"]
    view = both[cols].copy()
    for c in ("stop", "p_target_test", "p_timeout_test", "ev_lmt_train"):
        view[c] = view[c].map(lambda v: f"{v:.2%}" if pd.notna(v) else "-")
    view["ev_usd_test"] = view["ev_usd_test"].map(lambda v: f"{v:+.3f}$")
    view["n_test"] = view["n_test"].map(lambda v: f"{int(v):,}")
    print(view.to_string(index=False))
