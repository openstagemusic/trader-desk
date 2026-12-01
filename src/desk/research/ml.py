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

SLIP = DEFAULT_COSTS.slippage_bps / 10_000
FEE_MKT = TAKER_FEE * 2 + SLIP * 2
FEE_LMT = MAKER_FEE + TAKER_FEE + SLIP * 2


def _load_spot(interval: str) -> pd.DataFrame | None:
    try:
        return store.load_bars("binance_spot", SYMBOL, interval)
    except FileNotFoundError:
        return None


def feature_frame(f: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=f.index)
    close = f["close"]
    atr = f["atr14"].replace(0.0, np.nan)
    out["ret1"] = f["ret1"]
    out["ret3"] = f["ret3"]
    out["ret12"] = close.pct_change(12)
    out["ret48"] = close.pct_change(48)
    out["rsi"] = f["rsi14"]
    out["atr"] = f["atr_pct"]
    out["vwap"] = f["vwap_dist_atr"]
    out["dist_ema20"] = (close - f["ema20"]) / atr
    out["dist_ema50"] = (close - f["ema50"]) / atr
    out["trend4"] = f["trend_4h"]
    out["trend1"] = f["trend_1h"]
    out["vol_z"] = f["vol_z"] if "vol_z" in f else 0.0
    out["trades_z"] = f["trades_z"] if "trades_z" in f else 0.0
    if "ofi_m12" in f.columns:
        out["ofi"] = f["ofi"]
        out["ofi_m3"] = f["ofi_m3"]
        out["ofi_m12"] = f["ofi_m12"]
        out["ofi_z12"] = f["ofi_z12"]
        out["cvd_z"] = f["cvd_z"]
    if "funding_rate" in f.columns:
        out["funding"] = f["funding_rate"]
    if "funding_z" in f.columns:
        out["funding_z"] = f["funding_z"]
    if "basis_z288" in f.columns:
        out["basis_bps"] = f["basis"] * 10000.0
        out["basis_z288"] = f["basis_z288"]
        out["basis_z12"] = f["basis_z12"]
        out["basis_chg_bps"] = f["basis_chg"] * 10000.0
    hour = f.index.tz_convert("Europe/Rome").hour.to_numpy() + f.index.minute / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    dow = f.index.tz_convert("Europe/Rome").dayofweek.to_numpy()
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return out


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype="float64")
    ranks[order] = np.arange(1, len(score) + 1)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 500, lr: float = 0.5):
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(iters):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        grad_w = X.T @ (p - y) / n + l2 * w
        grad_b = float((p - y).mean())
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def _predict(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    z = X @ w + b
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def run_ml(
    interval: str = "5m",
    stop: float = 0.0133,
    horizon: int = 192,
    stride: int = 3,
    rr: float = 2.0,
    out: str | Path | None = None,
) -> dict:
    bars = store.load_bars("binance", SYMBOL, interval).iloc[:-1]
    f = add_features(bars)
    funding = store.load_funding("binance", SYMBOL)
    f = add_basis(f, _load_spot(interval))
    f = add_funding(f, funding)

    close = f["close"].to_numpy("float64")
    high = f["high"].to_numpy("float64")
    low = f["low"].to_numpy("float64")

    # Directional label: does the UP barrier (stop above) get hit before the
    # DOWN barrier? Symmetric race, so the label is a pure direction call.
    base_entries = np.arange(len(f) - horizon, dtype=np.int64)
    fs, ft = barrier_times(close, high, low, base_entries, stop, 1.0, horizon, 1)

    features = feature_frame(f).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    entries = np.arange(500, len(f) - horizon, stride, dtype=np.int64)
    X_all = features.iloc[entries].to_numpy("float64")
    f_s = fs[entries]
    f_t = ft[entries]
    resolved = (f_s <= horizon) | (f_t <= horizon)
    y_all = (f_t < f_s).astype("float64")

    split = int(len(entries) * 0.70)
    tr = resolved.copy()
    tr[split:] = False
    te = resolved.copy()
    te[:split] = False

    Xtr, ytr = X_all[tr], y_all[tr]
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = np.clip((Xtr - mu) / sd, -5, 5)
    Xte = np.clip((X_all[te] - mu) / sd, -5, 5)
    yte = y_all[te]

    w, b = _fit_logistic(Xtr, ytr)
    p_tr = _predict(Xtr, w, b)
    p_te = _predict(Xte, w, b)

    res: dict = {
        "interval": interval,
        "stop": stop,
        "horizon_bars": horizon,
        "horizon_h": horizon * 5 / 60,
        "n_train": int(tr.sum()),
        "n_test": int(te.sum()),
        "base_rate_tr": float(ytr.mean()),
        "base_rate_te": float(yte.mean()),
        "auc_train": _auc(ytr, p_tr),
        "auc_test": _auc(yte, p_te),
        "features": list(features.columns),
    }

    # Does the top decile of predicted P(up) actually resolve up more often?
    q90, q10 = np.quantile(p_te, 0.90), np.quantile(p_te, 0.10)
    top = p_te >= q90
    bot = p_te <= q10
    res["top_decile_up_rate"] = float(yte[top].mean())
    res["bot_decile_up_rate"] = float(yte[bot].mean())
    res["spread"] = res["top_decile_up_rate"] - res["bot_decile_up_rate"]

    # EV in the real barrier scheme (RR>1): recompute barriers with the actual
    # stop/target geometry for the selected test entries.
    lev = max(1, int(min(10.0 / (50.0 * stop), 25)))
    notional = 50.0 * lev
    risk = 10.0
    entry_positions = entries[te]
    for fee_name, fee_rate in (("mkt", FEE_MKT), ("lmt", FEE_LMT)):
        for side, sel, d in (("long_top", top, 1), ("short_bot", bot, -1)):
            sel_entries = entry_positions[sel]
            fs_b, ft_b = barrier_times(close, high, low, sel_entries, stop, rr, horizon, d)
            p_win = float((ft_b < fs_b).mean())
            p_loss = float((fs_b < ft_b).mean())
            timeout = (fs_b > horizon) & (ft_b > horizon)
            p_to = float(timeout.mean())
            if timeout.any():
                avg_to = float((d * (close[sel_entries[timeout] + horizon] / close[sel_entries[timeout]] - 1)).mean())
            else:
                avg_to = 0.0
            gross = p_win * rr - p_loss + p_to * (avg_to / stop)
            ev = gross - notional * fee_rate / risk
            res[f"ev_{side}_{fee_name}"] = float(ev * risk)
            res[f"n_{side}"] = int(sel.sum())
            res[f"p_win_{side}"] = p_win
            res[f"p_timeout_{side}"] = p_to

    print(f"features={len(res['features'])}  n_train={res['n_train']:,}  n_test={res['n_test']:,}")
    print(f"base rate P(up)  train={res['base_rate_tr']:.3f}  test={res['base_rate_te']:.3f}")
    print(f"AUC  train={res['auc_train']:.4f}  test={res['auc_test']:.4f}   <-- il numero che conta")
    print(
        f"decile spread test: top={res['top_decile_up_rate']:.3f} bot={res['bot_decile_up_rate']:.3f} "
        f"spread={res['spread']:.3f}"
    )
    for side in ("long_top", "short_bot"):
        print(f"{side:9s} n={res[f'n_{side}']:,}  ev_mkt={res[f'ev_{side}_mkt']:+.2f}$  ev_lmt={res[f'ev_{side}_lmt']:+.2f}$")

    # Feature weights, sorted by absolute importance.
    wdf = pd.DataFrame({"feature": features.columns, "weight": w}).sort_values("weight", key=np.abs, ascending=False)
    res["weights"] = wdf.to_dict("records")
    print("\npesi (standardizzati, |w| decrescente):")
    print(wdf.head(12).to_string(index=False))

    path = Path(out) if out else REPORTS_DIR / f"ml_{interval}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    import json

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)
    print(f"\nsaved -> {path}")
    return res


def run_ml_walkforward(
    interval: str = "5m",
    stop: float = 0.0133,
    horizon: int = 192,
    stride: int = 12,
    folds: int = 6,
    out: str | Path | None = None,
) -> pd.DataFrame:
    """Expanding-window validation: train on all past blocks, test the next.

    A single 70/30 split can hide regime luck. Here every fold is a genuine
    out-of-sample block; if AUC hovers at 0.50 in most folds, there is no edge.
    """
    bars = store.load_bars("binance", SYMBOL, interval).iloc[:-1]
    f = add_features(bars)
    funding = store.load_funding("binance", SYMBOL)
    f = add_basis(f, _load_spot(interval))
    f = add_funding(f, funding)

    close = f["close"].to_numpy("float64")
    high = f["high"].to_numpy("float64")
    low = f["low"].to_numpy("float64")

    base_entries = np.arange(len(f) - horizon, dtype=np.int64)
    fs, ft = barrier_times(close, high, low, base_entries, stop, 1.0, horizon, 1)

    features = feature_frame(f).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    entries = np.arange(500, len(f) - horizon, stride, dtype=np.int64)
    X_all = features.iloc[entries].to_numpy("float64")
    f_s = fs[entries]
    f_t = ft[entries]
    resolved = (f_s <= horizon) | (f_t <= horizon)
    y_all = (f_t < f_s).astype("float64")

    X_all = X_all[resolved]
    y_all = y_all[resolved]
    n = len(X_all)
    edges = np.linspace(0, n, folds + 2, dtype=int)

    rows = []
    for i in range(1, folds + 1):
        tr = slice(0, edges[i])
        te = slice(edges[i], edges[i + 1])
        Xtr, ytr = X_all[tr], y_all[tr]
        Xte, yte = X_all[te], y_all[te]
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0)
        sd[sd == 0] = 1.0
        Xtr_s = np.clip((Xtr - mu) / sd, -5, 5)
        Xte_s = np.clip((Xte - mu) / sd, -5, 5)
        w, b = _fit_logistic(Xtr_s, ytr)
        p_tr = _predict(Xtr_s, w, b)
        p_te = _predict(Xte_s, w, b)
        q90, q10 = np.quantile(p_te, 0.90), np.quantile(p_te, 0.10)
        top = p_te >= q90
        bot = p_te <= q10
        rows.append(
            {
                "fold": i,
                "n_train": len(ytr),
                "n_test": len(yte),
                "base_rate_tr": float(ytr.mean()),
                "base_rate_te": float(yte.mean()),
                "auc_train": _auc(ytr, p_tr),
                "auc_test": _auc(yte, p_te),
                "spread_test": float(yte[top].mean() - yte[bot].mean()),
            }
        )

    df = pd.DataFrame(rows)
    print(f"\nwalk-forward  interval={interval} stop={stop:.4f} horizon={horizon} bars stride={stride}")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(
        f"\nAUC test: media={df['auc_test'].mean():.4f}  mediana={df['auc_test'].median():.4f}  "
        f"fold>0.52: {(df['auc_test'] > 0.52).sum()}/{len(df)}"
    )
    path = Path(out) if out else REPORTS_DIR / f"mlwf_{interval}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"saved -> {path}")
    return df


def run_ml_backtest(
    interval: str = "5m",
    stop: float = 0.008,
    rr: float = 1.0,
    horizon: int = 48,
    stride: int = 6,
    quantile: float = 0.90,
    entry_modes: tuple[tuple[str, float], ...] = (("market", 0.0), ("limit", 0.0005), ("limit", 0.0015)),
    expiry_bars: int = 4,
    out: str | Path | None = None,
) -> pd.DataFrame:
    """End-to-end: train before the split, then trade the OOS signals with the
    real sequential engine (one position at a time, real limit fills, fees,
    funding). This is the only test that can certify the desk.
    """
    from desk.config import AccountConfig
    from desk.backtest.engine import Backtester, Signal

    bars = store.load_bars("binance", SYMBOL, interval).iloc[:-1]
    f = add_features(bars)
    funding = store.load_funding("binance", SYMBOL)
    f = add_basis(f, _load_spot(interval))
    f = add_funding(f, funding)

    close = f["close"].to_numpy("float64")
    high = f["high"].to_numpy("float64")
    low = f["low"].to_numpy("float64")
    features = feature_frame(f).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)

    split_idx = int(len(f) * 0.70)
    split_ts = f.index[split_idx]

    # ---- train two directional models on pre-split data only
    tr_entries = np.arange(500, split_idx - horizon, stride, dtype=np.int64)
    Xtr_base = features.iloc[tr_entries].to_numpy("float64")
    models: dict[int, tuple[np.ndarray, float, np.ndarray, float]] = {}
    thresholds: dict[int, float] = {}
    aucs: dict[int, float] = {}
    for d in (1, -1):
        fs, ft = barrier_times(close, high, low, tr_entries, stop, rr, horizon, d)
        resolved = (fs <= horizon) | (ft <= horizon)
        X = Xtr_base[resolved]
        y = (ft[resolved] < fs[resolved]).astype("float64")
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        Xs = np.clip((X - mu) / sd, -5, 5)
        w, b = _fit_logistic(Xs, y)
        p = _predict(Xs, w, b)
        models[d] = (mu, sd, w, b)
        thresholds[d] = float(np.quantile(p, quantile))
        aucs[d] = _auc(y, p)

    thr_long, thr_short = thresholds[1], thresholds[-1]

    # ---- predict on every OOS bar and build signals
    pred_entries = np.arange(split_idx, len(f) - 1, stride, dtype=np.int64)
    Xp = features.iloc[pred_entries].to_numpy("float64")

    def prob(d: int) -> np.ndarray:
        mu, sd, w, b = models[d]
        return _predict(np.clip((Xp - mu) / sd, -5, 5), w, b)

    p_long = prob(1)
    p_short = prob(-1)

    signals: list[Signal] = []
    for k, idx in enumerate(pred_entries):
        pl, ps = p_long[k], p_short[k]
        # Thresholds live on different scales (different base rates per side),
        # so compare each probability to its own trigger.
        excess_long = pl - thr_long
        excess_short = ps - thr_short
        if excess_long <= 0 and excess_short <= 0:
            continue
        d = 1 if excess_long >= excess_short else -1
        p = pl if d == 1 else ps
        signals.append(
            Signal(
                ts=f.index[idx],
                direction=d,
                stop_frac=stop,
                rr=rr,
                entry_mode="market",
                max_bars=horizon,
                tag="ml",
                prob=float(p),
            )
        )

    bars_oos = bars.iloc[split_idx:]
    account = AccountConfig(margin_usd=50.0, risk_usd=10.0, max_leverage=25)
    rows = []
    for mode, offset in entry_modes:
        sig = [
            Signal(
                ts=s.ts,
                direction=s.direction,
                stop_frac=s.stop_frac,
                rr=s.rr,
                entry_mode=mode,
                limit_offset=offset,
                expiry_bars=expiry_bars,
                max_bars=s.max_bars,
                tag=s.tag,
                prob=s.prob,
            )
            for s in signals
        ]
        bt = Backtester(bars_oos, funding=funding, account=account, costs=DEFAULT_COSTS)
        res = bt.run(sig)
        m = res.metrics
        rows.append(
            {
                "entry": mode if mode == "market" else f"limit{offset*100:.2f}%",
                "trades": m["trades"],
                "net": m["total_net"],
                "avg": m.get("avg_net", 0.0),
                "win": m.get("win_rate", 0.0),
                "pf": m.get("profit_factor", 0.0),
                "fill_rate": res.fill_rate,
                "avg_lev": m.get("avg_leverage", 0.0),
                "maxdd": m.get("max_drawdown_usd", 0.0),
            }
        )

    df = pd.DataFrame(rows)
    print(f"\nOOS backtest  split={split_ts}  stop={stop:.2%} rr={rr} horizon={horizon} bars")
    print(f"AUC train long={aucs[1]:.4f} short={aucs[-1]:.4f}")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    path = Path(out) if out else REPORTS_DIR / f"mlbt_{interval}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"saved -> {path}")
    return df


def _fit_direction_models(
    Xtr: np.ndarray,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    train_entries: np.ndarray,
    stop: float,
    rr: float,
    horizon: int,
    quantile: float,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]], dict[int, float], dict[int, float]]:
    """Fit one long model and one short model on a given training slice.

    Returns {direction: (mu, sd, w, b)}, the entry thresholds (quantile of the
    model's own training scores) and the in-sample AUCs, for diagnostics.
    """
    models: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    thresholds: dict[int, float] = {}
    aucs: dict[int, float] = {}
    for d in (1, -1):
        fs, ft = barrier_times(close, high, low, train_entries, stop, rr, horizon, d)
        resolved = (fs <= horizon) | (ft <= horizon)
        X = Xtr[resolved]
        y = (ft[resolved] < fs[resolved]).astype("float64")
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        Xs = np.clip((X - mu) / sd, -5, 5)
        w, b = _fit_logistic(Xs, y)
        p = _predict(Xs, w, b)
        models[d] = (mu, sd, w, b)
        thresholds[d] = float(np.quantile(p, quantile))
        aucs[d] = _auc(y, p)
    return models, thresholds, aucs


def run_ml_backtest_walkforward(
    interval: str = "5m",
    stop: float = 0.008,
    rr: float = 1.0,
    horizon: int = 48,
    stride: int = 6,
    quantile: float = 0.90,
    folds: int = 8,
    rolling: int = 2,
    entry_modes: tuple[tuple[str, float], ...] = (("market", 0.0), ("limit", 0.0005), ("limit", 0.0015)),
    expiry_bars: int = 4,
    out: str | Path | None = None,
) -> pd.DataFrame:
    """Walk-forward backtest: retrain the models before each block, then trade
    every block's signals through the real sequential engine.

    Each signal is produced by a model that only saw data before its block, so
    there is no look-ahead. `rolling` = number of previous blocks used for
    training (0 = expanding window). This is the decisive test for the desk.
    """
    from desk.config import AccountConfig
    from desk.backtest.engine import Backtester, Signal

    bars = store.load_bars("binance", SYMBOL, interval).iloc[:-1]
    f = add_features(bars)
    funding = store.load_funding("binance", SYMBOL)
    f = add_basis(f, _load_spot(interval))
    f = add_funding(f, funding)

    close = f["close"].to_numpy("float64")
    high = f["high"].to_numpy("float64")
    low = f["low"].to_numpy("float64")
    features = feature_frame(f).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    n_bars = len(f)

    # Block boundaries over the tradable region (features need a warm-up).
    start_idx = 500
    edges = np.linspace(start_idx, n_bars - horizon, folds + 2, dtype=int)

    signals: list[Signal] = []
    diag = []
    for i in range(2, folds + 2):
        if i >= len(edges) - 1:
            break
        te_start, te_end = int(edges[i]), int(edges[i + 1])
        tr_lo = int(edges[i - rolling]) if rolling > 0 else start_idx
        train_entries = np.arange(tr_lo, te_start - horizon, stride, dtype=np.int64)
        if len(train_entries) < 500:
            continue
        models, thresholds, aucs = _fit_direction_models(
            features.iloc[train_entries].to_numpy("float64"),
            close,
            high,
            low,
            train_entries,
            stop,
            rr,
            horizon,
            quantile,
        )
        pred_entries = np.arange(te_start, min(te_end, n_bars - 1), stride, dtype=np.int64)
        Xp = features.iloc[pred_entries].to_numpy("float64")

        def prob(d: int, Xp: np.ndarray = Xp) -> np.ndarray:
            mu, sd, w, b = models[d]
            return _predict(np.clip((Xp - mu) / sd, -5, 5), w, b)

        p_long = prob(1)
        p_short = prob(-1)
        n_sig = 0
        for k, idx in enumerate(pred_entries):
            excess_long = p_long[k] - thresholds[1]
            excess_short = p_short[k] - thresholds[-1]
            if excess_long <= 0 and excess_short <= 0:
                continue
            d = 1 if excess_long >= excess_short else -1
            p = p_long[k] if d == 1 else p_short[k]
            signals.append(
                Signal(
                    ts=f.index[idx],
                    direction=d,
                    stop_frac=stop,
                    rr=rr,
                    entry_mode="market",
                    max_bars=horizon,
                    tag=f"ml{i}",
                    prob=float(p),
                )
            )
            n_sig += 1
        diag.append(
            {
                "block": i - 1,
                "start": str(f.index[te_start]),
                "end": str(f.index[min(te_end, n_bars - 1) - 1]),
                "n_train": int(len(train_entries)),
                "auc_long": aucs[1],
                "n_signals": n_sig,
            }
        )

    if not signals:
        raise RuntimeError("no signals produced")

    first_idx = int(np.searchsorted(f.index.to_numpy(), signals[0].ts))
    bars_oos = bars.iloc[first_idx:]
    account = AccountConfig(margin_usd=50.0, risk_usd=10.0, max_leverage=25)
    rows = []
    trades_by_label: dict[str, pd.DataFrame] = {}
    for mode, offset in entry_modes:
        sig = [
            Signal(
                ts=s.ts,
                direction=s.direction,
                stop_frac=s.stop_frac,
                rr=s.rr,
                entry_mode=mode,
                limit_offset=offset,
                expiry_bars=expiry_bars,
                max_bars=s.max_bars,
                tag=s.tag,
                prob=s.prob,
            )
            for s in signals
        ]
        bt = Backtester(bars_oos, funding=funding, account=account, costs=DEFAULT_COSTS)
        res = bt.run(sig)
        m = res.metrics
        label = mode if mode == "market" else f"limit{offset*100:.2f}%"
        trades_by_label[label] = res.trades
        rows.append(
            {
                "entry": label,
                "trades": m["trades"],
                "net": m["total_net"],
                "avg": m.get("avg_net", 0.0),
                "win": m.get("win_rate", 0.0),
                "pf": m.get("profit_factor", 0.0),
                "fill_rate": res.fill_rate,
                "avg_lev": m.get("avg_leverage", 0.0),
                "maxdd": m.get("max_drawdown_usd", 0.0),
            }
        )

    df = pd.DataFrame(rows)
    dd = pd.DataFrame(diag)
    print(
        f"\nWF backtest  stop={stop:.2%} rr={rr} horizon={horizon} bars folds={folds} "
        f"rolling={rolling}  signals/trades_dropped={len(signals)}"
    )
    print(dd.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # Per-block consistency: a positive total can hide one lucky block.
    path = Path(out) if out else REPORTS_DIR / f"mlbtwf_{interval}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    per_block = []
    for label, tr in trades_by_label.items():
        if len(tr) == 0:
            continue
        g = tr.groupby("tag")["net"].agg(["count", "sum", "mean"]).reset_index()
        g["entry"] = label
        per_block.append(g)
    if per_block:
        pb = pd.concat(per_block, ignore_index=True)
        pivot = pb.pivot_table(index="tag", columns="entry", values="sum")
        pivot.index = [f"blocco {t.replace('ml', '')}" for t in pivot.index]
        print("\nP&L per blocco (out-of-sample, dollari):")
        print(pivot.to_string(float_format=lambda v: f"{v:+.0f}"))
        best = pivot.iloc[:, -1]
        print(
            f"\nblocchi positivi (entry {pivot.columns[-1]}): "
            f"{int((best > 0).sum())}/{len(best)}"
        )
        pb.to_csv(path.with_name(path.stem + "_blocks.csv"), index=False)

    # Significance of the mean net per trade (is the edge bigger than noise?)
    for label, tr in trades_by_label.items():
        if len(tr) < 30:
            continue
        net = tr["net"].astype(float)
        se = net.std(ddof=1) / np.sqrt(len(net))
        tstat = net.mean() / se if se > 0 else 0.0
        print(
            f"{label}: n={len(net)}  avg={net.mean():+.2f}$  sd={net.std(ddof=1):.2f}  "
            f"t={tstat:+.2f}  win={float((net > 0).mean()):.1%}"
        )

    # Save the middle scenario's trades for inspection / the live desk.
    trade_path = path.with_name(path.stem + "_trades.csv")
    mid = list(trades_by_label)[min(1, len(trades_by_label) - 1)]
    trades_by_label[mid].to_csv(trade_path, index=False)
    print(f"trades ({mid}) -> {trade_path}")

    df.to_csv(path, index=False)
    print(f"saved -> {path}")
    return df


def run_ml_edge(
    interval: str = "5m",
    stop: float = 0.008,
    rr: float = 1.0,
    horizon: int = 48,
    stride: int = 6,
    folds: int = 6,
    quantile: float = 0.90,
    rolling: int = 0,
    out: str | Path | None = None,
) -> pd.DataFrame:
    """Per-fold EV of trading the top-quantile of the model's own prediction.

    The model is trained to predict the exact barrier outcome we would trade
    (target before stop for that rr/horizon). The threshold is fixed from the
    train set only. EV uses real costs + the realised barrier outcome.
    """
    bars = store.load_bars("binance", SYMBOL, interval).iloc[:-1]
    f = add_features(bars)
    funding = store.load_funding("binance", SYMBOL)
    f = add_basis(f, _load_spot(interval))
    f = add_funding(f, funding)

    close = f["close"].to_numpy("float64")
    high = f["high"].to_numpy("float64")
    low = f["low"].to_numpy("float64")
    features = feature_frame(f).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    entries = np.arange(500, len(f) - horizon, stride, dtype=np.int64)
    X_base = features.iloc[entries].to_numpy("float64")

    lev = max(1, int(min(10.0 / (50.0 * stop), 25)))
    notional = 50.0 * lev
    risk = 10.0
    h_mkt = notional * FEE_MKT / risk
    h_lmt = notional * FEE_LMT / risk
    h_mm = notional * (MAKER_FEE * 2) / risk

    rows = []
    for d, label in ((1, "long"), (-1, "short")):
        fs, ft = barrier_times(close, high, low, entries, stop, rr, horizon, d)
        resolved = (fs <= horizon) | (ft <= horizon)
        X = X_base[resolved]
        y = (ft[resolved] < fs[resolved]).astype("float64")
        f_s = fs[resolved]
        f_t = ft[resolved]
        ent = entries[resolved]
        n = len(y)
        edges = np.linspace(0, n, folds + 2, dtype=int)
        for i in range(1, folds + 1):
            tr_start = edges[max(0, i - rolling)] if rolling > 0 else 0
            tr = slice(tr_start, edges[i])
            te = slice(edges[i], edges[i + 1])
            Xtr, ytr = X[tr], y[tr]
            mu = Xtr.mean(axis=0)
            sd = Xtr.std(axis=0)
            sd[sd == 0] = 1.0
            Xtr_s = np.clip((Xtr - mu) / sd, -5, 5)
            Xte_s = np.clip((X[te] - mu) / sd, -5, 5)
            w, b = _fit_logistic(Xtr_s, ytr)
            p_tr = _predict(Xtr_s, w, b)
            p_te = _predict(Xte_s, w, b)
            thr = float(np.quantile(p_tr, quantile))
            sel = p_te >= thr
            if sel.sum() < 20:
                continue
            fs_s, ft_s, ent_s = f_s[te][sel], f_t[te][sel], ent[te][sel]
            p_win = float((ft_s < fs_s).mean())
            p_loss = float((fs_s < ft_s).mean())
            to = (fs_s > horizon) & (ft_s > horizon)
            p_to = float(to.mean())
            avg_to = (
                float((d * (close[ent_s[to] + horizon] / close[ent_s[to]] - 1)).mean())
                if to.any()
                else 0.0
            )
            gross = p_win * rr - p_loss + p_to * (avg_to / stop)
            rows.append(
                {
                    "side": label,
                    "fold": i,
                    "n": int(sel.sum()),
                    "p_win": p_win,
                    "p_loss": p_loss,
                    "p_timeout": p_to,
                    "gross": gross,
                    "ev_mkt": (gross - h_mkt) * risk,
                    "ev_lmt": (gross - h_lmt) * risk,
                    "ev_mm": (gross - h_mm) * risk,
                }
            )

    df = pd.DataFrame(rows)
    print(
        f"\nML edge  interval={interval} stop={stop:.4f} rr={rr} horizon={horizon} bars "
        f"q={quantile:.2f}  lev={lev}x  hurdle mkt={h_mkt:.1%} lmt={h_lmt:.1%} mm={h_mm:.1%}  rolling={rolling}"
    )
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for side in ("long", "short"):
        g = df[df.side == side]
        if len(g):
            print(
                f"  {side}: ev_mm medio={g.ev_mm.mean():+.2f}$  fold positivi={int((g.ev_mm > 0).sum())}/{len(g)}"
            )
    path = Path(out) if out else REPORTS_DIR / f"mledge_{interval}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"saved -> {path}")
    return df
