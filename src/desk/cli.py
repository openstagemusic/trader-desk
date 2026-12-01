from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from desk.backtest.engine import Backtester
from desk.config import DEFAULT_ACCOUNT, DEFAULT_COSTS, HL_COIN, REPORTS_DIR, SYMBOL
from desk.data import binance, hyperliquid, store


def _start_ms(value: str) -> int:
    return int(pd.Timestamp(value, tz="UTC").timestamp() * 1000)


def cmd_download(args: argparse.Namespace) -> None:
    intervals = [i.strip() for i in args.intervals.split(",") if i.strip()]
    start_ms = _start_ms(args.start)
    if args.source == "binance":
        for interval in intervals:
            df = binance.fetch_klines(args.symbol, interval, start_ms)
            path = store.save_bars(df, "binance", args.symbol, interval)
            print(f"binance {interval}: {len(df):,} bars -> {path}")
        funding = binance.fetch_funding(args.symbol, start_ms)
        path = store.save_funding(funding, "binance", args.symbol)
        print(f"binance funding: {len(funding):,} points -> {path}")
    elif args.source == "binance_spot":
        for interval in intervals:
            df = binance.fetch_spot_klines(args.symbol, interval, start_ms)
            path = store.save_bars(df, "binance_spot", args.symbol, interval)
            print(f"binance_spot {interval}: {len(df):,} bars -> {path}")
    else:
        now = int(time.time() * 1000)
        for interval in intervals:
            step = hyperliquid._INTERVAL_MS[interval]
            start = now - 4_999 * step
            df = hyperliquid.fetch_candles(HL_COIN, interval, start, now)
            path = store.save_bars(df, "hyperliquid", HL_COIN, interval)
            print(f"hyperliquid {interval}: {len(df):,} bars -> {path}")


def cmd_backtest(args: argparse.Namespace) -> None:
    from desk.strategies.align import align_trend
    from desk.strategies.trend import donchian_breakout, trend_pullback

    bars = store.load_bars("binance", SYMBOL, args.interval).iloc[:-1]
    funding = store.load_funding("binance", SYMBOL)
    if args.strategy == "trend_pullback":
        signals = trend_pullback(bars, rr=args.rr)
    elif args.strategy == "donchian":
        signals = donchian_breakout(bars, rr=args.rr, limit_offset=args.limit_offset)
    elif args.strategy == "align":
        signals = align_trend(
            bars,
            direction=-1 if args.direction == "short" else 1,
            stop_frac=args.stop,
            rr=args.rr,
            max_bars=args.max_bars,
        )
    else:
        raise SystemExit(f"unknown strategy {args.strategy}")

    bt = Backtester(bars, funding=funding, account=DEFAULT_ACCOUNT, costs=DEFAULT_COSTS)
    result = bt.run(signals)
    metrics = result.metrics
    clean = {k: (None if isinstance(v, float) and v == float("inf") else v) for k, v in metrics.items()}
    print(json.dumps(clean, indent=2, default=float))

    REPORTS_DIR.mkdir(exist_ok=True)
    if not result.trades.empty:
        out = REPORTS_DIR / f"trades_{args.strategy}_{args.interval}.csv"
        result.trades.to_csv(out, index=False)
        print(f"trades -> {out}")


def cmd_research(args: argparse.Namespace) -> None:
    from desk.research.base_rates import run_research

    run_research(interval=args.interval, stride=args.stride, out=args.out)


def cmd_structure(args: argparse.Namespace) -> None:
    from desk.research.structure import run_structure

    run_structure(interval=args.interval, stride=args.stride, out=args.out)


def cmd_grid(args: argparse.Namespace) -> None:
    from desk.research.grid import run_grid

    run_grid(
        interval=args.interval,
        stride=args.stride,
        margin_usd=args.margin,
        risk_usd=args.risk,
        out=args.out,
    )


def cmd_walkforward(args: argparse.Namespace) -> None:
    from desk.research.walkforward import run_walkforward

    run_walkforward(interval=args.interval, out=args.out)


def cmd_ml(args: argparse.Namespace) -> None:
    from desk.research.ml import run_ml

    run_ml(
        interval=args.interval,
        stop=args.stop,
        horizon=args.horizon,
        stride=args.stride,
        rr=args.rr,
        out=args.out,
    )


def cmd_mlwf(args: argparse.Namespace) -> None:
    from desk.research.ml import run_ml_walkforward

    run_ml_walkforward(
        interval=args.interval,
        stop=args.stop,
        horizon=args.horizon,
        stride=args.stride,
        folds=args.folds,
        out=args.out,
    )


def cmd_mledge(args: argparse.Namespace) -> None:
    from desk.research.ml import run_ml_edge

    run_ml_edge(
        interval=args.interval,
        stop=args.stop,
        rr=args.rr,
        horizon=args.horizon,
        stride=args.stride,
        folds=args.folds,
        quantile=args.quantile,
        rolling=args.rolling,
        out=args.out,
    )


def cmd_mlbt(args: argparse.Namespace) -> None:
    from desk.research.ml import run_ml_backtest

    run_ml_backtest(
        interval=args.interval,
        stop=args.stop,
        rr=args.rr,
        horizon=args.horizon,
        stride=args.stride,
        quantile=args.quantile,
        expiry_bars=args.expiry_bars,
        out=args.out,
    )


def cmd_mlbtwf(args: argparse.Namespace) -> None:
    from desk.research.ml import run_ml_backtest_walkforward

    run_ml_backtest_walkforward(
        interval=args.interval,
        stop=args.stop,
        rr=args.rr,
        horizon=args.horizon,
        stride=args.stride,
        quantile=args.quantile,
        folds=args.folds,
        rolling=args.rolling,
        expiry_bars=args.expiry_bars,
        out=args.out,
    )


def cmd_tick(args: argparse.Namespace) -> None:
    from desk.live.tick import tick

    tick(
        model_path=args.model,
        ledger_path=args.ledger,
        paper=args.paper,
        days=args.days,
    )


def cmd_status(args: argparse.Namespace) -> None:
    from desk.live.core import build_frame, load_model, score_frame
    from desk.live import track
    from desk import notify

    model = load_model()
    f = build_frame()
    p_long, p_short = score_frame(f, model)
    thr_l = float(model["threshold"]["1"])
    thr_s = float(model["threshold"]["-1"])
    sl, ss = float(p_long.iloc[-1]), float(p_short.iloc[-1])
    active = max(sl - thr_l, ss - thr_s) > 0

    created = pd.Timestamp(model["created_at"])
    age_h = (pd.Timestamp.now(tz="UTC") - created).total_seconds() / 3600.0
    ledger = track.load_ledger()
    sig = ledger.get("signal")
    if sig:
        opened = (
            f"{sig['signal_ts'][:16]}  {'LONG' if sig['direction'] == 1 else 'SHORT'} "
            f"limite {sig['limit']:.1f}"
        )
    else:
        opened = "nessuna posizione"
    text = (
        f"<b>DESK BTC - stato</b>\n"
        f"modello: {model['train_start'][:10]} -> {model['train_end'][:10]}  "
        f"({model['n_train']:,} campioni, {age_h:.0f}h fa)\n"
        f"barra chiusa: {f.index[-1].strftime('%d/%m %H:%M')} UTC\n\n"
        f"long  {sl:.3f}  (soglia {thr_l:.3f})\n"
        f"short {ss:.3f}  (soglia {thr_s:.3f})\n\n"
        f"<b>{'SEGNALE ATTIVO' if active else 'NON TRADARE'}</b>\n"
        f"posizione: {opened}\n"
        f"registro: {track.summary(ledger)}"
    )
    _print_card(text)
    if args.send:
        notify.send(text, token=args.token, chat_id=args.chat)
        print("inviato su Telegram")


def cmd_train_core(args: argparse.Namespace) -> None:
    from desk.live.core import refresh_market_data, train_core

    if not args.no_refresh:
        refresh_market_data()
    train_core(days=args.days)


def _print_card(text: str) -> None:
    import re

    print(re.sub(r"<[^>]+>", "", text))


def cmd_live(args: argparse.Namespace) -> None:
    from desk import notify
    from desk.data import store
    from desk.live import track
    from desk.live.core import decide, format_card, refresh_market_data
    from desk.config import SYMBOL

    ledger = track.load_ledger()

    def send(text: str) -> None:
        _print_card(text)
        if notify.configured() or (args.token and args.chat):
            try:
                notify.send(text, token=args.token, chat_id=args.chat)
                print("inviato su Telegram")
            except Exception as exc:  # noqa: BLE001 - the ledger must survive delivery errors
                print(f"invio Telegram fallito: {exc}")
        else:
            print("Telegram non configurato: messaggio solo a schermo")

    def manage() -> None:
        """Follow the open signal: fill, stop, target, timeout."""
        sig = ledger.get("signal")
        if not sig:
            return
        bars = store.load_bars("binance", SYMBOL, "5m").iloc[:-1]
        funding = store.load_funding("binance", SYMBOL)
        ev = track.evaluate(sig, bars, funding)
        if ev["state"] == "closed":
            trade = ev["trade"]
            ledger["history"].append(trade)
            send(track.format_close(trade, ledger["history"]))
            ledger["signal"] = None
            track.save_ledger(ledger)
        elif ev["state"] == "unfilled":
            send(track.format_unfilled(sig))
            ledger["signal"] = None
            track.save_ledger(ledger)
        elif ev["state"] == "open" and not sig.get("fill_announced"):
            send(track.format_fill(ev["trade"], sig.get("score")))
            sig["fill_announced"] = True
            sig["entry_px"] = float(ev["trade"]["entry_px"])
            track.save_ledger(ledger)

    def publish(force: bool) -> None:
        if ledger.get("signal"):
            print("posizione o ordine in corso: nessun nuovo segnale")
            return
        dec = decide(force=force)
        if dec is None:
            print("nessun segnale su questa barra")
            return
        send(format_card(dec, paper=args.paper))
        ledger["signal"] = {
            "signal_ts": dec.ts.isoformat(),
            "direction": dec.direction,
            "limit": dec.limit,
            "stop": dec.stop,
            "target": dec.target,
            "score": dec.score,
            "fill_announced": False,
        }
        track.save_ledger(ledger)

    refresh_market_data()
    if args.once:
        manage()
        publish(force=args.force)
        return

    import time

    from desk.live.core import LIVE_DIR, InstanceLock, load_model, train_core

    def ensure_fresh_model() -> None:
        try:
            created = pd.Timestamp(load_model()["created_at"])
        except FileNotFoundError:
            created = pd.Timestamp("2000-01-01", tz="UTC")
        age_days = (pd.Timestamp.now(tz="UTC") - created).total_seconds() / 86_400
        if age_days >= 7:
            print(f"modello vecchio ({age_days:.1f} giorni): riaddestro")
            refresh_market_data()
            train_core()

    with InstanceLock(LIVE_DIR / "desk.pid"):
        ensure_fresh_model()
        last_maintenance = pd.Timestamp.now(tz="UTC")
        print("desk live avviato - controllo a ogni chiusura di barra 5m (slot ogni 2h)")
        while True:
            now = pd.Timestamp.now(tz="UTC")
            wake = now.floor("5min") + pd.Timedelta(minutes=5, seconds=15)
            time.sleep(max(1.0, (wake - now).total_seconds()))
            try:
                if (pd.Timestamp.now(tz="UTC") - last_maintenance) > pd.Timedelta(hours=6):
                    ensure_fresh_model()
                    last_maintenance = pd.Timestamp.now(tz="UTC")
                refresh_market_data()
                manage()
                publish(force=False)
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                print(f"errore nel ciclo: {exc}")


def _load_env() -> None:
    """Load KEY=VALUE pairs from the project .env, without overriding real env vars."""
    import os

    from desk.config import PROJECT_ROOT

    path = PROJECT_ROOT / ".env"
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main(argv: list[str] | None = None) -> None:
    _load_env()
    parser = argparse.ArgumentParser(prog="desk", description="BTC intraday decision desk")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="download historical data")
    dl.add_argument("--source", choices=["binance", "binance_spot", "hyperliquid"], default="binance")
    dl.add_argument("--symbol", default=SYMBOL)
    dl.add_argument("--intervals", default="5m")
    dl.add_argument("--start", default="2022-01-01")
    dl.set_defaults(func=cmd_download)

    bt = sub.add_parser("backtest", help="run a strategy on stored data")
    bt.add_argument("--strategy", choices=["trend_pullback", "donchian", "align"], default="trend_pullback")
    bt.add_argument("--interval", default="5m")
    bt.add_argument("--rr", type=float, default=2.0)
    bt.add_argument("--limit-offset", type=float, default=0.0)
    bt.add_argument("--direction", choices=["long", "short"], default="short")
    bt.add_argument("--stop", type=float, default=0.0125)
    bt.add_argument("--max-bars", type=int, default=192)
    bt.set_defaults(func=cmd_backtest)

    rs = sub.add_parser("research", help="base-rate / barrier research")
    rs.add_argument("--interval", default="5m")
    rs.add_argument("--stride", type=int, default=3)
    rs.add_argument("--out", default=str(REPORTS_DIR / "base_rates.csv"))
    rs.set_defaults(func=cmd_research)

    st = sub.add_parser("structure", help="structural sweep: stop width vs fee hurdle")
    st.add_argument("--interval", default="5m")
    st.add_argument("--stride", type=int, default=8)
    st.add_argument("--out", default=str(REPORTS_DIR / "structure.csv"))
    st.set_defaults(func=cmd_structure)

    gr = sub.add_parser("grid", help="full EV grid with train/test gate for a margin/risk profile")
    gr.add_argument("--interval", default="5m")
    gr.add_argument("--stride", type=int, default=8)
    gr.add_argument("--margin", type=float, default=50.0)
    gr.add_argument("--risk", type=float, default=10.0)
    gr.add_argument("--out", default=None)
    gr.set_defaults(func=cmd_grid)

    wf = sub.add_parser("walkforward", help="sequential backtest grid for the align strategy")
    wf.add_argument("--interval", default="5m")
    wf.add_argument("--out", default=None)
    wf.set_defaults(func=cmd_walkforward)

    ml = sub.add_parser("ml", help="logistic edge probe on all features incl. order flow")
    ml.add_argument("--interval", default="5m")
    ml.add_argument("--stop", type=float, default=0.0133)
    ml.add_argument("--horizon", type=int, default=192)
    ml.add_argument("--stride", type=int, default=3)
    ml.add_argument("--rr", type=float, default=2.0)
    ml.add_argument("--out", default=None)
    ml.set_defaults(func=cmd_ml)

    mlw = sub.add_parser("mlwf", help="walk-forward validation of the ML edge probe")
    mlw.add_argument("--interval", default="5m")
    mlw.add_argument("--stop", type=float, default=0.0133)
    mlw.add_argument("--horizon", type=int, default=192)
    mlw.add_argument("--stride", type=int, default=12)
    mlw.add_argument("--folds", type=int, default=6)
    mlw.add_argument("--out", default=None)
    mlw.set_defaults(func=cmd_mlwf)

    mle = sub.add_parser("mledge", help="per-fold EV of trading the ML top decile")
    mle.add_argument("--interval", default="5m")
    mle.add_argument("--stop", type=float, default=0.008)
    mle.add_argument("--rr", type=float, default=1.0)
    mle.add_argument("--horizon", type=int, default=48)
    mle.add_argument("--stride", type=int, default=6)
    mle.add_argument("--folds", type=int, default=6)
    mle.add_argument("--quantile", type=float, default=0.90)
    mle.add_argument("--rolling", type=int, default=0, help="train on the last N blocks (0 = expanding)")
    mle.add_argument("--out", default=None)
    mle.set_defaults(func=cmd_mledge)

    mlb = sub.add_parser("mlbt", help="end-to-end OOS backtest of ML signals on the real engine")
    mlb.add_argument("--interval", default="5m")
    mlb.add_argument("--stop", type=float, default=0.008)
    mlb.add_argument("--rr", type=float, default=1.0)
    mlb.add_argument("--horizon", type=int, default=48)
    mlb.add_argument("--stride", type=int, default=6)
    mlb.add_argument("--quantile", type=float, default=0.90)
    mlb.add_argument("--expiry-bars", type=int, default=4)
    mlb.add_argument("--out", default=None)
    mlb.set_defaults(func=cmd_mlbt)

    mlwbt = sub.add_parser("mlbtwf", help="walk-forward retrained end-to-end backtest")
    mlwbt.add_argument("--interval", default="5m")
    mlwbt.add_argument("--stop", type=float, default=0.008)
    mlwbt.add_argument("--rr", type=float, default=1.0)
    mlwbt.add_argument("--horizon", type=int, default=48)
    mlwbt.add_argument("--stride", type=int, default=6)
    mlwbt.add_argument("--quantile", type=float, default=0.90)
    mlwbt.add_argument("--folds", type=int, default=8)
    mlwbt.add_argument("--rolling", type=int, default=2)
    mlwbt.add_argument("--expiry-bars", type=int, default=4)
    mlwbt.add_argument("--out", default=None)
    mlwbt.set_defaults(func=cmd_mlbtwf)

    tr = sub.add_parser("train-core", help="train the live core model on recent history")
    tr.add_argument("--days", type=int, default=None)
    tr.add_argument("--no-refresh", action="store_true")
    tr.set_defaults(func=cmd_train_core)

    tk = sub.add_parser("tick", help="one stateless cycle (scheduled runners / GitHub Actions)")
    tk.add_argument("--model", default="model.json")
    tk.add_argument("--ledger", default="state/ledger.json")
    tk.add_argument("--paper", action="store_true")
    tk.add_argument("--days", type=int, default=45)
    tk.set_defaults(func=cmd_tick)

    st = sub.add_parser("status", help="current scores vs thresholds")
    st.add_argument("--send", action="store_true")
    st.add_argument("--token", default=None)
    st.add_argument("--chat", default=None)
    st.set_defaults(func=cmd_status)

    lv = sub.add_parser("live", help="run the live decision desk")
    lv.add_argument("--once", action="store_true", help="one decision now, then exit")
    lv.add_argument("--force", action="store_true", help="evaluate even outside the 2h slot")
    lv.add_argument("--paper", action="store_true", help="label the card as PAPER")
    lv.add_argument("--token", default=None)
    lv.add_argument("--chat", default=None)
    lv.set_defaults(func=cmd_live)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
