# Desk BTC — Hyperliquid perp

Una sola configurazione, quella che ha superato il backtest walk-forward:
**5m, stop 1,5%, target 2R (4%), orizzonte 24h, segnale ogni 2 ore,
entry limite a 0,05% dal mid, valido 20 minuti.**

## Numeri del backtest (out-of-sample, 2023-02 → 2026-12)

| metrica | valore |
|---|---|
| trade | 602 |
| netto | **+680,41 $** |
| medio | +1,13 $/trade (+0,11R) |
| win rate | 44,7% (26% target, 44% stop, 30% timeout) |
| t-stat | +2,26 |
| max drawdown | −239,11 $ |
| blocchi positivi | 6/7 |
| fill rate dell'ordine limite | 82% |

Controlli:
- **sempre long** con la stessa geometria: −669 $ → il profitto non è drift di BTC.
- **sempre short**: −759 $.
- parametri vicini (stop 2% e 2,5%, quantile 0,90): tutti positivi.
- **fragilità nota**: con finestra di training a 3 blocchi il netto scende a +119 $
  (t=0,44) e con segnali ogni ora a +391 $ (t=1,16). L'edge è reale ma sottile:
  aspettati drawdown anche di 20-25R prima di nuovi massimi.

Report completi: `reports/wf_s15.csv`, `reports/wf_s15_blocks.csv`,
`reports/wf_s15_trades.csv`.

## Setup

```powershell
# 1. dati freschi + modello (400 giorni di storia, ~19k campioni)
.venv\Scripts\desk.exe train-core

# 2. stato del desk (score vs soglie)
.venv\Scripts\desk.exe status

# 3. prova della card senza inviare nulla
.venv\Scripts\desk.exe live --once --force --paper
```

## Telegram

1. Crea un bot con @BotFather → ottieni il token.
2. Scrivigli un messaggio, poi apri
   `https://api.telegram.org/bot<TOKEN>/getUpdates` e leggi `chat.id`.
3. Copia `.env.example` in `.env` e inserisci i due valori.

```powershell
Copy-Item .env.example .env
notepad .env
.venv\Scripts\desk.exe status --send   # messaggio di prova
```

## Registro operativo

Il desk non manda segnali a raffica: tiene **una posizione alla volta**, come nel
backtest. Per ogni segnale segue il ciclo completo e ti scrive:

- **RIEMPITO** quando il limite viene toccato (entry, stop, target reali);
- **CHIUSO** con esito in dollari e R, più il cumulato da quando gira;
- **non riempito** se il limite scade dopo 20 minuti.

Il registro vive in `data/live/ledger.json` e il riepilogo compare in
`desk status`. Fills ed exit sono valutati sulle candele Binance (stessa fonte
del modello); l'esecuzione reale su Hyperliquid può differire di pochi dollari.

## Operatività

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_live.ps1
```

Il loop controlla a ogni chiusura di barra 5m, decide solo sulle barre che aprono
a ora pari (griglia 2h) e manda la card quando il modello supera la soglia del
95° percentile. Se il modello è più vecchio di 7 giorni si riaddestra da solo.

**Regole di esecuzione della card**

- L'ordine è **limite** a 0,05% sotto (long) o sopra (short) il mid.
- Se non viene riempito entro l'orario indicato, **annullalo**: non inseguire.
- Al fill imposta subito stop e target: non spostare lo stop.
- Size: margine 50 $, leva 13x, size indicata in BTC, rischio max 9,75 $.
- Se la card mostra una leva oltre 15x, dimezza il margine.

## Cosa NON è

- Non è una macchina da soldi: +0,11R per trade significa ~16 $/mese attesi
  con 14 segnali al mese, con drawdown di 240 $ già visti in backtest.
- La "probabilità" mostrata è lo score del modello, **non** una probabilità
  calibrata: nel test il quintile più convinto rende meno del quintile basso.
  Il numero affidabile è lo storico 26/44/30.
- Funding, basis e proxy liquidazioni non hanno aggiunto edge misurabile
  (AUC 0,5438 vs 0,5427): il segnale è price + order flow + funding.
