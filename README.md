# ML Meta-Labeling Trading Bot

Meta-labeling bot for MetaTrader 5: a rule-based primary signal (mean-reversion on H4/H1)
is filtered by an ML ensemble that estimates the probability the trade will reach TP
before SL. Trades open only when the calibrated probability exceeds a validated threshold.

**Status: educational project, running on a demo account. Not investment advice.**

`[English](README.md) | [Русский](README_RU.md)`

## How it works

1. **Primary signal.** Z-score (20 bars) + RSI(14) extremes define direction:
   Z < -1.6 & RSI < 35 -> buy; Z > 1.6 & RSI > 65 -> sell.
2. **Meta-labeling (Lopez de Prado).** Features describe the quality of the signal
   context (|Z|, distance of RSI from 50, trend alignment, volatility ratio, candle body
   alignment, hour of day, symbol code). A LightGBM + CatBoost ensemble estimates
   the probability that the trade reaches TP before SL.
3. **Calibration & threshold.** Platt scaling on a separate calibration window makes
   `predict_proba` a true probability; the decision threshold is selected on the same
   window and validated on a hold-out test window (Brier, AUC, win-rate at threshold).
4. **Purged time split.** Train / calib / test windows are separated by a time gap
   larger than the trade horizon, so there is no leakage between windows.
5. **H1 confirmation filter.** H4 signals require the H1 trend to align with the signal
   (strength >= 0.30 ATR) and the H1 RSI not to be in an extreme against the direction.
   Rejected signals are logged as `SKIP_H1`.
6. **Risk engine.** Risk per trade (0.75% of balance), currency exposure limits computed
   from actual SL distances, margin cap, spread guards (share of ATR + 2x median filter),
   cooldown after position close, timeout close at (horizon+1) bars - 5 min.

## Two timeframes from one config

Run two independent instances from the same codebase:

```bash
python src/main.py --tf H4   # default instance
python src/main.py --tf H1   # second instance
```

| Parameter | H4 | H1 |
|---|---|---|
| horizon_bars | 6 (24 h) | 8 (8 h) |
| purge_bars | 7 | 9 |
| bars_to_load | 1500 | 6000 |
| tp_mult | 1.5 | 2.0 |
| max_spread_atr_ratio | 0.15 | 0.25 |
| cooldown_hours | 8 | 2 |
| min_train_events | 250 | 400 |
| magic number | 20261118 | 20261119 |

Each instance uses its own magic number, log folder (`logs/H4`, `logs/H1`),
trained models, calibrator and threshold.

## Project structure

```
configs/tf_config.py      # all constants + TF_CONFIG (horizons, purge, cooldown, magic, paths)
src/features.py           # build_features - one feature builder for both TFs
src/events.py             # event extraction with SL/TP barriers + event persistence
src/model.py              # purged split, ensemble, Platt calibration, threshold, retraining
src/risk_engine.py        # currency exposure from actual SL, margin, spread guards
src/mt5_connector.py      # MT5 init, orders, timeout close
src/logging_utils.py      # log_event with daily rotation and TF prefix
src/main.py               # CLI (--tf H4|H1) and the main loop
```

## Installation

```bash
pip install -r requirements.txt
```

Requires MetaTrader 5 terminal installed and running (Windows).

## Limitations

- Sample sizes are small (calibration on ~37 events): AUC and win-rate figures are noisy
  until the 250+ event window fills up. Treat them as smoke tests, not evidence of edge.
- All parameters must be tuned by walk-forward on history only - never by live results.
- The bot is a portfolio/learning project: demo account only, real-money use is at your own risk.
- MetaTrader5 python API works on Windows; no support for other platforms is provided.
