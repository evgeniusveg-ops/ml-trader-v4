# -*- coding: utf-8 -*-
"""
ML Meta-Labeling Bot v4 — точка входа.

Запуск:  python -m src.main --tf H4
         python -m src.main --tf H1

Модули:
  configs/tf_config.py  — константы и TF_CONFIG
  src/features.py       — признаки + H1-подтверждение
  src/events.py         — события и их персистенция
  src/model.py          — purged-обучение, калибровка, порог
  src.risk_engine.py    — гварды, лот, валютная экспозиция
  src/mt5_connector.py  — ордера и таймаут-закрытие

ВАЖНО: параметры подгоняйте только walk-forward'ом на истории,
а не по результатам живого прогона.
"""
import argparse
import os
import sys
import time
import warnings
from datetime import datetime, timezone

# Косметика: на части систем Windows joblib/loky не может посчитать число
# физических ядер (нет wmic) и печатает предупреждение с трейсбеком.
# Задаём значение явно ДО импорта joblib/loky — детекция не запускается вовсе.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
warnings.filterwarnings("ignore",
                        message="Could not find the number of physical cores")

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import MetaTrader5 as mt5

from configs.tf_config import (SYMBOLS, SYMBOL_CODES, META_FEATURES,
                               RETRAIN_HOURS, RETRAIN_RETRY_SEC,
                               H1_BARS_TO_LOAD, H1_MIN_BARS, H1_FAIL_OPEN,
                               TF_CONFIG)
from src.logging_utils import log_event
from src.features import build_features, h1_confirmation
from src.events import (extract_historical_events, persist_events,
                        load_events_history, sanitize_events)
from src.model import retrain_meta_models, ensemble_raw_proba, apply_calibration
import src.model as model_state
from src.risk_engine import LAST_CLOSE_TIME
from src.mt5_connector import (initialize, shutdown, copy_rates, send_order,
                               manage_positions, position_timeout_sec, TF_MT5)


def run_bot(tf_name):
    cfg = TF_CONFIG[tf_name]
    tf = TF_MT5[tf_name]
    bars_to_load = cfg["bars_to_load"]
    horizon = cfg["horizon_bars"]
    timeout_sec = position_timeout_sec(cfg)
    events_file = os.path.join(cfg["log_dir"], "events_history.csv")
    cooldown_sec = cfg["cooldown_hours"] * 3600

    # Подтверждающий ТФ управляется конфигом: H4 -> H1, H1 -> отключён.
    confirm_tf_name = "H1" if cfg["h1_confirm"] else None

    if not initialize(SYMBOLS):
        return

    lgb_meta, cat_meta = None, None
    last_train_time = 0.0
    last_attempt_time = 0.0
    last_bar_time = {sym: None for sym in SYMBOLS}

    log_event("SYSTEM", "START",
              "Бот v4 запущен: ТФ=%s, horizon=%d бар, timeout=%d ч, "
              "подтверждение=%s, символы: %s"
              % (tf_name, horizon, timeout_sec // 3600, confirm_tf_name, list(SYMBOLS)),
              log_dir=cfg["log_dir"])

    try:
        # Прогрев H1: терминал синхронизирует часовые бары по запросу.
        # До синхронизации сигналы по символу будут блокироваться "0 баров".
        if confirm_tf_name == "H1":
            for sym in SYMBOLS:
                try:
                    mt5.symbol_select(sym, True)
                except Exception:
                    pass
            h1_counts = {}
            warm_ready = False
            for attempt in range(1, 31):  # до 5 минут (30 x 10 c)
                h1_counts = {}
                for sym in SYMBOLS:
                    r = copy_rates(sym, TF_MT5["H1"], 0, H1_BARS_TO_LOAD)
                    h1_counts[sym] = 0 if r is None else len(r)
                missing = [s for s in SYMBOLS if h1_counts[s] < H1_MIN_BARS]
                if not missing:
                    warm_ready = True
                    break
                if attempt == 1 or attempt % 6 == 0:
                    log_event("SYSTEM", "WARMUP_H1",
                              "Ждём синхронизацию H1 (попытка %d/30): %s"
                              % (attempt,
                                 ", ".join("%s=%d" % (s, h1_counts[s])
                                           for s in SYMBOLS)),
                              log_dir=cfg["log_dir"])
                time.sleep(10)
            status = ", ".join("%s=%d" % (s, h1_counts[s]) for s in SYMBOLS)
            if warm_ready:
                log_event("SYSTEM", "WARMUP_H1",
                          "H1-история готова по всем символам: %s" % status,
                          log_dir=cfg["log_dir"])
            else:
                log_event("SYSTEM", "WARMUP_H1",
                          "H1 не готова за 5 минут, продолжаем: %s "
                          "(сигналы по отстающим символам будут "
                          "блокироваться до синхронизации)" % status,
                          log_dir=cfg["log_dir"])

        while True:
            now_ts = datetime.now(timezone.utc).timestamp()

            # 1. Ежедневное переобучение (purge-split, калибровка, валидация)
            need_retrain = ((now_ts - last_train_time) >= RETRAIN_HOURS * 3600
                            or lgb_meta is None)
            can_retry = (now_ts - last_attempt_time) >= RETRAIN_RETRY_SEC
            if need_retrain and can_retry:
                last_attempt_time = now_ts
                new_ev = []
                for sym, scfg in SYMBOLS.items():
                    rates = copy_rates(sym, tf, 1, bars_to_load)
                    if rates is None or len(rates) < 200:
                        continue
                    df = build_features(rates)
                    if df is None or df.empty:
                        continue
                    # отрезаем хвост, чей исход ещё не определён (purge-бары)
                    ev = extract_historical_events(df.iloc[:-(cfg["purge_bars"])], sym,
                                                   scfg["spread"], horizon=horizon,
                                                   sl_mult=cfg["sl_mult"],
                                                   tp_mult=cfg["tp_mult"])
                    if ev is not None and not ev.empty:
                        new_ev.append(ev)

                hist = load_events_history(events_file, cfg["log_dir"])
                if new_ev:
                    parts = [f for f in ([hist] + new_ev) if len(f)]
                    comb_all = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
                elif not hist.empty:
                    comb_all = hist.copy()
                else:
                    comb_all = pd.DataFrame()

                if comb_all.empty:
                    log_event("PORTFOLIO", "RETRAIN_NO_DATA",
                              "События не собраны — повтор позже",
                              log_dir=cfg["log_dir"])
                else:
                    comb_all = sanitize_events(comb_all)
                    persist_events(comb_all, events_file, cfg["log_dir"])
                    comb = comb_all.tail(cfg["min_train_events"])
                    trained = retrain_meta_models(comb, cfg)
                    if trained is not None:
                        lgb_meta, cat_meta = trained
                        last_train_time = now_ts

            # 2. Сигналы по закрытым барам
            if lgb_meta is not None:
                for sym, scfg in SYMBOLS.items():
                    still_in_pos = manage_positions(sym, timeout_sec, cfg)

                    lc = LAST_CLOSE_TIME.get(sym, 0.0)
                    if lc and (now_ts - lc) < cooldown_sec:
                        continue

                    rates = copy_rates(sym, tf, 0, 100)
                    if rates is None or len(rates) < 80:
                        continue

                    closed_bar_ts = rates[-2]["time"]
                    if last_bar_time[sym] == closed_bar_ts:
                        continue

                    if still_in_pos:
                        continue

                    last_bar_time[sym] = closed_bar_ts

                    df_curr = build_features(rates[:-1])
                    if df_curr is None or df_curr.empty:
                        continue
                    last_row = df_curr.iloc[-1]
                    z, rsi, atr = (last_row["z_score_20"], last_row["rsi_14"],
                                   last_row["atr_14"])

                    sig = 1 if (z < -1.6 and rsi < 35) else \
                          (-1 if (z > 1.6 and rsi > 65) else 0)
                    if sig == 0:
                        continue

                    # --- H1-подтверждение (только в режиме H4) ---
                    if confirm_tf_name == "H1":
                        h1_rates = None
                        for _try in range(3):  # ретраи на случай медленной синхронизации
                            h1_rates = copy_rates(sym, TF_MT5["H1"], 1,
                                                  H1_BARS_TO_LOAD)
                            if h1_rates is not None \
                                    and len(h1_rates) >= H1_MIN_BARS:
                                break
                            h1_rates = None
                            time.sleep(10)
                        if h1_rates is None:
                            if H1_FAIL_OPEN:
                                confirm_reason = "мало данных H1 — фильтр пропущен"
                            else:
                                log_event(sym, "SKIP_H1",
                                          "мало данных H1 (3 попытки) — "
                                          "сигнал заблокирован",
                                          log_dir=cfg["log_dir"])
                                continue
                        else:
                            ok, reason = h1_confirmation(build_features(h1_rates),
                                                         sig, atr)
                            if not ok:
                                log_event(sym, "SKIP_H1", reason,
                                          log_dir=cfg["log_dir"])
                                continue
                            confirm_reason = reason
                    else:
                        confirm_reason = "фильтр отключён"

                    X_c = pd.DataFrame([{
                        "z_abs": abs(z),
                        "rsi_dist": abs(rsi - 50.0),
                        "trend_aligned": last_row["trend_60"] * sig,
                        "vol_ratio": last_row["vol_ratio"],
                        "body_aligned": last_row["body_atr"] * sig,
                        "hour_sin": last_row["hour_sin"],
                        "hour_cos": last_row["hour_cos"],
                        "symbol_code": SYMBOL_CODES[sym],
                    }])[META_FEATURES]

                    raw_prob = ensemble_raw_proba((lgb_meta, cat_meta), X_c)
                    meta_prob = float(apply_calibration(model_state.CALIBRATOR, raw_prob)[0])

                    log_event(sym, "PRIMARY_SIGNAL",
                              "Dir=%d, Z=%.2f, RSI=%.1f, ATR=%.5f, H1=%s"
                              % (sig, z, rsi, atr, confirm_reason),
                              meta_prob, log_dir=cfg["log_dir"])

                    if meta_prob >= model_state.LIVE_THRESHOLD:
                        send_order(sym, sig, atr, meta_prob, cfg)
                    else:
                        log_event(sym, "SKIP_META",
                                  "Вероятность %.1f%% < %.1f%%"
                                  % (100.0 * meta_prob,
                                     100.0 * model_state.LIVE_THRESHOLD),
                                  meta_prob, log_dir=cfg["log_dir"])

            time.sleep(10)
    except KeyboardInterrupt:
        log_event("SYSTEM", "STOP", "Остановка пользователем",
                  log_dir=cfg["log_dir"])
    finally:
        shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ML Meta-Labeling Bot v4")
    parser.add_argument("--tf", choices=list(TF_CONFIG), default="H4",
                        help="Торговый таймфрейм (по умолчанию H4)")
    args = parser.parse_args()
    run_bot(args.tf)
