# -*- coding: utf-8 -*-
"""
Извлечение событий с барьерами SL/TP и персистенция истории.

Схема событий задаётся EVT_COLS (без дублей колонок по построению);
sanitize_events нормализует любую таблицу событий к канону — битые
строки и дубли колонок не доезжают до модели, все признаки приводятся
к числовым типам (требование LightGBM/CatBoost).
"""

import os

import numpy as np

import pandas as pd

from configs.tf_config import META_FEATURES, SYMBOL_CODES
from src.logging_utils import log_event

# Каноническая схема: без дублей даже если колонка уже есть в META_FEATURES
EVT_COLS = list(dict.fromkeys(["time", "meta_target"] + META_FEATURES))


def extract_historical_events(df, symbol, spread, horizon, sl_mult, tp_mult):
    """
    Извлечение мета-меток по закрытой истории: сигнал по Z/RSI, исход по
    барьерам SL/TP с учётом спреда. Хвост истории должен быть заранее
    отрезан на purge_bars (в вызывающем коде) — у последних баров нет
    полного горизонта.
    """
    events = []
    opens, highs, lows = df["open"].values, df["high"].values, df["low"].values
    atrs, closes = df["atr_14"].values, df["close"].values
    z_all, rsi_all = df["z_score_20"].values, df["rsi_14"].values
    trend_all, vol_all = df["trend_60"].values, df["vol_ratio"].values
    body_all, hs, hc = df["body_atr"].values, df["hour_sin"].values, df["hour_cos"].values
    sym_code = SYMBOL_CODES[symbol]

    for i in range(len(df) - horizon - 1):
        z, rsi = z_all[i], rsi_all[i]
        sig = 1 if (z < -1.6 and rsi < 35) else (-1 if (z > 1.6 and rsi > 65) else 0)
        if sig == 0:
            continue

        entry, atr = opens[i + 1], atrs[i]
        if not np.isfinite(atr) or atr <= 0:
            continue

        entry_adj = entry + spread if sig == 1 else entry
        meta_target = 0
        for j in range(1, horizon + 1):
            if sig == 1:
                if lows[i + j] <= entry_adj - atr * sl_mult:
                    break
                if highs[i + j] >= entry_adj + atr * tp_mult + spread:
                    meta_target = 1
                    break
            else:
                if highs[i + j] >= entry_adj + atr * sl_mult:
                    break
                if lows[i + j] <= entry_adj - atr * tp_mult - spread:
                    meta_target = 1
                    break
        else:
            exit_p = closes[i + horizon]
            prof = (exit_p - entry_adj) if sig == 1 else (entry_adj - exit_p)
            meta_target = 1 if prof - spread > 0 else 0

        events.append({
            "time": df["time"].iloc[i],
            "z_abs": abs(z),
            "rsi_dist": abs(rsi - 50.0),
            "trend_aligned": trend_all[i] * sig,
            "vol_ratio": vol_all[i],
            "body_aligned": body_all[i] * sig,
            "hour_sin": hs[i], "hour_cos": hc[i],
            "symbol_code": sym_code,
            "meta_target": meta_target,
        })
    return pd.DataFrame(events)


def sanitize_events(df):
    """
    Нормализация любой таблицы событий к канонической схеме EVT_COLS:
    - убирает дубли и лишние колонки;
    - приводит time к UTC, meta_target и все признаки к числам;
    - отбрасывает строки без времени/метки/признаков;
    - дедуп по time + symbol_code.
    """
    if df is None:
        return pd.DataFrame(columns=EVT_COLS)
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]

    if "time" not in df.columns:
        return pd.DataFrame(columns=EVT_COLS)
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
    df = df[df["time"].notna()]

    if "meta_target" in df.columns:
        df["meta_target"] = pd.to_numeric(df["meta_target"], errors="coerce")
        df = df[df["meta_target"].notna()]
    else:
        return pd.DataFrame(columns=EVT_COLS)

    for col in META_FEATURES:
        if col not in df.columns:
            return pd.DataFrame(columns=EVT_COLS)
        # Числовые типы обязательны для LightGBM/CatBoost: из CSV признаки
        # могут приехать строками (object) — приводим с отбраковкой битых
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=META_FEATURES)

    df = df.drop_duplicates(subset=["time", "symbol_code"]).sort_values("time")
    df["meta_target"] = df["meta_target"].astype(int).clip(0, 1)
    df["symbol_code"] = df["symbol_code"].astype(int)
    return df[EVT_COLS].reset_index(drop=True)


def persist_events(comb_all, events_file, log_dir="logs"):
    """Досохраняет события в CSV (дедуп по времени+символу, с нормализацией)."""
    try:
        os.makedirs(os.path.dirname(events_file), exist_ok=True)
        frames = [f for f in ([load_events_history(events_file, log_dir), sanitize_events(comb_all)])
                  if len(f)]
        if not frames:
            return
        comb = pd.concat(frames, ignore_index=True)
        comb = comb.drop_duplicates(subset=["time", "symbol_code"]).sort_values("time")
        comb.to_csv(events_file, index=False)
    except Exception as e:
        log_event("PORTFOLIO", "PERSIST_ERROR", str(e), log_dir=log_dir)


def load_events_history(events_file, log_dir="logs"):
    try:
        if os.path.isfile(events_file):
            df = pd.read_csv(events_file)
            df = sanitize_events(df)
            return df
    except Exception as e:
        log_event("PORTFOLIO", "PERSIST_ERROR", "load: %s" % e, log_dir=log_dir)
    return pd.DataFrame(columns=EVT_COLS)
