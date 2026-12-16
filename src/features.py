# -*- coding: utf-8 -*-
"""
Признаки и H1-подтверждение.

build_features — единая функция признаков для обоих таймфреймов:
z-score, RSI, ATR, тренд, телность бара и часовые синус/косинус.
h1_confirmation — фильтр старшего таймфрейма для H4-сигналов.
"""

import numpy as np
import pandas as pd

import MetaTrader5 as mt5

from configs.tf_config import H1_BARS_TO_LOAD, H1_FAIL_OPEN, H1_MIN_BARS, H1_TREND_MIN


def build_features(rates):
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)

    df["z_score_20"] = (df["close"] - df["close"].rolling(20).mean()) / \
                       (df["close"].rolling(20).std() + 1e-9)

    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["rsi_14"] = 100 - 100 / (1 + gain / (loss + 1e-9))

    tr = pd.concat([
        df["high"] - df["low"],
        np.abs(df["high"] - df["close"].shift()),
        np.abs(df["low"] - df["close"].shift()),
    ], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    df["vol_ratio"] = df["atr_14"] / (tr.rolling(60).mean() + 1e-9)
    df["trend_60"] = (df["close"] - df["close"].rolling(60).mean()) / (df["atr_14"] + 1e-9)
    df["body_atr"] = (df["close"] - df["open"]) / (df["atr_14"] + 1e-9)

    hour = df["time"].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    df.dropna(inplace=True)
    return df.reset_index(drop=True)


def h1_confirmation(symbol, direction, atr):
    """
    Подтверждающий фильтр H1 для сигнала H4.

    Тренд H1 (trend_60 в ATR) должен быть сонаправлен сигналу с силой
    не меньше H1_TREND_MIN, плюс RSI H1 не в экстремуме против направления.
    При нехватке данных H1 поведение задаёт H1_FAIL_OPEN (по умолчанию блокировка).

    Возвращает (ok: bool, причина: str).
    """
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 1, H1_BARS_TO_LOAD)
    if rates is None or len(rates) < H1_MIN_BARS:
        return H1_FAIL_OPEN, "нет данных H1 (%s баров)" % (0 if rates is None else len(rates))

    df_h1 = build_features(rates)
    if df_h1.empty:
        return H1_FAIL_OPEN, "признаки H1 пусты"

    last = df_h1.iloc[-1]
    trend, rsi = last["trend_60"], last["rsi_14"]

    if direction == 1:
        if trend < H1_TREND_MIN:
            return False, "тренд H1 против покупки (%.2f)" % trend
        if rsi > 70:
            return False, "RSI H1 перекуплен (%.1f)" % rsi
    else:
        if trend > -H1_TREND_MIN:
            return False, "тренд H1 против продажи (%.2f)" % trend
        if rsi < 30:
            return False, "RSI H1 перепродан (%.1f)" % rsi

    return True, "trend=%.2f, rsi=%.1f" % (trend, rsi)
