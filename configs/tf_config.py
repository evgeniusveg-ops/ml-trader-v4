# -*- coding: utf-8 -*-
"""
Конфигурация бота: константы риска, торгового цикла и TF_CONFIG.

Один файл на все параметры — правки порогов делаются только walk-forward'ом
на истории, а не по результатам живого прогона.
"""

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np

# ================= РИСК И ТОРГОВЫЙ ЦИКЛ =================
RISK_PER_TRADE = 0.0075        # Риск на сделку в доле счёта
SL_MULT = 1.5                  # SL = SL_MULT * ATR
MAX_CURRENCY_RISK = 0.015      # Лимит валютной нагрузки (доля счёта) — сверьте с монолитом!
MARGIN_USAGE_LIMIT = 0.8       # Максимум 80% свободной маржи
SPREAD_HISTORY_LEN = 50        # Окно истории спреда для медианного гарда
RETRAIN_HOURS = 24             # Период переобучения
RETRAIN_RETRY_SEC = 1800       # Пауза между попытками переобучения при нехватке данных

# ================= ВАЛИДАЦИЯ И КАЛИБРОВКА =================
CALIB_FRACTION = 0.15          # Доля событий на калибровочное окно
TEST_FRACTION = 0.15           # Доля событий на test-окно (оценка Brier/AUC)
MIN_EVENTS_CALIB = 20          # Минимум событий, чтобы калибровать и подбирать порог
MIN_EVENTS_TEST_EVAL = 10      # Минимум событий, чтобы оценивать качество на test
PROB_THRESHOLD = 0.56          # Дефолтный порог (используется, если калибровки нет)
THRESHOLD_GRID = np.round(np.arange(0.50, 0.75, 0.01), 2)

# ================= СИМВОЛЫ И ПРИЗНАКИ =================
SYMBOLS = {
    "EURUSD": {"spread": 0.00010},
    "USDJPY": {"spread": 0.012},
    "EURJPY": {"spread": 0.012},
}
META_FEATURES = [
    "z_abs", "rsi_dist", "trend_aligned", "vol_ratio",
    "body_aligned", "hour_sin", "hour_cos", "symbol_code",
]
SYMBOL_CODES = {s: i for i, s in enumerate(SYMBOLS)}

# ================= H1-ПОДТВЕРЖДЕНИЕ (для H4-бота) =================
H1_BARS_TO_LOAD = 600          # ~25 торговых дней часовых баров
H1_MIN_BARS = 120              # Меньше — фильтр блокирует сигнал (fail-closed)
H1_TREND_MIN = 0.30            # Минимальный сонаправленный тренд H1 (в ATR)
H1_FAIL_OPEN = False           # False: нет данных H1 -> сигнал блокируется

LOG_ROOT = "logs"

# ================= ПАРАМЕТРЫ ПО ТАЙМФРЕЙМАМ =================
# bar_seconds: длительность бара; purge_gap_hours = horizon*бар_часов + 1 ч.
TF_CONFIG = {
    "H4": {
        "bar_seconds": 14400,
        "horizon_bars": 6,             # 6 * 4 ч = 24 ч горизонт метки
        "purge_bars": 7,               # отступ хвоста истории перед обучением
        "purge_gap_hours": 25,         # > 24 ч горизонта: нет утечки между окнами
        "bars_to_load": 1500,          # ~250 дней истории H4
        "sl_mult": 1.5,
        "tp_mult": 1.5,
        "max_spread_atr_ratio": 0.15,
        "cooldown_hours": 8,           # 2 бара H4
        "min_train_events": 250,
        "magic": 20261118,
        "h1_confirm": True,            # H1-подтверждение включено для H4-бота
        "log_dir": os.path.join(LOG_ROOT, "H4"),
    },
    "H1": {
        "bar_seconds": 3600,
        "horizon_bars": 8,             # 8 * 1 ч = 8 ч горизонт метки
        "purge_bars": 9,               # 9 баров H1 > 8-часового горизонта
        "purge_gap_hours": 9,
        "bars_to_load": 6000,          # ~250 дней истории H1 (проверьте лимит брокера)
        "sl_mult": 1.5,
        "tp_mult": 2.0,                # компенсация большей доли спреда на H1
        "max_spread_atr_ratio": 0.25,  # пересчитать по медианному ATR/спреду своей пары
        "cooldown_hours": 2,
        "min_train_events": 400,
        "magic": 20261119,
        "h1_confirm": False,           # сигнал H1 подтверждать самим H1 бессмысленно
        "log_dir": os.path.join(LOG_ROOT, "H1"),
    },
}


def pick_config(tf):
    """Возвращает копию конфига выбранного таймфрейма."""
    if tf not in TF_CONFIG:
        raise ValueError("Таймфрейм должен быть H4 или H1")
    return dict(TF_CONFIG[tf])
