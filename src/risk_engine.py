# -*- coding: utf-8 -*-
"""
Гварды и расчёт лота: спред-гард (доля ATR + медиана), лимит валютной
экспозиции по фактическим SL позиций, проверка маржи.

Все константы риска читаются из configs.tf_config через безопасный
getattr-паттерн: имя есть — берётся из конфига, имени нет — используется
фолбэк (значения совпадают с конфигом по умолчанию).

SPREAD_HISTORY и LAST_CLOSE_TIME — состояние живого прогона; один процесс
ведёт один таймфрейм, инстансы разделены magic и папками логов.
"""

import math

import numpy as np

import MetaTrader5 as mt5

import configs.tf_config as _tfc


def _cfg(name, default):
    return getattr(_tfc, name, default)


# --- Константы риска (источник истины — configs/tf_config.py) ---
RISK_PER_TRADE     = _cfg("RISK_PER_TRADE", 0.0075)
SL_MULT            = _cfg("SL_MULT", 1.5)
MAX_CURRENCY_RISK  = _cfg("MAX_CURRENCY_RISK", 0.015)
MARGIN_USAGE_LIMIT = _cfg("MARGIN_USAGE_LIMIT", 0.8)
SPREAD_HISTORY_LEN = _cfg("SPREAD_HISTORY_LEN", 50)

from src.logging_utils import log_event

# --- Состояние живого прогона ---
SPREAD_HISTORY = {}    # symbol -> список наблюдений спреда
LAST_CLOSE_TIME = {}   # symbol -> ts закрытия последней позиции (cooldown)


def trim_history(h):
    """Ограничивает историю спреда окном SPREAD_HISTORY_LEN."""
    if len(h) > SPREAD_HISTORY_LEN:
        del h[:len(h) - SPREAD_HISTORY_LEN]
    return h


def position_actual_risk(pos, sym, tick_value, tick_size, fallback_atr):
    """Риск позиции в валюте по фактическому SL; fallback — 1.5*ATR."""
    sl_dist = abs(pos.price_open - pos.sl) if pos.sl else fallback_atr * 1.5
    if sl_dist <= 0 or not tick_size or not tick_value:
        return None
    return (sl_dist / tick_size) * tick_value * pos.volume


def check_guards_and_lot(symbol, direction, atr, spread_history, cfg):
    """
    Полный набор гвардов перед отправкой ордера.
    Возвращает (ok: bool, lot: float, инфо: str).
    """
    tick = mt5.symbol_info_tick(symbol)
    sym = mt5.symbol_info(symbol)
    acc = mt5.account_info()
    if tick is None or sym is None or acc is None or atr <= 0:
        return False, 0.0, "Нет котировок"

    positions = mt5.positions_get(symbol=symbol) or []
    if any(p.magic == cfg["magic"] for p in positions):
        return False, 0.0, "Позиция уже открыта"

    spread = tick.ask - tick.bid
    spread_history.append(spread)
    trim_history(spread_history)
    median_spread = float(np.median(spread_history)) if spread_history else 0.0
    sp_ratio = spread / atr
    if (sp_ratio > cfg["max_spread_atr_ratio"]
            or (median_spread > 0 and spread > 2.0 * median_spread)):
        return False, 0.0, ("Высокий спред: %.1f%% ATR / медиана %.5f"
                            % (100.0 * sp_ratio, median_spread))

    tick_size, tick_value = sym.trade_tick_size, sym.trade_tick_value
    clean = symbol[:6]
    nb, nq = clean[:3], clean[3:6]
    exp = {nb: 0.0, nq: 0.0}
    for p in mt5.positions_get() or []:
        if p.magic != cfg["magic"]:
            continue
        p_sym = mt5.symbol_info(p.symbol)
        p_tick = mt5.symbol_info_tick(p.symbol)
        risk = (position_actual_risk(p, p_sym, p_sym.trade_tick_value,
                                     p_sym.trade_tick_size, atr)
                if p_sym and p_tick else None)
        if risk is None:
            # Позиция без SL не выбрасывается молча: fallback-расчёт по 1.5*ATR
            p_sym2 = p_sym if p_sym else sym
            p_tick2 = p_tick if p_tick else tick
            if p_sym2 and p_tick2:
                risk = position_actual_risk(p, p_sym2, p_sym2.trade_tick_value,
                                            p_sym2.trade_tick_size, atr)
        if risk is None:
            continue
        risk_frac = risk / acc.balance
        p_clean = p.symbol[:6]
        sign = 1 if p.type == mt5.POSITION_TYPE_BUY else -1
        exp[p_clean[:3]] = exp.get(p_clean[:3], 0.0) + sign * risk_frac
        exp[p_clean[3:6]] = exp.get(p_clean[3:6], 0.0) - sign * risk_frac

    if abs(exp[nb]) >= MAX_CURRENCY_RISK or abs(exp[nq]) >= MAX_CURRENCY_RISK:
        return False, 0.0, "Лимит валютной нагрузки по %s/%s" % (nb, nq)

    sl_dist = atr * SL_MULT
    loss_per_lot = (sl_dist / tick_size) * tick_value if tick_size and tick_value else 0.0
    if loss_per_lot <= 0:
        return False, 0.0, "Не удалось рассчитать стоимость риска"
    raw_lot = (acc.balance * RISK_PER_TRADE) / loss_per_lot
    lot = math.floor(raw_lot / sym.volume_step) * sym.volume_step
    if lot < sym.volume_min:
        return False, 0.0, ("Мин. лот %s даёт риск %.2f%% > %.2f%%"
                            % (sym.volume_min, 100.0 * loss_per_lot * sym.volume_min / acc.balance,
                               100.0 * RISK_PER_TRADE))
    lot = min(sym.volume_max, round(lot, 8))

    new_risk_frac = loss_per_lot * lot / acc.balance
    for cur, sign in ((nb, direction), (nq, -direction)):
        if abs(exp.get(cur, 0.0) + sign * new_risk_frac) > MAX_CURRENCY_RISK:
            return False, 0.0, "Лимит валютной нагрузки по %s" % cur

    order_type = mt5.ORDER_TYPE_BUY if direction == 1 else mt5.ORDER_TYPE_SELL
    price = tick.ask if direction == 1 else tick.bid
    margin = mt5.order_calc_margin(order_type, symbol, lot, price)
    if margin is None or margin > acc.margin_free * MARGIN_USAGE_LIMIT:
        return False, 0.0, "Недостаточно свободной маржи"

    return True, lot, "SpRatio=%.1f%%, Risk=%.2f%%" % (100.0 * sp_ratio, 100.0 * new_risk_frac)
