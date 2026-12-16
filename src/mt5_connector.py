# -*- coding: utf-8 -*-
"""
Обёртка MT5: инициализация, отправка ордеров, таймаут-закрытие позиций.
Таймаут = (horizon + 1) * bar_seconds - 300 — параметризован по ТФ.
"""

import time

import MetaTrader5 as mt5

from configs.tf_config import SL_MULT
from src.logging_utils import log_event
from src.risk_engine import LAST_CLOSE_TIME, SPREAD_HISTORY, check_guards_and_lot

TF_MT5 = {"H4": mt5.TIMEFRAME_H4, "H1": mt5.TIMEFRAME_H1}


def position_timeout_sec(cfg):
    """Таймаут принудительного закрытия позиции, сек."""
    return (cfg["horizon_bars"] + 1) * cfg["bar_seconds"] - 300


def initialize(symbols):
    if not mt5.initialize():
        print("Ошибка инициализации MT5:", mt5.last_error())
        return False
    for sym in symbols:
        mt5.symbol_select(sym, True)
    return True


def shutdown():
    mt5.shutdown()


def copy_rates(symbol, tf, start, count):
    return mt5.copy_rates_from_pos(symbol, tf, start, count)


def get_filling(sym):
    return mt5.ORDER_FILLING_IOC if (sym.filling_mode & 2) else mt5.ORDER_FILLING_FOK


def send_order(symbol, direction, atr, prob, cfg):
    """Отправка рыночного ордера после гвардов; SL/TP от ATR, lot от гвардов."""
    spread_history = SPREAD_HISTORY.setdefault(symbol, [])
    ok, lot, info = check_guards_and_lot(symbol, direction, atr, spread_history, cfg)
    if not ok:
        log_event(symbol, "SKIP_GUARD", info, prob, log_dir=cfg["log_dir"])
        return

    tick, sym = mt5.symbol_info_tick(symbol), mt5.symbol_info(symbol)
    is_buy = (direction == 1)
    price = tick.ask if is_buy else tick.bid
    sl = round(price - atr * SL_MULT if is_buy else price + atr * SL_MULT, sym.digits)
    tp = round(price + atr * cfg["tp_mult"] if is_buy else price - atr * cfg["tp_mult"],
               sym.digits)

    res = mt5.order_send({
        "action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": lot,
        "type": mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL,
        "price": price, "sl": sl, "tp": tp, "deviation": 20, "magic": cfg["magic"],
        "comment": "ML_META_V4", "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": get_filling(sym),
    })
    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
        log_event(symbol, "OPEN_BUY" if is_buy else "OPEN_SELL",
                  "Lot=%s, Price=%s, SL=%s, TP=%s, %s" % (lot, price, sl, tp, info),
                  prob, log_dir=cfg["log_dir"])
    else:
        log_event(symbol, "ORDER_ERROR",
                  "Code=%s, Msg=%s" % (getattr(res, "retcode", "None"),
                                       getattr(res, "comment", mt5.last_error())),
                  prob, log_dir=cfg["log_dir"])


def manage_positions(symbol, timeout_sec, cfg):
    """
    Таймаут-закрытие позиций бота (по magic). Возвращает True, если позиции
    ещё открыты; при закрытии ставит cooldown (LAST_CLOSE_TIME).
    """
    positions = mt5.positions_get(symbol=symbol) or []
    positions = [p for p in positions if p.magic == cfg["magic"]]
    if not positions:
        return False
    tick = mt5.symbol_info_tick(symbol)
    sym = mt5.symbol_info(symbol)
    if tick is None or sym is None:
        return True
    still_open = False
    for pos in positions:
        if (tick.time - pos.time) >= timeout_sec:
            is_buy = (pos.type == mt5.POSITION_TYPE_BUY)
            res = mt5.order_send({
                "action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": pos.volume,
                "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
                "position": pos.ticket,
                "price": tick.bid if is_buy else tick.ask,
                "deviation": 20, "magic": cfg["magic"],
                "comment": "ML_TIMEOUT", "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": get_filling(sym),
            })
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                log_event(symbol, "CLOSE_TIMEOUT",
                          "Ticket=%s, Profit=%.2f" % (pos.ticket, pos.profit),
                          log_dir=cfg["log_dir"])
                LAST_CLOSE_TIME[symbol] = time.time()  # cooldown после закрытия
            else:
                log_event(symbol, "CLOSE_ERROR",
                          "Ticket=%s, Code=%s" % (pos.ticket, getattr(res, "retcode", "None")),
                          log_dir=cfg["log_dir"])
                still_open = True
        else:
            still_open = True
    return still_open
