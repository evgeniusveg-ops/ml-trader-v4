# -*- coding: utf-8 -*-
"""
Логирование: дневная ротация CSV + префикс таймфрейма в консоли.
Каждый инстанс бота (H4/H1) пишет в свою папку logs/<TF>/.
"""

import csv
import os
from datetime import datetime, timezone


def log_event(symbol, action, details, prob=0.0, log_dir="logs"):
    os.makedirs(log_dir, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    path = os.path.join(log_dir, "trading_%s.csv" % now_utc.strftime("%Y-%m-%d"))
    file_exists = os.path.isfile(path)
    with open(path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp_utc", "symbol", "action", "meta_prob", "details"])
        writer.writerow([now_utc.strftime("%Y-%m-%d %H:%M:%S"), symbol, action,
                         "%.4f" % prob, details])
    prefix = os.path.basename(os.path.normpath(log_dir)).upper()
    print("[%s UTC] %s | %s | %s" % (now_utc.strftime("%Y-%m-%d %H:%M:%S"), prefix, symbol, details))
