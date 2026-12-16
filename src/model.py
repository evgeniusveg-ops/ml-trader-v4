# -*- coding: utf-8 -*-
"""
Обучение мета-модели: purged-разбиение, ансамбль LightGBM + CatBoost,
калибровка Платта, подбор порога, валидация на test-окне.

Состояние калибровки (CALIBRATOR, LIVE_THRESHOLD) — модульное: один
процесс бота ведёт один таймфрейм, поэтому общих переменных достаточно.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from configs.tf_config import (CALIB_FRACTION, META_FEATURES, MIN_EVENTS_CALIB,
                               MIN_EVENTS_TEST_EVAL, PROB_THRESHOLD,
                               TEST_FRACTION, THRESHOLD_GRID)
from src.logging_utils import log_event

# --- Состояние калибровки ---
CALIBRATOR = None                # Platt-калибратор ансамбля или None
LIVE_THRESHOLD = PROB_THRESHOLD  # Действующий порог (обновляется при ретрейне)


def get_calibration_state():
    return CALIBRATOR, LIVE_THRESHOLD


def split_purged_events(df, gap_hours):
    """
    Train / Calib / Test по времени с гэпом > горизонта сделки.
    Порядок: сначала отрезаем test с хвоста, затем calib, затем train.
    """
    df = df.sort_values("time").reset_index(drop=True)
    n = len(df)
    n_test = max(1, int(n * TEST_FRACTION))
    n_cal = max(1, int(n * CALIB_FRACTION))

    test = df.iloc[-n_test:]
    test_start = test["time"].iloc[0] - pd.Timedelta(hours=gap_hours)
    pre = df.iloc[:-n_test]
    pre = pre[pre["time"] <= test_start]  # purge: исход calib-событий не пересекает test

    if len(pre) >= n_cal:
        cal = pre.iloc[-n_cal:]
        cal_start = cal["time"].iloc[0] - pd.Timedelta(hours=gap_hours)
        train = pre.iloc[:-n_cal]
        train = train[train["time"] <= cal_start]
    else:
        cal = pre.iloc[0:0]
        train = pre

    return train.reset_index(drop=True), cal.reset_index(drop=True), test.reset_index(drop=True)


def train_ensemble(X_tr, y_tr):
    """Ансамбль LightGBM + CatBoost. Целевая чистится и приводится к int."""
    y = pd.to_numeric(pd.Series(y_tr), errors="coerce")
    mask = y.notna().values
    if mask.sum() < len(y):
        X_tr = X_tr.loc[mask] if isinstance(X_tr, pd.DataFrame) else X_tr[mask]
    y = y.dropna().astype(int).values

    if len(np.unique(y)) < 2:
        raise ValueError("Один класс в train — обучение невозможно")

    lgb_meta = lgb.LGBMClassifier(n_estimators=50, max_depth=3, num_leaves=6,
                                  learning_rate=0.04, random_state=42, verbose=-1).fit(X_tr, y)
    cat_meta = CatBoostClassifier(iterations=70, depth=3, learning_rate=0.04,
                                  random_seed=42, verbose=0).fit(X_tr, y)
    return lgb_meta, cat_meta


def ensemble_raw_proba(models, X):
    """Среднее сырых (некалиброванных) вероятностей ансамбля."""
    lgb_meta, cat_meta = models
    pl = lgb_meta.predict_proba(X)
    pc = cat_meta.predict_proba(X)
    pl = pl[:, list(lgb_meta.classes_).index(1)]
    pc = pc[:, list(cat_meta.classes_).index(1)]
    return (pl + pc) / 2.0


def fit_platt(p_raw, y):
    """Platt scaling: логистическая регрессия на сырых вероятностях ансамбля."""
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(np.asarray(p_raw).reshape(-1, 1), np.asarray(y))
    return lr


def apply_calibration(lr, p_raw):
    if lr is None:
        return p_raw
    p = np.asarray(p_raw).reshape(-1, 1)
    idx = list(lr.classes_).index(1) if 1 in lr.classes_ else 0
    return lr.predict_proba(p)[:, idx]


def select_threshold(p_cal, y_cal):
    """
    Подбор порога на calib-окне: максимум WR при минимальном покрытии.
    WR здесь — прокси expectancy; реальную экономику сделки проверяйте
    на MFE/MAE и фактическом PnL.
    """
    best_t, best_score = PROB_THRESHOLD, -1.0
    p_cal, y_cal = np.asarray(p_cal), np.asarray(y_cal)
    for t in THRESHOLD_GRID:
        mask = p_cal >= t
        if mask.sum() < MIN_EVENTS_CALIB:
            continue
        score = y_cal[mask].mean()
        if score > best_score:
            best_score, best_t = score, t
    return best_t


def retrain_meta_models(comb, cfg):
    """
    Полный цикл: split с purge -> обучение на train -> калибровка на calib ->
    подбор порога на calib -> оценка Brier/AUC/WR на test.
    Возвращает (lgb_meta, cat_meta) или None при неудаче.
    Обновляет модульные CALIBRATOR и LIVE_THRESHOLD.
    """
    global CALIBRATOR, LIVE_THRESHOLD

    train, cal, test = split_purged_events(comb, cfg["purge_gap_hours"])
    log_event("PORTFOLIO", "SPLIT_INFO",
              "train=%d, calib=%d, test=%d событий" % (len(train), len(cal), len(test)),
              log_dir=cfg["log_dir"])

    if train.empty or train["meta_target"].nunique() < 2:
        log_event("PORTFOLIO", "RETRAIN_SKIPPED",
                  "Один класс/мало данных на train (%d) — старые модели сохранены" % len(train),
                  log_dir=cfg["log_dir"])
        return None

    models = train_ensemble(train[META_FEATURES], train["meta_target"])

    if len(cal) < MIN_EVENTS_CALIB:
        # Калибровка невозможна: работаем на сырых вероятностях и дефолтном пороге
        CALIBRATOR = None
        LIVE_THRESHOLD = PROB_THRESHOLD
        log_event("PORTFOLIO", "RETRAIN_UNCALIBRATED",
                  "calib-окно мало (%d) — порог дефолтный %.2f, без калибровки"
                  % (len(cal), PROB_THRESHOLD),
                  log_dir=cfg["log_dir"])
        return models

    p_cal_raw = ensemble_raw_proba(models, cal[META_FEATURES])
    CALIBRATOR = fit_platt(p_cal_raw, cal["meta_target"])
    p_cal = apply_calibration(CALIBRATOR, p_cal_raw)
    LIVE_THRESHOLD = select_threshold(p_cal, cal["meta_target"])

    msg = ("Калибровка Platt на %d событиях, порог=%.2f (WR calib при пороге: %.1f%%)"
           % (len(cal), LIVE_THRESHOLD,
              100.0 * cal["meta_target"][p_cal >= LIVE_THRESHOLD].mean()))

    if len(test) >= MIN_EVENTS_TEST_EVAL:
        p_test_raw = ensemble_raw_proba(models, test[META_FEATURES])
        p_test = apply_calibration(CALIBRATOR, p_test_raw)
        y_test = test["meta_target"].values
        brier = brier_score_loss(y_test, p_test)
        msg += ", Brier(test)=%.3f" % brier
        try:
            auc = roc_auc_score(y_test, p_test)
            msg += ", AUC(test)=%.3f" % auc
        except ValueError:
            pass  # один класс в test — AUC не определён
        mask = p_test >= LIVE_THRESHOLD
        if mask.sum() > 0:
            msg += ", сделок@test=%d, WR@test=%.1f%%" % (int(mask.sum()), 100.0 * y_test[mask].mean())

    log_event("PORTFOLIO", "RETRAIN_META", msg, log_dir=cfg["log_dir"])
    return models
