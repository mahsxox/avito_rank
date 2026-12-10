"""Модели ранжирования и ансамбль."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import (
    FEATURES, FEATURES_A, FEATURES_AB, FEATURES_B, FEATURES_NO_HIST,
    FEATURES_NO_ITEM, FEATURES_NO_PCTR, FEATURES_NO_TEXT,
)

XENDCG_PARAMS = dict(
    objective="rank_xendcg", metric="ndcg", eval_at=[10], label_gain=[0, 1, 3, 3],
    learning_rate=0.02, num_leaves=31, min_data_in_leaf=150,
    feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
    max_bin=255, verbose=-1, seed=42, deterministic=True, force_row_wise=True,
    num_threads=16,
)
XENDCG_PARAMS_2 = dict(
    XENDCG_PARAMS, seed=7, min_sum_hessian_in_leaf=10.0,
)
BINARY_PARAMS = dict(
    objective="binary", metric="auc", learning_rate=0.04, num_leaves=31,
    min_data_in_leaf=100, feature_fraction=0.65, bagging_fraction=0.8, bagging_freq=1,
    lambda_l2=3.0, verbose=-1, seed=42, deterministic=True, force_row_wise=True,
    num_threads=16,
)
TWEEDIE_PARAMS = dict(
    objective="tweedie", tweedie_variance_power=1.3, metric="l2",
    learning_rate=0.04, num_leaves=63, min_data_in_leaf=50, feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=42,
    deterministic=True, force_row_wise=True, num_threads=16,
)
MULTICLASS_PARAMS = dict(
    objective="multiclass", num_class=3, metric="multi_logloss",
    learning_rate=0.05, num_leaves=63, min_data_in_leaf=50, feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=42,
    deterministic=True, force_row_wise=True, num_threads=16,
)

PRESETS = {
    "full": FEATURES,
    "no_hist": FEATURES_NO_HIST,
    "no_item": FEATURES_NO_ITEM,
    "no_pctr": FEATURES_NO_PCTR,
    "no_text": FEATURES_NO_TEXT,
    "a": FEATURES_A,
    "b": FEATURES_B,
    "ab": FEATURES_AB,
}

MODELS = {
    "xendcg": {"kind": "rank", "params": XENDCG_PARAMS, "features": "full"},
    "xendcg2": {"kind": "rank", "params": XENDCG_PARAMS_2, "features": "full"},
    "xendcg_nohist": {"kind": "rank", "params": XENDCG_PARAMS_2, "features": "no_hist"},
    "tweedie": {"kind": "regression", "params": TWEEDIE_PARAMS, "features": "full"},
    "multiclass": {"kind": "multiclass", "params": MULTICLASS_PARAMS, "features": "full"},
    "click": {"kind": "binary", "params": BINARY_PARAMS, "features": "full"},
}
ENSEMBLE = ["xendcg", "xendcg2"]
# Фиксированные веса: два seed'а XENDCG 50/50 — лучший рецепт по среднему и по
# худшему из трёх отложенных дней (4, 3, 2). Подбор весов под один день
# переобучается и на дне 2 проигрывает равным весам.
ENSEMBLE_WEIGHTS = {"xendcg": 0.5, "xendcg2": 0.5}


def _positive_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Для rank-моделей оставляем только выдачи, где есть хотя бы один target > 0."""
    pos = df.groupby("search_id", sort=False)["target"].transform("max") > 0
    return df[pos]


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["search_id"], kind="mergesort").reset_index(drop=True)


def _rank_data(df: pd.DataFrame, features: list[str] | None = None):
    features = features or FEATURES
    d = _sorted(_positive_groups(df))
    group = d.groupby("search_id", sort=False).size().to_numpy()
    return d, d[features], d["target"].to_numpy(dtype=np.int32), group


def _binary_data(df: pd.DataFrame, features: list[str] | None = None):
    features = features or FEATURES
    d = _sorted(df)
    return d, d[features], (d["target"].to_numpy() > 0).astype(np.int8)


def _multiclass_data(df: pd.DataFrame, features: list[str] | None = None):
    """target 0/1/3 -> классы 0/1/2."""
    features = features or FEATURES
    d = _sorted(df)
    mapping = {0: 0, 1: 1, 3: 2}
    y = d["target"].map(mapping).to_numpy(dtype=np.int32)
    return d, d[features], y


def _regression_data(df: pd.DataFrame, features: list[str] | None = None):
    features = features or FEATURES
    d = _sorted(df)
    return d, d[features], d["target"].to_numpy(dtype=np.float32)


def _sample_weight(d: pd.DataFrame, tau: float | None) -> np.ndarray | None:
    """Веса свежести: exp((day - max_day) / tau), среднее 1."""
    if tau is None or "day" not in d.columns or d.empty:
        return None
    w = np.exp((d["day"].to_numpy(dtype=np.float64) - float(d["day"].max())) / float(tau))
    mean = w.mean()
    return (w / mean).astype(np.float64) if mean > 0 else None


def train_generic(train_df: pd.DataFrame, valid_df: pd.DataFrame | None, params: dict,
                  features: list[str] | None = None, kind: str = "rank",
                  rounds: int = 3000, early_stopping: int = 100,
                  recency_tau: float | None = None,
                  categorical_features: list[str] | None = None):
    """
    Универсальное обучение LightGBM.

    kind:
      * ``rank``       — только выдачи с target > 0, метрика NDCG@10;
      * ``binary``     — target > 0;
      * ``multiclass`` — классы 0/1/2;
      * ``regression`` — target как число 0/1/3.

    recency_tau — если задан, строки взвешиваются по свежести дня.
    categorical_features — имена колонок, которые LightGBM трактует как категориальные.
    """
    import lightgbm as lgb

    features = features or FEATURES
    cat = [c for c in (categorical_features or []) if c in features]
    if kind == "rank":
        dtr, Xtr, ytr, gtr = _rank_data(train_df, features)
        dtrain = lgb.Dataset(Xtr, label=ytr, group=gtr,
                             weight=_sample_weight(dtr, recency_tau),
                             categorical_feature=cat or "auto", free_raw_data=False)
        valid = []
        if valid_df is not None:
            _, Xva, yva, gva = _rank_data(valid_df, features)
            valid = [lgb.Dataset(Xva, label=yva, group=gva, reference=dtrain,
                                 categorical_feature=cat or "auto")]
    elif kind == "binary":
        dtr, Xtr, ytr = _binary_data(train_df, features)
        dtrain = lgb.Dataset(Xtr, label=ytr, weight=_sample_weight(dtr, recency_tau),
                             categorical_feature=cat or "auto", free_raw_data=False)
        valid = []
        if valid_df is not None:
            _, Xva, yva = _binary_data(valid_df, features)
            valid = [lgb.Dataset(Xva, label=yva, reference=dtrain,
                                 categorical_feature=cat or "auto")]
    elif kind == "multiclass":
        dtr, Xtr, ytr = _multiclass_data(train_df, features)
        dtrain = lgb.Dataset(Xtr, label=ytr, weight=_sample_weight(dtr, recency_tau),
                             categorical_feature=cat or "auto", free_raw_data=False)
        valid = []
        if valid_df is not None:
            _, Xva, yva = _multiclass_data(valid_df, features)
            valid = [lgb.Dataset(Xva, label=yva, reference=dtrain,
                                 categorical_feature=cat or "auto")]
    elif kind == "regression":
        dtr, Xtr, ytr = _regression_data(train_df, features)
        dtrain = lgb.Dataset(Xtr, label=ytr, weight=_sample_weight(dtr, recency_tau),
                             categorical_feature=cat or "auto", free_raw_data=False)
        valid = []
        if valid_df is not None:
            _, Xva, yva = _regression_data(valid_df, features)
            valid = [lgb.Dataset(Xva, label=yva, reference=dtrain,
                                 categorical_feature=cat or "auto")]
    else:
        raise ValueError(f"неизвестный kind: {kind}")

    cb = [lgb.early_stopping(early_stopping, verbose=False)] if valid else []
    model = lgb.train(params, dtrain, num_boost_round=rounds, valid_sets=valid,
                      callbacks=cb)
    # Сохраняем, с какими признаками и какой целью обучались: нужно для predict().
    try:
        model._features = list(features)
        model._kind = kind
    except Exception:
        pass
    return model


def predict_with(model, df: pd.DataFrame, features: list[str] | None = None) -> np.ndarray:
    features = features or FEATURES
    return np.asarray(model.predict(df[features])).ravel()


def train_model(name: str, train_df: pd.DataFrame, valid_df: pd.DataFrame | None = None,
                rounds: int = 3000, early_stopping: int = 80,
                features: list[str] | None = None,
                recency_tau: float | None = None,
                categorical_features: list[str] | None = None):
    cfg = MODELS[name]
    if features is None:
        features = PRESETS[cfg.get("features", "full")]
    return train_generic(train_df, valid_df, cfg["params"], features=features,
                         kind=cfg["kind"], rounds=rounds,
                         early_stopping=early_stopping, recency_tau=recency_tau,
                         categorical_features=categorical_features)


def predict(model, df: pd.DataFrame, features: list[str] | None = None) -> np.ndarray:
    features = features or getattr(model, "_features", None) or FEATURES
    raw = model.predict(df[features])
    if getattr(model, "_kind", "") == "multiclass":
        raw = np.asarray(raw)
        return raw[:, 1] + 3.0 * raw[:, 2]  # E[gain], gain(1)=1, gain(3)=3
    return np.asarray(raw).ravel()


def rank_avg(search_id, scores: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    """Среднее внутригрупповых перцентилей: шкалы моделей сравнимы, значения — нет."""
    if weights is None:
        weights = [1.0] * len(scores)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    out = np.zeros(len(scores[0]), dtype=np.float64)
    for sc, wi in zip(scores, w):
        out += wi * pd.Series(sc).groupby(np.asarray(search_id)).rank(pct=True).to_numpy()
    return out
