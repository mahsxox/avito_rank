"""Модели ранжирования и ансамбль."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURES

XENDCG_PARAMS = dict(
    objective="rank_xendcg", metric="ndcg", eval_at=[10], label_gain=[0, 1, 3, 3],
    learning_rate=0.04, num_leaves=127, min_data_in_leaf=40,
    feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    max_bin=255, verbose=-1, seed=42, deterministic=True, force_row_wise=True,
    num_threads=16,
)
XENDCG_PARAMS_2 = dict(
    XENDCG_PARAMS, seed=7, feature_fraction=0.62, num_leaves=95, learning_rate=0.05,
)
BINARY_PARAMS = dict(
    objective="binary", metric="auc", learning_rate=0.05, num_leaves=63,
    min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
    lambda_l2=1.0, verbose=-1, seed=42, deterministic=True, force_row_wise=True,
    num_threads=16,
)

MODELS = {
    "xendcg": ("rank", XENDCG_PARAMS),
    "xendcg2": ("rank", XENDCG_PARAMS_2),
    "click": ("binary", BINARY_PARAMS),
}
ENSEMBLE = ["xendcg", "xendcg2", "click"]


def _positive_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Для rank-моделей оставляем только выдачи, где есть хотя бы один target > 0."""
    pos = df.groupby("search_id", sort=False)["target"].transform("max") > 0
    return df[pos]


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["search_id"], kind="mergesort").reset_index(drop=True)


def _rank_data(df: pd.DataFrame):
    d = _sorted(_positive_groups(df))
    group = d.groupby("search_id", sort=False).size().to_numpy()
    return d, d[FEATURES], d["target"].to_numpy(dtype=np.int32), group


def _binary_data(df: pd.DataFrame):
    d = _sorted(df)
    return d, d[FEATURES], (d["target"].to_numpy() > 0).astype(np.int8)


def train_model(name: str, train_df: pd.DataFrame, valid_df: pd.DataFrame | None = None,
                rounds: int = 3000, early_stopping: int = 80):
    import lightgbm as lgb

    kind, params = MODELS[name]
    if kind == "rank":
        dtr, Xtr, ytr, gtr = _rank_data(train_df)
        dtrain = lgb.Dataset(Xtr, label=ytr, group=gtr, free_raw_data=False)
        valid = []
        if valid_df is not None:
            dva, Xva, yva, gva = _rank_data(valid_df)
            valid = [lgb.Dataset(Xva, label=yva, group=gva, reference=dtrain)]
        cb = [lgb.early_stopping(early_stopping, verbose=False)] if valid else []
        model = lgb.train(params, dtrain, num_boost_round=rounds, valid_sets=valid,
                          callbacks=cb)
    else:
        dtr, Xtr, ytr = _binary_data(train_df)
        dtrain = lgb.Dataset(Xtr, label=ytr, free_raw_data=False)
        valid = []
        if valid_df is not None:
            dva, Xva, yva = _binary_data(valid_df)
            valid = [lgb.Dataset(Xva, label=yva, reference=dtrain)]
        cb = [lgb.early_stopping(early_stopping, verbose=False)] if valid else []
        model = lgb.train(params, dtrain, num_boost_round=rounds, valid_sets=valid,
                          callbacks=cb)
    return model


def predict(model, df: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(df[FEATURES])).ravel()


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
