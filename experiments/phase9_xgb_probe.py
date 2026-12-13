"""Пробник XGBoost rank:ndcg на дне 4: наша метрика + бленд с two_seeds."""
from __future__ import annotations

import _bootstrap  # noqa: F401

import time

import numpy as np
import pandas as pd
import xgboost as xgb

from rank.features import FEATURES
from rank.metrics import ndcg_at
from rank.models import rank_avg

ART = "artifacts"
feats = pd.read_parquet(f"{ART}/train_features.parquet")
tr = feats[feats["day"] < 4].reset_index(drop=True)
va = feats[feats["day"] == 4].reset_index(drop=True)


def rank_xy(df):
    work = df[["search_id", "target"] + FEATURES].copy()
    work["_row"] = np.arange(len(work))
    pos = df.groupby("search_id", sort=False)["target"].transform("max") > 0
    d = work[pos.to_numpy()].sort_values("search_id", kind="mergesort").reset_index(drop=True)
    g = d.groupby("search_id", sort=False).size().to_numpy()
    return d, d[FEATURES], d["target"].to_numpy(np.float32), g


dtr, Xtr, ytr, gtr = rank_xy(tr)
dva, Xva, yva, gva = rank_xy(va)

params = dict(objective="rank:ndcg", eval_metric="ndcg@10", tree_method="hist",
              eta=0.03, max_depth=8, min_child_weight=10, subsample=0.8,
              colsample_bytree=0.6, reg_lambda=10.0, nthread=16, seed=42)
dtrain = xgb.DMatrix(Xtr, label=ytr, feature_names=FEATURES)
dtrain.set_group(gtr)
dvalid = xgb.DMatrix(Xva, label=yva, feature_names=FEATURES)
dvalid.set_group(gva)

t0 = time.time()
bst = xgb.train(params, dtrain, num_boost_round=800, evals=[(dvalid, "valid")],
                early_stopping_rounds=120, verbose_eval=100)
print(f"trained in {time.time() - t0:.0f}s, best_iter={bst.best_iteration}")

p = bst.predict(dvalid, iteration_range=(0, bst.best_iteration + 1))
full = np.zeros(len(va), dtype=np.float64)
full[dva["_row"].to_numpy()] = p
print("our ndcg@10:", round(ndcg_at(va, full), 4))

x = np.load(f"{ART}/phase5/xendcg_d4.npy")
x2 = np.load(f"{ART}/phase5/xendcg2_d4.npy")
two = rank_avg(va["search_id"], [x, x2], [0.5, 0.5])
print("two_seeds:", round(ndcg_at(va, two), 4))
for w in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
    sc = rank_avg(va["search_id"], [x, x2, full], [0.5 * (1 - w), 0.5 * (1 - w), w])
    print(f"blend w={w:.2f}: {ndcg_at(va, sc):.4f}")
