"""Пробник CatBoost YetiRank на дне 4: наша метрика + бленд с two_seeds."""
from __future__ import annotations

import _bootstrap  # noqa: F401

import time

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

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
    pos = (df.groupby("search_id", sort=False)["target"].transform("max") > 0).to_numpy()
    d = work[pos].sort_values("search_id", kind="mergesort").reset_index(drop=True)
    return d


dtr = rank_xy(tr)
dva = rank_xy(va)
print(f"train {dtr.shape} queries={dtr.search_id.nunique():,} "
      f"valid {dva.shape} queries={dva.search_id.nunique():,}", flush=True)

ptr = Pool(dtr[FEATURES], label=dtr["target"], group_id=dtr["search_id"])
pva = Pool(dva[FEATURES], label=dva["target"], group_id=dva["search_id"])

model = CatBoostRanker(
    loss_function="YetiRank", iterations=600, depth=6, learning_rate=0.05,
    l2_leaf_reg=10.0, random_seed=42, od_type="Iter", od_wait=100,
    verbose=50, thread_count=16,
)
t0 = time.time()
model.fit(ptr, eval_set=pva, use_best_model=True)
print(f"trained in {time.time() - t0:.0f}s, best_iter={model.get_best_iteration()}", flush=True)

p = model.predict(dva[FEATURES])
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
