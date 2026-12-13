"""Диагностика вклада target=3 vs target=1 в NDCG@10."""
from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np
import pandas as pd

from rank.metrics import ndcg_per_query
from rank.models import rank_avg

ART = Path("artifacts")
feats = pd.read_parquet(ART / "train_features.parquet",
                        columns=["search_id", "item_id", "day", "target"])

for day in (4, 3):
    va = feats[feats["day"] == day].reset_index(drop=True)
    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    two = rank_avg(va["search_id"], [x, x2], [0.5, 0.5])
    pq = ndcg_per_query(va, two)
    g = va.groupby("search_id", sort=False)["target"]
    has3 = (g.transform("max") == 3)
    has_any = g.transform("max") > 0
    q = va[has_any].copy()
    q["_pq"] = pq.reindex(q.index).to_numpy()
    q["_has3"] = has3[has_any].to_numpy()
    # rank of best item per query
    q["_score"] = two[has_any.to_numpy()]
    q = q.sort_values(["search_id", "_score", "item_id"],
                      ascending=[True, False, True], kind="mergesort")
    q["_rank"] = q.groupby("search_id", sort=False).cumcount() + 1
    best = q.loc[q.groupby("search_id", sort=False)["target"].idxmax()]
    print(f"\n=== day {day} ===")
    print(f"queries with positive: {q.search_id.nunique():,}")
    print(f"  with target=3: {best['_has3'].sum():,} ({best['_has3'].mean():.1%})")
    print(f"  NDCG all={pq.mean():.4f} | has3={q[q._has3]._pq.mean():.4f} "
          f"| no3={q[~q._has3]._pq.mean():.4f}")
    for k in (1, 3, 5, 10, 20):
        hit = (best["_rank"] <= k).mean()
        print(f"  best-positive in top-{k}: {hit:.1%}")
    if (best["_has3"]).any():
        b3 = best[best["_has3"]]
        for k in (1, 3, 5, 10, 20):
            print(f"  target=3 item in top-{k}: {(b3['_rank'] <= k).mean():.1%}")
