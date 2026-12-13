"""Инспекция промахов: где текущая модель теряет NDCG."""
from __future__ import annotations

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from rank.models import rank_avg
from rank.metrics import ndcg_per_query

ART = "artifacts"
day = 3
f = pd.read_parquet(f"{ART}/train_features.parquet")
raw = pd.read_csv("data/train.csv.gz", usecols=["search_id","item_id","day","query","title","category","location_id","price","pctr","target"],
                   dtype={"search_id":"string","item_id":"string","query":"string","title":"string"})
raw["search_id"] = raw["search_id"].astype(str)
raw["item_id"] = raw["item_id"].astype(str)
f["search_id"] = f["search_id"].astype(str)
f["item_id"] = f["item_id"].astype(str)
v = f[f.day==day].merge(raw[["search_id","item_id","day","query","title","category","location_id"]], on=["search_id","item_id","day"], how="left")
sid = v["search_id"].to_numpy()
x=np.load(f"{ART}/phase5/xendcg_d{day}.npy"); x2=np.load(f"{ART}/phase5/xendcg2_d{day}.npy")
v["score"] = rank_avg(sid,[x,x2],[.5,.5])
v["rk"] = v.groupby("search_id")["score"].rank(ascending=False, method="first")
pq = ndcg_per_query(v, v["score"].to_numpy())
v["qndcg"] = v["search_id"].map(pq)

# worst positive queries
q = v.groupby("search_id").agg(ndcg=("qndcg","first"), n=("item_id","size"), npos=("target",lambda s:int((s>0).sum())),
    query=("query","first"), cat=("category","first")).dropna(subset=["ndcg"])
bad = q.sort_values(["ndcg","npos"], ascending=[True,False]).head(20).index

def show(sidv):
    g = v[v.search_id==sidv].sort_values("score", ascending=False).head(12)
    cols = ["rk","target","pctr","score","price","q_in_title","wqcov","ccos","c24","item_seen","qi_tgt_sm","ih_tgt_sm","title"]
    cols = [c for c in cols if c in g.columns]
    print(f"\n=== sid={sidv} ndcg={g.qndcg.iloc[0]:.3f} query={g['query'].iloc[0]!r} cat={g['category'].iloc[0]} ===")
    print(g[cols].to_string(index=False))

for s in bad[:8]:
    show(s)

# summary: where are positives ranked?
pos = v[v.target>0].copy()
print("\n=== rank distribution of positive items ===")
print(pos["rk"].describe().to_string())
print("share in top10:", (pos.rk<=10).mean())
print("share in top5:", (pos.rk<=5).mean())
print("share in top1:", (pos.rk<=1).mean())
print("share rank>20:", (pos.rk>20).mean())

# when positive is ranked badly, what wins?
bad_pos = pos[pos.rk>10].merge(v[["search_id","item_id","rk","score","pctr","target","title","q_in_title","wqcov","ccos","qi_tgt_sm","item_seen"]], on="search_id", suffixes=("_pos","_cand"))
# compare to top1
top1 = v[v.rk==1][["search_id","pctr","score","q_in_title","wqcov","ccos","qi_tgt_sm","item_seen","target","price","title"]].rename(columns=lambda c: c+"_t1" if c!="search_id" else c)
bp = pos[pos.rk>10].merge(top1, on="search_id")
print("\n=== bad positives (rank>10) vs top1 of same query ===")
for col in ["pctr","q_in_title","wqcov","ccos","qi_tgt_sm","item_seen","price"]:
    if col in bp.columns and col+"_t1" in bp.columns:
        print(col, "pos_mean=", bp[col].mean(), "top1_mean=", bp[col+"_t1"].mean())
print("top1 is actual positive:", (bp["target_t1"]>0).mean())
