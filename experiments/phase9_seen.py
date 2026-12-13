"""Сравнение моделей на d4/d3 по срезу seen/unseen текста запроса."""
from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np
import pandas as pd

from rank.metrics import ndcg_at
from rank.models import rank_avg

ART = Path("artifacts")


def norm(s):
    return s.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


train = pd.read_csv("data/train.csv.gz", usecols=["search_id", "day", "query"],
                    dtype={"search_id": "string", "query": "string"})
train["query"] = norm(train["query"])
texts = {d: set(g["query"]) for d, g in train.groupby("day")}
feats = pd.read_parquet(ART / "train_features.parquet",
                        columns=["search_id", "item_id", "day", "target"])

for day in (4, 3):
    va = feats[feats["day"] == day].reset_index(drop=True)
    q = train.loc[train["day"] == day, ["search_id", "query"]].drop_duplicates("search_id")
    m = va[["search_id"]].merge(q, on="search_id", how="left")
    old = set().union(*(texts[d] for d in range(day)))
    seen = m["query"].isin(old).to_numpy()
    print(f"\n=== day {day}: seen rows={int(seen.sum()):,} unseen={int((~seen).sum()):,}")

    preds = {}
    for name in ("xendcg", "xendcg2", "click", "multiclass", "tweedie", "no_item"):
        p = ART / "phase5" / f"{name}_d{day}.npy"
        if p.exists():
            preds[name] = np.load(p)
    preds["cat"] = np.load(ART / "phase9" / f"cat_d{day}.npy")
    preds["xgb"] = np.load(ART / "phase9" / f"xgb_d{day}.npy")

    sid = va["search_id"]
    variants = dict(preds)
    variants["two"] = rank_avg(sid, [preds["xendcg"], preds["xendcg2"]], [0.5, 0.5])
    variants["two+cat0.2"] = rank_avg(
        sid, [preds["xendcg"], preds["xendcg2"], preds["cat"]], [0.4, 0.4, 0.2])
    variants["two+cat0.4"] = rank_avg(
        sid, [preds["xendcg"], preds["xendcg2"], preds["cat"]], [0.3, 0.3, 0.4])
    variants["two+noitem0.2"] = rank_avg(
        sid, [preds["xendcg"], preds["xendcg2"], preds["no_item"]], [0.4, 0.4, 0.2])
    variants["two+mc0.2"] = rank_avg(
        sid, [preds["xendcg"], preds["xendcg2"], preds["multiclass"]], [0.4, 0.4, 0.2])
    variants["two+tw0.2"] = rank_avg(
        sid, [preds["xendcg"], preds["xendcg2"], preds["tweedie"]], [0.4, 0.4, 0.2])

    rows = []
    for name, sc in variants.items():
        rows.append({"variant": name,
                     "all": ndcg_at(va, sc),
                     "seen": ndcg_at(va[seen], sc[seen]),
                     "unseen": ndcg_at(va[~seen], sc[~seen])})
    tab = pd.DataFrame(rows).sort_values("seen", ascending=False)
    print(tab.round(4).to_string(index=False))
