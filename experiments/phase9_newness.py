"""Диагностика по тексту запроса: новые vs встречавшиеся ранее.

search_id уникален в пределах дня, поэтому новизна считается по тексту query.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np
import pandas as pd

from rank.metrics import ndcg_at
from rank.models import rank_avg

ART = Path("artifacts")


def norm(s: pd.Series) -> pd.Series:
    return s.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


train = pd.read_csv("data/train.csv.gz", usecols=["search_id", "day", "query"],
                    dtype={"search_id": "string", "query": "string"})
train["query"] = norm(train["query"])
test = pd.read_csv("data/test.csv.gz", usecols=["search_id", "day", "query"],
                   dtype={"search_id": "string", "query": "string"})
test["query"] = norm(test["query"])

texts_by_day = {d: set(g["query"]) for d, g in train.groupby("day")}
train_texts = set(train["query"])
feats = pd.read_parquet(ART / "train_features.parquet",
                        columns=["search_id", "item_id", "day", "target"])

for day in (2, 3, 4):
    va = feats[feats["day"] == day].reset_index(drop=True)
    qtext = train.loc[train["day"] == day, ["search_id", "query"]].drop_duplicates("search_id")
    m = va[["search_id"]].merge(qtext, on="search_id", how="left")
    assert m["query"].notna().all(), f"day {day}: нет текста для части search_id"
    old = set().union(*(texts_by_day[d] for d in range(day)))
    seen = m["query"].isin(old).to_numpy()
    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    two = rank_avg(va["search_id"], [x, x2], [0.5, 0.5])
    print(f"day {day}: rows={len(va):,}, query_texts={m['query'].nunique():,}, "
          f"seen_text_share={seen.mean():.1%}")
    print(f"  all    ndcg={ndcg_at(va, two):.4f}")
    if seen.any():
        print(f"  seen   ndcg={ndcg_at(va[seen], two[seen]):.4f} rows={int(seen.sum()):,}")
    if (~seen).any():
        print(f"  unseen ndcg={ndcg_at(va[~seen], two[~seen]):.4f} rows={int((~seen).sum()):,}")

for d, g in test.groupby("day"):
    seen = g["query"].isin(train_texts)
    print(f"test day {d}: rows={len(g):,} seen_text_share={seen.mean():.1%} "
          f"texts={g['query'].nunique():,}")
seen_all = test["query"].isin(train_texts)
print(f"test all: rows={len(test):,} seen_text_share={seen_all.mean():.1%}")
