"""Phase 10: глубокий аудит подготовки данных и сдвига train->test.

Проверяем:
  1. геометрию: кандидатов/запрос, позитивы/запрос, уникальность search_id;
  2. покрытие: новые item_id и тексты запросов в test;
  3. дрейф признаков train(days 0-4) -> test(days 8-12): standardized mean diff;
  4. NaN/холодные признаки (история) в test;
  5. распределение pctr и цены.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np
import pandas as pd

ART = Path("artifacts")
FEATS = ART / "train_features.parquet"
TESTF = ART / "test_features.parquet"


def main() -> None:
    raw_tr = pd.read_csv("data/train.csv.gz",
                         usecols=["search_id", "item_id", "day", "query", "target"],
                         dtype={"search_id": "string", "item_id": "string", "query": "string"})
    raw_te = pd.read_csv("data/test.csv.gz",
                         usecols=["search_id", "item_id", "day", "query", "price", "pctr"],
                         dtype={"search_id": "string", "item_id": "string", "query": "string"})
    print("=== 1. геометрия ===")
    print(f"train rows={len(raw_tr):,} queries={raw_tr.search_id.nunique():,} "
          f"dup_pairs={raw_tr.duplicated(['search_id','item_id']).sum():,} "
          f"sid_on_multiple_days={raw_tr.groupby('search_id')['day'].nunique().gt(1).sum():,}")
    print(f"test  rows={len(raw_te):,} queries={raw_te.search_id.nunique():,} "
          f"dup_pairs={raw_te.duplicated(['search_id','item_id']).sum():,} "
          f"sid_on_multiple_days={raw_te.groupby('search_id')['day'].nunique().gt(1).sum():,}")
    g = raw_tr.groupby("search_id", sort=False)
    cnt = g.size()
    pos = raw_tr[raw_tr.target > 0].groupby("search_id", sort=False).size()
    print(f"train candidates/query: min={cnt.min()} p50={cnt.median():.0f} "
          f"mean={cnt.mean():.1f} max={cnt.max()}")
    print(f"train positives/query (among pos queries): mean={pos.mean():.2f} "
          f"max={pos.max()}")
    tcnt = raw_te.groupby("search_id", sort=False).size()
    print(f"test  candidates/query: min={tcnt.min()} p50={tcnt.median():.0f} "
          f"mean={tcnt.mean():.1f} max={tcnt.max()}")

    print("\n=== 2. покрытие test train'ом ===")
    tr_items = set(raw_tr.item_id)
    tr_texts = set(raw_tr["query"].str.lower().str.strip())
    print(f"test items seen in train: {raw_te.item_id.isin(tr_items).mean():.1%}")
    print(f"test query texts seen in train: "
          f"{raw_te['query'].str.lower().str.strip().isin(tr_texts).mean():.1%}")

    print("\n=== 3. дрейф признаков train -> test ===")
    tr = pd.read_parquet(FEATS)
    te = pd.read_parquet(TESTF)
    num = [c for c in te.columns if c not in ("search_id", "item_id", "day", "target")
           and pd.api.types.is_numeric_dtype(te[c])]
    rows = []
    for c in num:
        a = tr[c].astype(np.float64)
        b = te[c].astype(np.float64)
        sd = a.std()
        rows.append({
            "feature": c,
            "mean_tr": a.mean(), "mean_te": b.mean(),
            "sd_tr": sd,
            "std_diff": (b.mean() - a.mean()) / sd if sd > 0 else np.nan,
            "nan_tr": a.isna().mean(), "nan_te": b.isna().mean(),
            "zero_tr": (a == 0).mean(), "zero_te": (b == 0).mean(),
        })
    drift = pd.DataFrame(rows)
    drift["abs_diff"] = drift["std_diff"].abs()
    drift = drift.sort_values("abs_diff", ascending=False)
    print(drift.head(20)[["feature", "mean_tr", "mean_te", "sd_tr", "std_diff",
                          "zero_tr", "zero_te"]].round(4).to_string(index=False))
    drift.to_csv(ART / "phase10_drift.csv", index=False)

    print("\n=== 4. самые холодные/дырявые признаки в test ===")
    cold = drift.copy()
    cold["nan_jump"] = cold["nan_te"] - cold["nan_tr"]
    cold["zero_jump"] = cold["zero_te"] - cold["zero_tr"]
    print(cold.sort_values("nan_jump", ascending=False).head(12)[
        ["feature", "nan_tr", "nan_te", "zero_tr", "zero_te"]].round(4).to_string(index=False))

    print("\n=== 5. pctr / price: train vs test ===")
    for c in ("pctr", "price"):
        if c in tr.columns:
            q = [0, .01, .1, .5, .9, .99, 1]
            print(f"{c}:")
            print("  train:", np.round(tr[c].quantile(q).values, 3))
            print("  test :", np.round(te[c].quantile(q).values, 3))

    print("\n=== 6. train target по дням ===")
    print(raw_tr.groupby("day").agg(
        rows=("target", "size"),
        queries=("search_id", "nunique"),
        pos=("target", lambda s: int((s > 0).sum())),
        t3=("target", lambda s: int((s == 3).sum()))).to_string())


if __name__ == "__main__":
    main()
