"""Phase 10c: проверка сырых данных на аномалии и скрытые колонки."""
from __future__ import annotations

import _bootstrap  # noqa: F401

import gzip
import pandas as pd
import numpy as np

print("=== заголовки файлов ===")
for f in ("data/train.csv.gz", "data/test.csv.gz"):
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        print(f, "->", fh.readline().strip())

tr = pd.read_csv("data/train.csv.gz",
                 usecols=["search_id", "item_id", "day", "query", "title", "price",
                          "category", "location_id", "pctr", "target"],
                 dtype={"search_id": "string", "item_id": "string",
                        "query": "string", "title": "string"})
te = pd.read_csv("data/test.csv.gz",
                 usecols=["search_id", "item_id", "day", "query", "title", "price",
                          "category", "location_id", "pctr"],
                 dtype={"search_id": "string", "item_id": "string",
                        "query": "string", "title": "string"})
print("\n=== item_id: согласованность title/price/category ===")


def consistency(df, name):
    g = df.groupby("item_id", sort=False)
    multi_title = g["title"].nunique()
    multi_price = g["price"].nunique()
    multi_cat = g["category"].nunique()
    print(f"{name}: items={len(multi_title):,} "
          f"multi_title={(multi_title > 1).sum():,} ({(multi_title > 1).mean():.2%}) "
          f"multi_price={(multi_price > 1).sum():,} "
          f"multi_cat={(multi_cat > 1).sum():,}")


consistency(tr, "train")
consistency(te, "test")

print("\n=== одна и та же пара item_id в train и test с разным title ===")
a = tr.groupby("item_id")["title"].first()
b = te.groupby("item_id")["title"].first()
common = a.index.intersection(b.index)
print(f"общих item_id: {len(common):,}")
diff = (a.loc[common] != b.loc[common])
print(f"из них с разным title: {diff.sum():,} ({diff.mean():.2%})")

print("\n=== запрос -> категория / локация ===")
for df, name in ((tr, "train"), (te, "test")):
    g = df.groupby("query", sort=False)
    print(f"{name}: queries={g.ngroups:,} "
          f"multi_cat={(g['category'].nunique() > 1).mean():.1%} "
          f"multi_loc={(g['location_id'].nunique() > 1).mean():.1%}")

print("\n=== аномалии значений ===")
for df, name in ((tr, "train"), (te, "test")):
    print(f"{name}: price<0={(df.price < 0).sum():,} price==0={(df.price == 0).sum():,} "
          f"price.isna={df.price.isna().sum():,} pctr.isna={df.pctr.isna().sum():,} "
          f"pctr>1={(df.pctr > 1).sum():,} pctr<0={(df.pctr < 0).sum():,}")
    print(f"    query empty={(df['query'].fillna('') == '').sum():,} "
          f"title empty={(df['title'].fillna('') == '').sum():,} "
          f"query dup-text share={1 - df['query'].nunique() / len(df):.1%}")

print("\n=== target vs число позитивов ===")
print(tr.groupby("target").size().to_string())
print("\n=== есть ли target в test (по факту чтения всех колонок) ===")
with gzip.open("data/test.csv.gz", "rt", encoding="utf-8") as fh:
    hdr = fh.readline().strip().split(",")
print("колонки test:", hdr)
