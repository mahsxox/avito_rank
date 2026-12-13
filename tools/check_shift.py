"""Сравнение train/test и дней между собой — для калибровки валидации."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from rank.features import FEATURES


def main(art: str = "artifacts", data_dir: str = "data") -> None:
    tr = pd.read_parquet(os.path.join(art, "train_features.parquet"))
    te = pd.read_parquet(os.path.join(art, "test_features.parquet"))

    print(f"train: {len(tr):,}, test: {len(te):,}")
    print("\nдни train:")
    pos_share = (tr.groupby(["day", "search_id"])["target"].max() > 0).groupby("day").mean()
    days = tr.groupby("day").agg(rows=("target", "size"),
                                 searches=("search_id", "nunique"),
                                 target_mean=("target", "mean"))
    days["positive_search_share"] = pos_share
    print(days.to_string())

    if (Path(data_dir) / "test.csv.gz").exists():
        raw_tr = pd.read_csv(os.path.join(data_dir, "train.csv.gz"),
                             usecols=["search_id", "item_id", "query"])
        raw_te = pd.read_csv(os.path.join(data_dir, "test.csv.gz"),
                             usecols=["search_id", "item_id", "query"])
        tr_items, te_items = set(raw_tr.item_id), set(raw_te.item_id)
        tr_q, te_q = set(raw_tr["query"].dropna()), set(raw_te["query"].dropna())
        print(f"\nпересечение item_id train/test: {len(tr_items & te_items) / max(1, len(te_items)):.3f}")
        print(f"пересечение query train/test:  {len(tr_q & te_q) / max(1, len(te_q)):.3f}")

    rows = []
    for c in FEATURES:
        if c not in tr.columns or c not in te.columns:
            continue
        a, b = tr[c].astype(np.float64), te[c].astype(np.float64)
        std = a.std()
        rows.append({
            "feature": c,
            "train_mean": a.mean(),
            "test_mean": b.mean(),
            "train_missing": a.isna().mean(),
            "test_missing": b.isna().mean(),
            "std_diff": (b.mean() - a.mean()) / (std if std and std > 0 else 1),
        })
    res = pd.DataFrame(rows)
    res["abs_diff"] = res["std_diff"].abs()
    print("\nтоп-20 сдвигов train -> test (в стандартных отклонениях train):")
    print(res.sort_values("abs_diff", ascending=False).head(20)
          .drop(columns="abs_diff").round(4).to_string(index=False))
    Path(art).mkdir(exist_ok=True)
    res.to_csv(os.path.join(art, "shift.csv"), index=False)
    print(f"\nсохранено {os.path.join(art, 'shift.csv')}")


if __name__ == "__main__":
    main()
