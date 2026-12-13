"""Проверка: несёт ли порядок строк внутри search_id в исходном CSV сигнал.

Если платформа отдала кандидатов в порядке своей выдачи, позиция в файле
коррелирует с target. Это был бы бесплатный признак.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

cols = ["search_id", "item_id", "day", "target"]
df = pd.read_csv("data/train.csv.gz", usecols=cols,
                 dtype={"search_id": "string", "item_id": "string"})
df["pos"] = df.groupby("search_id", sort=False).cumcount()
df["n"] = df.groupby("search_id", sort=False)["item_id"].transform("size")

# средний target по относительной позиции
df["rel"] = df["pos"] / (df["n"] - 1).replace(0, np.nan)
bins = pd.cut(df["rel"], bins=np.linspace(0, 1, 11), include_lowest=True)
tab = df.groupby(bins, observed=True).agg(
    rows=("target", "size"), pos_rate=("target", lambda s: (s > 0).mean()),
    mean_target=("target", "mean"))
print("=== target by relative position within query ===")
print(tab.to_string())

# топ-1 позиция: доля положительных
first = df[df["pos"] == 0]
print(f"\npos=0: pos_rate={(first.target > 0).mean():.4f} rows={len(first):,}")
print(f"all:   pos_rate={(df.target > 0).mean():.4f} rows={len(df):,}")

# корреляция позиции и target
from scipy.stats import spearmanr
sub = df.sample(min(500_000, len(df)), random_state=0)
r, p = spearmanr(sub["pos"], sub["target"])
print(f"\nspearman(pos, target) on {len(sub):,}: r={r:+.4f} p={p:.2e}")

# сохраним признак pos для быстрого теста в GBM
out = df[["search_id", "item_id", "day", "pos", "rel"]].copy()
out.to_parquet("artifacts/train_pos.parquet", index=False)
print("saved artifacts/train_pos.parquet")
