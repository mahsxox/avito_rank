"""Phase 10b: важность признаков и корректное сравнение дрейфа (test vs day 4).

Дрейф к среднему train обманчив: для test-истории доступно 5 дней, а для
среднего train-дня — 2. Сравниваем test с днём 4 (4 дня истории) — это
фронтир, по которому финальная модель видит максимум истории.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ART = Path("artifacts")

with open(ART / "models" / "final_xendcg.pkl", "rb") as f:
    model = pickle.load(f)
imp = pd.Series(model.feature_importance("gain"), index=model.feature_name())
imp = (imp / imp.sum()).sort_values(ascending=False)
print("=== top-30 признаков по gain ===")
print(imp.head(30).round(4).to_string())
imp.to_csv(ART / "phase10_importance.csv", header=["gain_share"])
print(f"\nдоля истории (ih_/qi_/q_freq/q_tgt/item_seen) в gain: "
      f"{imp[[i for i in imp.index if i.startswith(('ih_','qi_','q_freq','q_tgt')) or i=='item_seen']].sum():.4f}")

tr = pd.read_parquet(ART / "train_features.parquet")
te = pd.read_parquet(ART / "test_features.parquet")
d4 = tr[tr["day"] == 4]
num = [c for c in te.columns if c not in ("search_id", "item_id", "day", "target")
       and pd.api.types.is_numeric_dtype(te[c])]
rows = []
for c in num:
    a = d4[c].astype(np.float64)
    b = te[c].astype(np.float64)
    sd = a.std()
    rows.append({"feature": c, "mean_d4": a.mean(), "mean_te": b.mean(),
                 "std_diff_vs_d4": (b.mean() - a.mean()) / sd if sd > 0 else np.nan,
                 "zero_d4": (a == 0).mean(), "zero_te": (b == 0).mean()})
dr = pd.DataFrame(rows)
dr["abs"] = dr["std_diff_vs_d4"].abs()
dr = dr.sort_values("abs", ascending=False)
print("\n=== top-20 дрейфа test vs day 4 ===")
print(dr.head(20)[["feature", "mean_d4", "mean_te", "std_diff_vs_d4",
                   "zero_d4", "zero_te"]].round(4).to_string(index=False))
dr.to_csv(ART / "phase10_drift_vs_d4.csv", index=False)

print("\n=== пересечение с важными признаками (top-40 по gain) ===")
top = set(imp.head(40).index)
print(dr[dr["feature"].isin(top)].head(20)[
    ["feature", "mean_d4", "mean_te", "std_diff_vs_d4"]].round(4).to_string(index=False))

print("\n=== pctr по дням train и test ===")
for d in range(5):
    s = tr.loc[tr["day"] == d, "pctr"]
    print(f"train day {d}: mean={s.mean():.4f} p50={s.median():.4f} "
          f"p99={s.quantile(.99):.4f} max={s.max():.4f} >0.6: {(s > 0.6).mean():.4%}")
s = te["pctr"]
print(f"test      : mean={s.mean():.4f} p50={s.median():.4f} "
      f"p99={s.quantile(.99):.4f} max={s.max():.4f} >0.6: {(s > 0.6).mean():.4%}")
for d in sorted(te["day"].unique()):
    s = te.loc[te["day"] == d, "pctr"]
    print(f"  test day {d}: mean={s.mean():.4f} p99={s.quantile(.99):.4f} max={s.max():.4f}")

print("\n=== история по дням (test vs day4) ===")
for c in ("q_freq", "log_q_freq", "q_tgt", "item_seen", "ih_n", "ih_tgt", "q_all_freq"):
    if c not in tr.columns:
        continue
    vals = " ".join(f"d{d}={tr.loc[tr.day==d, c].mean():.3f}" for d in range(5))
    print(f"{c:>16}: {vals} | test={te[c].mean():.3f}")
