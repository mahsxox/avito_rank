"""Проверка утечки d2: энкодер be3_fold3 учился на позитивах дней 0-2.

Если be_cos для day 2 «помнит» свои train-пары, то:
  * AUC be_cos на day 2 выше, чем на day 3/4 (энкодер их не видел);
  * зазор между be_cos(target>0) и be_cos(target=0) на day 2 больше.

Считаем только запросы с хотя бы одним target>0 — как в оценке NDCG.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ART = Path("artifacts")
COLAB = ART / "colab"


def main() -> int:
    tr = pd.read_parquet(ART / "train_features.parquet",
                         columns=["search_id", "item_id", "day", "target"])
    parts = [pd.read_parquet(COLAB / "be_cos_train.parquet"),
             pd.read_parquet(COLAB / "be_cos_d4.parquet")]
    bc = pd.concat(parts, ignore_index=True).drop_duplicates(
        subset=["search_id", "item_id", "day"], keep="last")
    tr = tr.merge(bc, on=["search_id", "item_id", "day"], how="left")
    assert tr["be_cos"].notna().all()

    tr["pos_query"] = tr.groupby("search_id", sort=False)["target"].transform("max") > 0
    ev = tr[tr["pos_query"]]

    print(f"{'day':>3} {'seen':>5} {'rows':>8} {'pos%':>6} {'auc':>7} "
          f"{'mean_pos':>9} {'mean_neg':>9} {'gap':>7}")
    for d, g in ev.groupby("day"):
        seen = d < 3  # энкодер be3_fold3 видел позитивы дней 0-2
        y = (g["target"].to_numpy() > 0).astype(int)
        s = g["be_cos"].to_numpy(dtype=np.float64)
        auc = roc_auc_score(y, s) if len(np.unique(y)) > 1 else float("nan")
        mp = float(s[y == 1].mean()) if (y == 1).any() else float("nan")
        mn = float(s[y == 0].mean()) if (y == 0).any() else float("nan")
        print(f"{d:>3} {str(seen):>5} {len(g):>8,} {100*y.mean():>5.2f}% {auc:>7.4f} "
              f"{mp:>9.4f} {mn:>9.4f} {mp - mn:>7.4f}")

    # насколько day 2 выделяется относительно невиденных дней 3-4
    seen_auc = ev[ev["day"] < 3].groupby("day").apply(
        lambda g: roc_auc_score((g["target"] > 0).astype(int), g["be_cos"]))
    unseen_auc = ev[ev["day"] >= 3].groupby("day").apply(
        lambda g: roc_auc_score((g["target"] > 0).astype(int), g["be_cos"]))
    print(f"\nAUC seen   mean={seen_auc.mean():.4f} {seen_auc.round(4).to_dict()}")
    print(f"AUC unseen mean={unseen_auc.mean():.4f} {unseen_auc.round(4).to_dict()}")
    print(f"разрыв seen-unseen = {seen_auc.mean() - unseen_auc.mean():+.4f}")

    # доля train-пар энкодера, которые встречаются в позитивах дня 2
    m = pd.read_json("colab_bundle/manifest.json", typ="series")
    print("\nmanifest:", dict(m) if not isinstance(m, pd.Series) else m.to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
