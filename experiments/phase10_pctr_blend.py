"""Phase 10h: явное добавление pctr / текстовых скоров в финальный бленд.

Если GBM недо/переоценивает organizer-pctr, небольшой явный вес pctr
в перцентильном бленде даст прирост. Только инференс.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np
import pandas as pd

from rank.metrics import ndcg_at
from rank.models import rank_avg

ART = Path("artifacts")
feats = pd.read_parquet(ART / "train_features.parquet",
                        columns=["search_id", "item_id", "day", "target", "pctr", "ccos", "wqcov"])
rows = {}
for day in (4, 3, 2):
    va = feats[feats["day"] == day].reset_index(drop=True)
    sid = va["search_id"]
    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    base = rank_avg(sid, [x, x2], [0.5, 0.5])
    r = {"base": ndcg_at(va, base)}
    for w in (0.02, 0.05, 0.08, 0.12, 0.2, 0.3):
        r[f"pctr{w:.2f}"] = ndcg_at(va, rank_avg(
            sid, [x, x2, va["pctr"].to_numpy()],
            [0.5 * (1 - w), 0.5 * (1 - w), w]))
    for w in (0.05, 0.1, 0.2):
        r[f"ccos{w:.2f}"] = ndcg_at(va, rank_avg(
            sid, [x, x2, va["ccos"].to_numpy()],
            [0.5 * (1 - w), 0.5 * (1 - w), w]))
        r[f"wqcov{w:.2f}"] = ndcg_at(va, rank_avg(
            sid, [x, x2, va["wqcov"].to_numpy()],
            [0.5 * (1 - w), 0.5 * (1 - w), w]))
    rows[day] = r

tab = pd.DataFrame(rows)
base = tab.loc["base"]
tab["d2"] = tab[2] - base[2]
tab["d3"] = tab[3] - base[3]
tab["d4"] = tab[4] - base[4]
tab["min"] = tab[["d2", "d3", "d4"]].min(axis=1)
pd.set_option("display.width", 200)
print("=== NDCG@10 ===")
print(tab.round(4).sort_values("d3", ascending=False).to_string())
tab.to_csv(ART / "phase9" / "pctr_blend.csv")
