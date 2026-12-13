"""Phase 9h: веса двух сидов и трёхкомпонентные бленды (только инференс)."""
from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np
import pandas as pd

from rank.metrics import ndcg_at
from rank.models import rank_avg

ART = Path("artifacts")


def comps(day):
    sid = None
    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    out = {"x": x, "x2": x2}
    for nm in ("cat", "xgb"):
        p = ART / "phase9" / f"{nm}_d{day}.npy"
        if p.exists():
            out[nm] = np.load(p)
    lr = ART / "phase6" / f"lr015_d{day}.npy"
    if lr.exists():
        out["lr"] = np.load(lr)
    return out


results = {}
for day in (4, 3, 2):
    feats = pd.read_parquet(ART / "train_features.parquet",
                            columns=["search_id", "item_id", "day", "target"])
    va = feats[feats["day"] == day].reset_index(drop=True)
    sid = va["search_id"]
    c = comps(day)
    rows = {}
    # веса двух сидов
    for w in np.arange(0, 1.0001, 0.1):
        sc = rank_avg(sid, [c["x"], c["x2"]], [1 - w, w])
        rows[f"x{1-w:.1f}_x2{w:.1f}"] = ndcg_at(va, sc)
    # two + cat
    if "cat" in c:
        for wc in (0.05, 0.1, 0.15, 0.2, 0.3):
            sc = rank_avg(sid, [c["x"], c["x2"], c["cat"]],
                          [0.5 * (1 - wc), 0.5 * (1 - wc), wc])
            rows[f"two_cat{wc:.2f}"] = ndcg_at(va, sc)
    # two + lr
    if "lr" in c:
        for wr in (0.1, 0.2, 0.3):
            sc = rank_avg(sid, [c["x"], c["x2"], c["lr"]],
                          [0.5 * (1 - wr), 0.5 * (1 - wr), wr])
            rows[f"two_lr{wr:.2f}"] = ndcg_at(va, sc)
    # x2 + lr
    if "lr" in c:
        for wr in (0.2, 0.3, 0.4):
            sc = rank_avg(sid, [c["x2"], c["lr"]], [1 - wr, wr])
            rows[f"x2_lr{wr:.2f}"] = ndcg_at(va, sc)
    results[day] = rows

tab = pd.DataFrame(results)
base = tab.loc["x0.5_x20.5"]
tab["mean"] = tab.mean(axis=1)
tab["d2_vs_two"] = tab[2] - base[2]
tab["d3_vs_two"] = tab[3] - base[3]
tab["d4_vs_two"] = tab[4] - base[4]
tab["min_vs_two"] = tab[["d2_vs_two", "d3_vs_two", "d4_vs_two"]].min(axis=1)
pd.set_option("display.width", 200)
print("=== NDCG@10 ===")
print(tab.round(4).sort_values("d3_vs_two", ascending=False).to_string())
print("\n=== sorted by worst day vs two ===")
print(tab.round(4).sort_values("min_vs_two", ascending=False)[
    [2, 3, 4, "d2_vs_two", "d3_vs_two", "d4_vs_two", "min_vs_two"]].head(12).to_string())
tab.to_csv(ART / "phase9" / "weights.csv")
