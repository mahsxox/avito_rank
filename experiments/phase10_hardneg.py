"""Phase 10i: hard-negative binary ranker.

Обычный click-модель учится на ВСЕХ строках (лёгкие негативы). Здесь — только
позитивные выдачи, а негативы — top-K по pctr внутри выдачи (трудные).
Цель: точнее отделять позитивы от сильных конкурентов в top-10.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from rank.features import FEATURES
from rank.metrics import ndcg_at
from rank.models import BINARY_PARAMS, rank_avg

ART = Path("artifacts")
OUT = ART / "phase9"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def hard_subset(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Позитивы + top-k негативов по pctr внутри каждой позитивной выдачи."""
    pos_q = df.groupby("search_id", sort=False)["target"].transform("max") > 0
    d = df[pos_q].copy()
    d["_rk"] = d.groupby("search_id", sort=False)["pctr"].rank(
        ascending=False, method="first")
    keep = (d["target"] > 0) | (d["_rk"] <= k)
    return d[keep].drop(columns="_rk")


def main() -> None:
    full = pd.read_parquet(ART / "train_features.parquet")
    K = 20
    rows = []
    for day in (4, 3):
        tr = full[full["day"] < day]
        va = full[full["day"] == day].reset_index(drop=True)
        sid = va["search_id"]
        x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
        x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
        two = rank_avg(sid, [x, x2], [0.5, 0.5])
        base = ndcg_at(va, two)

        path = OUT / f"hn{K}_d{day}.npy"
        if path.exists():
            p = np.load(path)
        else:
            dtr = hard_subset(tr, K)
            dva = hard_subset(va, K)
            log(f"day {day}: train={len(dtr):,} (pos={int((dtr.target > 0).sum()):,}) "
                f"val={len(dva):,}")
            ytr = (dtr["target"] > 0).astype(np.int8).to_numpy()
            yva = (dva["target"] > 0).astype(np.int8).to_numpy()
            params = dict(BINARY_PARAMS, seed=42)
            dtrain = lgb.Dataset(dtr[FEATURES], label=ytr,
                                 categorical_feature="auto", free_raw_data=False)
            dvalid = lgb.Dataset(dva[FEATURES], label=yva, reference=dtrain,
                                 categorical_feature="auto")
            t0 = time.time()
            model = lgb.train(params, dtrain, num_boost_round=3000,
                              valid_sets=[dvalid],
                              callbacks=[lgb.early_stopping(100, verbose=False)])
            p = model.predict(va[FEATURES]).astype(np.float32)
            np.save(path, p)
            log(f"day {day}: kn={model.best_iteration} "
                f"score={model.best_score['valid_0']} "
                f"({time.time() - t0:.0f} c) ndcg={ndcg_at(va, p):.4f}")

        # одиночный скор и бленды
        row = {"day": day, "base": base, "single": ndcg_at(va, p)}
        for w in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
            sc = rank_avg(sid, [x, x2, p], [0.5 * (1 - w), 0.5 * (1 - w), w])
            row[f"blend{w:.2f}"] = ndcg_at(va, sc)
        # добавить hard-neg поверх готового click-ансамбля
        click = np.load(ART / "phase5" / f"click_d{day}.npy")
        for w in (0.1, 0.2):
            sc = rank_avg(sid, [x, x2, click, p], [0.4, 0.4, 0.1 * (2 / w), w])
            row[f"xclick_hn{w:.1f}"] = ndcg_at(va, sc)
        rows.append(row)

    tab = pd.DataFrame(rows).set_index("day")
    print("\n=== NDCG@10 ===")
    print(tab.round(4).to_string())
    b = tab["base"]
    print("\n=== delta vs two_seeds ===")
    print((tab.sub(b, axis=0)).round(4).to_string())
    tab.to_csv(OUT / f"hardneg_k{K}.csv")


if __name__ == "__main__":
    main()
