"""
Phase 5: финальный отбор рецепта ансамбля на трёх отложенных днях (4, 3, 2).

Кандидаты обучаются одинаковыми финальными параметрами на каждом дне.
День 2 — контрольный: он не участвовал в подборе гиперпараметров.
Рецепт выбираем по среднему NDCG@10 и по худшему дню, а не по одному дню.

Запуск: python experiments/phase5.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank.features import FEATURES, FEATURES_NO_ITEM
from rank.metrics import ndcg_at
from rank.models import (
    BINARY_PARAMS, MODELS, MULTICLASS_PARAMS, XENDCG_PARAMS, predict,
    rank_avg, train_generic,
)

ART = Path("artifacts")
OUT = ART / "phase5"
DAYS = [4, 3, 2]
TWEEDIE = MODELS["tweedie"]["params"]
X2 = MODELS["xendcg2"]["params"]

JOBS = [
    ("xendcg", "rank", XENDCG_PARAMS, FEATURES),
    ("xendcg2", "rank", X2, FEATURES),
    ("no_item", "rank", X2, FEATURES_NO_ITEM),
    ("multiclass", "multiclass", MULTICLASS_PARAMS, FEATURES),
    ("click", "binary", BINARY_PARAMS, FEATURES),
    ("tweedie", "regression", TWEEDIE, FEATURES),
]

RECIPES = {
    "single": {"xendcg": 1.0},
    "two_seeds": {"xendcg": 0.5, "xendcg2": 0.5},
    "x_click": {"xendcg": 0.8, "click": 0.2},
    "x2_click": {"xendcg": 0.45, "xendcg2": 0.35, "click": 0.2},
    "x_tw": {"xendcg": 0.6, "tweedie": 0.4},
    "x_x2_tw": {"xendcg": 0.5, "xendcg2": 0.25, "tweedie": 0.25},
    "all_equal": {n: 1 / len(JOBS) for n, *_ in JOBS},
    "mix5": {"xendcg": 0.5, "xendcg2": 0.2, "tweedie": 0.15, "click": 0.1,
             "multiclass": 0.05},
    "mix_nomc": {"xendcg": 0.5, "xendcg2": 0.2, "tweedie": 0.15, "click": 0.15},
    "mix6": {"xendcg": 0.45, "xendcg2": 0.2, "tweedie": 0.12, "click": 0.1,
             "multiclass": 0.08, "no_item": 0.05},
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ensure_day(feats: pd.DataFrame, day: int, rounds: int = 2500) -> None:
    if all((OUT / f"{n}_d{day}.npy").exists() for n, *_ in JOBS):
        return
    tr = feats[feats["day"] < day].reset_index(drop=True)
    va = feats[feats["day"] == day].reset_index(drop=True)
    log(f"--- обучаю кандидатов на дне {day}: train={len(tr):,} ---")
    for name, kind, params, cols in JOBS:
        t0 = time.time()
        m = train_generic(tr, va, params, features=cols, kind=kind,
                          rounds=rounds, early_stopping=150)
        p = predict(m, va)
        np.save(OUT / f"{name}_d{day}.npy", p.astype(np.float32))
        log(f"{name:>12}: {ndcg_at(va, p):.4f} iter={m.best_iteration} "
            f"({time.time() - t0:.0f} c)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feats = pd.read_parquet(ART / "train_features.parquet")
    frames = {d: feats[feats["day"] == d].reset_index(drop=True) for d in DAYS}

    # день 2 уже посчитан в phase4 теми же параметрами — переиспользуем
    for name, *_ in JOBS:
        src = ART / "phase4" / f"{name}_d2.npy"
        dst = OUT / f"{name}_d2.npy"
        if src.exists() and not dst.exists():
            np.save(dst, np.load(src))

    for day in DAYS:
        ensure_day(feats, day)

    scores = {}
    for name, *_ in JOBS:
        scores[name] = {d: np.load(OUT / f"{name}_d{d}.npy") for d in DAYS}

    rows = []
    for rec_name, weights in RECIPES.items():
        per = {}
        for d in DAYS:
            ws = [(scores[n][d], w) for n, w in weights.items() if n in scores]
            per[d] = float(ndcg_at(frames[d], rank_avg(
                frames[d]["search_id"], [p for p, _ in ws], [w for _, w in ws])))
        mean = float(np.mean(list(per.values())))
        rows.append({"recipe": rec_name, "mean": mean, "min": min(per.values()),
                     **{f"d{d}": per[d] for d in DAYS}})

    tab = pd.DataFrame(rows).sort_values("mean", ascending=False)
    print("\n=== PHASE 5: рецепты на днях 4/3/2 ===")
    print(tab.round(4).to_string(index=False))
    tab.to_csv(OUT / "recipes.csv", index=False)
    (OUT / "recipes.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
