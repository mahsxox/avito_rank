"""Phase 9g: распределение качества seed-bag'ов.

two_seeds на d3 (0.2984) выше обоих компонент (0.2974/0.2980) — усреднение
сидов реально помогает. Но bag4 попал на слабые сиды. Обучаем ещё пару сидов
и смотрим на ВСЕ подмножества размера 3..6: среднее/мин/макс NDCG.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank.features import FEATURES
from rank.metrics import ndcg_at
from rank.models import XENDCG_PARAMS, XENDCG_PARAMS_2, predict, rank_avg, train_generic

ART = Path("artifacts")
OUT = ART / "phase9"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get(day, tr, va, name, params):
    path = OUT / f"ps_{name}_d{day}.npy"
    if path.exists():
        return np.load(path)
    t0 = time.time()
    m = train_generic(tr, va, params, features=FEATURES, kind="rank",
                      rounds=3500, early_stopping=100)
    p = predict(m, va).astype(np.float32)
    np.save(path, p)
    log(f"{name:>4}: ndcg={ndcg_at(va, p):.4f} iter={m.best_iteration} "
        f"({time.time() - t0:.0f} c)")
    return p


def main() -> None:
    full = pd.read_parquet(ART / "train_features.parquet")
    for day in (4, 3):
        tr = full[full["day"] < day].reset_index(drop=True)
        va = full[full["day"] == day].reset_index(drop=True)
        sid = va["search_id"]

        pool = {}
        # готовые
        pool["x42"] = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
        pool["x7"] = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
        for nm, f in (("s13", "xendcg_s13"), ("s21", "xendcg_s21")):
            p = OUT / f"{f}_d{day}.npy"
            if p.exists():
                pool[nm] = np.load(p)
        # новые чистые сиды той же рецептуры
        pool["s14"] = get(day, tr, va, "s14", dict(XENDCG_PARAMS, seed=14))
        pool["s15"] = get(day, tr, va, "s15", dict(XENDCG_PARAMS, seed=15))
        pool["s17"] = get(day, tr, va, "s17", dict(XENDCG_PARAMS_2, seed=17))

        two = rank_avg(sid, [pool["x42"], pool["x7"]], [0.5, 0.5])
        base = ndcg_at(va, two)
        log(f"--- day {day}: two={base:.4f}; singles=" +
            ", ".join(f"{k}={ndcg_at(va,v):.4f}" for k, v in pool.items()))

        rows = []
        names = list(pool)
        for r in range(2, 7):
            for combo in itertools.combinations(names, r):
                if not ({"x42", "x7"} <= set(combo)):
                    continue
                sc = rank_avg(sid, [pool[c] for c in combo], [1.0] * len(combo))
                rows.append({"day": day, "bag": "+".join(combo), "k": r,
                             "ndcg": float(ndcg_at(va, sc)),
                             "delta": float(ndcg_at(va, sc)) - base})
        tab = pd.DataFrame(rows)
        print(f"\n=== day {day}: bags containing x42+x7 (base two={base:.4f}) ===")
        print(tab.groupby("k")["delta"].agg(
            ["count", "mean", "std", "min", "max"]).round(4).to_string())
        best = tab.sort_values("ndcg", ascending=False).head(8)
        print("\nтоп-8 bag'ов:")
        print(best[["bag", "k", "ndcg", "delta"]].to_string(index=False))
        tab.to_csv(OUT / f"pureseed_subsets_d{day}.csv", index=False)


if __name__ == "__main__":
    main()
