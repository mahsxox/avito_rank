"""Phase 9e: свежесть данных и временной разрыв train->valid.

Тест идёт через 3 дня после train (test day 8-12, train 0-4), а обычная
валидация (train<d, valid=d) разрыва не имеет. Проверяем на дне 4:
  * исключение последнего дня из train (gap 012: 0..2 -> 4);
  * recency-веса exp((day-max)/tau);
  * удаление самого старого дня.
Если свежесть помогает на дне 4, её стоит применить в сабмите.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank.features import FEATURES
from rank.metrics import ndcg_at, ndcg_per_query
from rank.models import XENDCG_PARAMS, predict, train_generic

ART = Path("artifacts")
OUT = ART / "phase9"
BOOT = 5000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def paired_bootstrap(cur: pd.Series, cand: pd.Series, seed: int = 42) -> dict:
    idx = cur.index.intersection(cand.index)
    a = cur.loc[idx].to_numpy(dtype=np.float64)
    b = cand.loc[idx].to_numpy(dtype=np.float64)
    d = b - a
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(0, BOOT, 500):
        take = rng.integers(0, len(d), size=(min(500, BOOT - len(vals)), len(d)))
        vals.append(d[take].mean(axis=1))
    vals = np.concatenate(vals)
    return {"delta": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "ci_low": float(np.percentile(vals, 2.5)),
            "ci_high": float(np.percentile(vals, 97.5)),
            "p_win": float((vals > 0).mean())}


CONFIGS = [
    # name, train days, recency_tau
    ("base_all", None, None),
    ("all_tau1", None, 1.0),
    ("all_tau2", None, 2.0),
    ("all_tau5", None, 5.0),
    ("drop_oldest", "drop_oldest", None),
    ("gap_no_last", "no_last", None),
    ("gap_no_last_tau1", "no_last", 1.0),
    ("gap_no_last_tau5", "no_last", 5.0),
]


def main() -> None:
    feats = pd.read_parquet(ART / "train_features.parquet")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for day in (4, 3):
        tr_all = feats[feats["day"] < day].reset_index(drop=True)
        va = feats[feats["day"] == day].reset_index(drop=True)
        sid = va["search_id"]
        x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
        x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
        from rank.models import rank_avg
        base_two = rank_avg(sid, [x, x2], [0.5, 0.5])
        base_pq = ndcg_per_query(va, base_two)
        log(f"--- day {day}: days={sorted(tr_all.day.unique().tolist())} "
            f"two={ndcg_at(va, base_two):.4f} ---")

        for name, mode, tau in CONFIGS:
            if mode is None:
                tr = tr_all
            elif mode == "drop_oldest":
                dmin = tr_all["day"].min()
                tr = tr_all[tr_all["day"] > dmin].reset_index(drop=True)
            elif mode == "no_last":
                dmax = tr_all["day"].max()
                tr = tr_all[tr_all["day"] < dmax].reset_index(drop=True)
            else:
                raise ValueError(mode)
            path = OUT / f"rec_{name}_d{day}.npy"
            if path.exists():
                p = np.load(path)
            else:
                t0 = time.time()
                m = train_generic(tr, va, XENDCG_PARAMS, features=FEATURES,
                                  kind="rank", rounds=3500, early_stopping=100,
                                  recency_tau=tau)
                p = predict(m, va).astype(np.float32)
                np.save(path, p)
                log(f"{name:>18}: ndcg={ndcg_at(va, p):.4f} iter={m.best_iteration} "
                    f"tr={len(tr):,} ({time.time() - t0:.0f} c)")
            stat = paired_bootstrap(base_pq, ndcg_per_query(va, p))
            sc_two = rank_avg(sid, [x, x2, p], [0.4, 0.4, 0.2])
            rows.append({"day": day, "variant": name, "tau": tau,
                         "ndcg@10": float(ndcg_at(va, p)), **stat,
                         "ndcg_blend": float(ndcg_at(va, sc_two)),
                         "delta_blend": paired_bootstrap(
                             base_pq, ndcg_per_query(va, sc_two))["delta"]})
        pd.DataFrame(rows).to_csv(OUT / "recency_results.csv", index=False)

    tab = pd.DataFrame(rows)
    print("\n=== single: NDCG@10 ===")
    print(tab.pivot_table(index="variant", columns="day", values="ndcg@10")
          .round(4).assign(mean=lambda d: d.mean(axis=1))
          .sort_values("mean", ascending=False).to_string())
    print("\n=== single: delta vs two_seeds ===")
    print(tab.pivot_table(index="variant", columns="day", values="delta")
          .round(4).assign(mean=lambda d: d.mean(axis=1))
          .assign(min=lambda d: d.min(axis=1))
          .sort_values("mean", ascending=False).to_string())
    print("\n=== blend: NDCG@10 ===")
    print(tab.pivot_table(index="variant", columns="day", values="ndcg_blend")
          .round(4).assign(mean=lambda d: d.mean(axis=1))
          .sort_values("mean", ascending=False).to_string())
    print("\n=== blend: delta vs two_seeds ===")
    print(tab.pivot_table(index="variant", columns="day", values="delta_blend")
          .round(4).assign(mean=lambda d: d.mean(axis=1))
          .assign(min=lambda d: d.min(axis=1))
          .sort_values("mean", ascending=False).to_string())
    tab.to_csv(OUT / "recency_results.csv", index=False)


if __name__ == "__main__":
    main()
