"""
Phase 6: последние дешёвые рычаги для XENDCG.

  * lambdarank_truncation_level — обучать лосс на топ-10, а не на топ-30;
  * learning_rate 0.015.

Сначала день 4 + день 3. Если конфиг лучше на обоих, проверяем на дне 2.
Запуск: python experiments/phase6.py [--check-day2]
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank.features import FEATURES
from rank.metrics import ndcg_at
from rank.models import XENDCG_PARAMS, predict, train_generic

ART = Path("artifacts")
OUT = ART / "phase6"

CONFIGS = {
    "best": {},
    "trunc10": {"lambdarank_truncation_level": 10},
    "trunc20": {"lambdarank_truncation_level": 20},
    "lr015": {"learning_rate": 0.015},
    "lr015_trunc10": {"learning_rate": 0.015, "lambdarank_truncation_level": 10},
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[4, 3])
    ap.add_argument("--rounds", type=int, default=3000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    feats = pd.read_parquet(ART / "train_features.parquet")
    res_path = OUT / "results.csv"
    rows = []
    done = set()
    if res_path.exists():
        old = pd.read_csv(res_path)
        rows = old.to_dict("records")
        done = {(int(r["day"]), r["config"]) for _, r in old.iterrows()}
        log(f"продолжаю: уже готово {sorted(done)}")

    for day in a.days:
        tr = feats[feats["day"] < day].reset_index(drop=True)
        va = feats[feats["day"] == day].reset_index(drop=True)
        log(f"--- день {day} ---")
        for name, extra in CONFIGS.items():
            if (day, name) in done and (OUT / f"{name}_d{day}.npy").exists():
                log(f"{name:>14}: пропускаю, уже посчитан")
                continue
            params = dict(XENDCG_PARAMS, **extra)
            t0 = time.time()
            m = train_generic(tr, va, params, features=FEATURES, kind="rank",
                              rounds=a.rounds, early_stopping=200)
            p = predict(m, va)
            np.save(OUT / f"{name}_d{day}.npy", p.astype(np.float32))
            sc = float(ndcg_at(va, p))
            rows.append({"day": day, "config": name, "ndcg@10": sc,
                         "best_iter": int(m.best_iteration or 0),
                         "sec": round(time.time() - t0)})
            log(f"{name:>14}: {sc:.4f} iter={m.best_iteration} ({time.time() - t0:.0f} c)")
            pd.DataFrame(rows).to_csv(res_path, index=False)

    tab = pd.DataFrame(rows)
    piv = tab.pivot_table(index="config", columns="day", values="ndcg@10")
    piv["mean"] = piv.mean(axis=1)
    piv["min"] = piv.min(axis=1)
    print("\n=== PHASE 6 ===")
    print(piv.round(4).sort_values("mean", ascending=False).to_string())
    piv.to_csv(OUT / "summary.csv")


if __name__ == "__main__":
    main()
