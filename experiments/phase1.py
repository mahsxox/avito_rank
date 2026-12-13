"""
Phase 1: подбор гиперпараметров XENDCG.

Сетка небольшая и осмысленная: главная проблема текущей модели — 127 листьев при
~100 деревьях, то есть быстрая потеря обобщения. Проверяем более мелкие деревья,
меньший learning rate и более сильную регуляризацию. Сравнение — по среднему
NDCG@10 за день 3 + день 4, плюс отдельно каждый день.

Запуск: python experiments/phase1.py [--days 4 3]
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
from rank.models import predict_with, train_generic

ART = Path("artifacts")
OUT = ART / "phase1"

BASE = dict(
    objective="rank_xendcg", metric="ndcg", eval_at=[10], label_gain=[0, 1, 3, 3],
    max_bin=255, verbose=-1, deterministic=True, force_row_wise=True, num_threads=16,
    bagging_freq=1,
)

CONFIGS = {
    # контрольная точка — как в сабмите
    "base127": dict(learning_rate=0.04, num_leaves=127, min_data_in_leaf=40,
                    feature_fraction=0.75, bagging_fraction=0.8, lambda_l2=1.0, seed=42),
    "l63_lr03": dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=100,
                     feature_fraction=0.6, bagging_fraction=0.8, lambda_l2=5.0, seed=42),
    "l31_lr02": dict(learning_rate=0.02, num_leaves=31, min_data_in_leaf=150,
                     feature_fraction=0.6, bagging_fraction=0.8, lambda_l2=10.0, seed=42),
    "l63_lr03b": dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=80,
                      feature_fraction=0.7, bagging_fraction=0.8, lambda_l2=3.0, seed=42),
    "l47_lr025": dict(learning_rate=0.025, num_leaves=47, min_data_in_leaf=120,
                      feature_fraction=0.65, bagging_fraction=0.8, lambda_l2=5.0, seed=42),
    "l63_lr02": dict(learning_rate=0.02, num_leaves=63, min_data_in_leaf=100,
                     feature_fraction=0.5, bagging_fraction=0.7, lambda_l2=8.0, seed=42),
    "l31_lr04": dict(learning_rate=0.04, num_leaves=31, min_data_in_leaf=100,
                     feature_fraction=0.7, bagging_fraction=0.8, lambda_l2=2.0, seed=42),
    "l31_lr02_d": dict(learning_rate=0.02, num_leaves=31, min_data_in_leaf=200,
                       feature_fraction=0.7, bagging_fraction=0.8, lambda_l2=5.0,
                       seed=7, min_sum_hessian_in_leaf=10.0),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[4, 3])
    ap.add_argument("--rounds", type=int, default=2500)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    feats = pd.read_parquet(ART / "train_features.parquet")
    rows = []
    for day in a.days:
        tr = feats[feats["day"] < day].reset_index(drop=True)
        va = feats[feats["day"] == day].reset_index(drop=True)
        log(f"--- день {day}: train={len(tr):,}, valid={len(va):,} ---")
        for name, cfg in CONFIGS.items():
            t0 = time.time()
            params = dict(BASE, **cfg)
            m = train_generic(tr, va, params, features=FEATURES, kind="rank",
                              rounds=a.rounds, early_stopping=150)
            p = predict_with(m, va, FEATURES)
            sc = float(ndcg_at(va, p))
            it = int(m.best_iteration or 0)
            np.save(OUT / f"{name}_d{day}.npy", p.astype(np.float32))
            rows.append({"day": day, "config": name, "ndcg@10": sc, "best_iter": it,
                         "sec": round(time.time() - t0, 1)})
            log(f"{name:>14}: NDCG@10={sc:.4f} iter={it} ({time.time() - t0:.0f} c)")
            pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)

    tab = pd.DataFrame(rows)
    piv = tab.pivot_table(index="config", columns="day", values="ndcg@10")
    piv["mean"] = piv.mean(axis=1)
    piv["min"] = piv.min(axis=1)
    piv = piv.sort_values("mean", ascending=False)
    print("\n=== PHASE 1 (XENDCG) ===")
    print(piv.round(4).to_string())
    piv.to_csv(OUT / "summary.csv")
    (OUT / "summary.json").write_text(json.dumps(tab.to_dict("records"),
                                                 ensure_ascii=False, indent=1),
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
