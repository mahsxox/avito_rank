"""
Phase 4: проверка выбранного рецепта на дне 2 (он не участвовал в подборе
гиперпараметров и весов ансамбля). Если рецепт честный, он улучшает и день 2.

Запуск: python experiments/phase4.py [--day 2]
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank.features import FEATURES, FEATURES_NO_ITEM
from rank.metrics import ndcg_at
from rank.models import (
    BINARY_PARAMS, MODELS, MULTICLASS_PARAMS, PRESETS, XENDCG_PARAMS,
    predict, rank_avg, train_generic,
)

ART = Path("artifacts")
OUT = ART / "phase4"
TWEEDIE = MODELS["tweedie"]["params"]

# веса из Phase 3 (curated2), где x_v2 и l31_lr02 почти идентичны и объединены
WEIGHTS = {"xendcg": 0.682, "xendcg2": 0.136, "multiclass": 0.136, "x_no_item": 0.046}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=2500)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    feats = pd.read_parquet(ART / "train_features.parquet")
    tr = feats[feats["day"] < a.day].reset_index(drop=True)
    va = feats[feats["day"] == a.day].reset_index(drop=True)
    log(f"день {a.day}: train={len(tr):,} ({tr.search_id.nunique():,} выдач), "
        f"valid={len(va):,} ({va.search_id.nunique():,})")

    preds: dict[str, np.ndarray] = {}
    jobs = [
        ("xendcg", "rank", XENDCG_PARAMS, FEATURES),
        ("xendcg2", "rank", MODELS["xendcg2"]["params"], FEATURES),
        ("x_no_item", "rank", MODELS["xendcg2"]["params"], FEATURES_NO_ITEM),
        ("multiclass", "multiclass", MULTICLASS_PARAMS, FEATURES),
        ("click", "binary", BINARY_PARAMS, FEATURES),
        ("tweedie", "regression", TWEEDIE, FEATURES),
    ]
    for name, kind, params, cols in jobs:
        t0 = time.time()
        m = train_generic(tr, va, params, features=cols, kind=kind,
                          rounds=a.rounds, early_stopping=150)
        p = predict(m, va)
        preds[name] = p
        np.save(OUT / f"{name}_d{a.day}.npy", p.astype(np.float32))
        log(f"{name:>12}: NDCG@10={ndcg_at(va, p):.4f} iter={m.best_iteration} "
            f"({time.time() - t0:.0f} c)")

    order = [n for n in WEIGHTS if n in preds]
    ens = rank_avg(va["search_id"], [preds[n] for n in order],
                   [WEIGHTS[n] for n in order])
    base_single = preds["xendcg"]
    log(f"\nодиночный xendcg: {ndcg_at(va, base_single):.4f}")
    log(f"ансамбль Phase 3:  {ndcg_at(va, ens):.4f}")
    ens_all = rank_avg(va["search_id"], [preds[n] for n in preds],
                       [1.0] * len(preds))
    log(f"равные веса всех:  {ndcg_at(va, ens_all):.4f}")

    res = {"day": a.day,
           "single": float(ndcg_at(va, base_single)),
           "ensemble": float(ndcg_at(va, ens)),
           "equal_all": float(ndcg_at(va, ens_all)),
           "weights": WEIGHTS}
    (OUT / f"day{a.day}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
