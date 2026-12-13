"""
Phase 2: текстовые признаки второго уровня (BM25, uni/bi-граммы, позиция).

Считаются только новые текстовые колонки и добавляются к уже готовому кэшу
признаков — историю и базу пересчитывать не нужно.

  python experiments/phase2.py --build          # artifacts/*_features_v2.parquet
  python experiments/phase2.py --eval           # сравнение v1 / v2 на днях 3 и 4
  python experiments/phase2.py                  # build + eval
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank import data
from rank.features import (
    EXTRA_FEATURES_REL, EXTRA_TEXT_FEATURES, FEATURES, extra_relative_features,
    fit_text_models, text_features2,
)
from rank.metrics import ndcg_at
from rank.models import predict_with, rank_avg, train_generic

ART = Path("artifacts")
OUT = ART / "phase2"
FEATURES_V2 = FEATURES + EXTRA_TEXT_FEATURES + EXTRA_FEATURES_REL

RANK = dict(
    objective="rank_xendcg", metric="ndcg", eval_at=[10], label_gain=[0, 1, 3, 3],
    learning_rate=0.02, num_leaves=31, min_data_in_leaf=150, feature_fraction=0.6,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=255, verbose=-1,
    seed=42, deterministic=True, force_row_wise=True, num_threads=16,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build(data_dir: str = "data") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_parquet(ART / "train_features.parquet")
    te = pd.read_parquet(ART / "test_features.parquet")
    log(f"кэш: train={tr.shape}, test={te.shape}")

    raw_tr = data.load_train(data_dir)
    raw_te = data.load_test(data_dir)
    for name, cached, raw in [("train", tr, raw_tr), ("test", te, raw_te)]:
        same = (len(cached) == len(raw)
                and (cached["search_id"].to_numpy() == raw["search_id"].to_numpy()).all()
                and (cached["item_id"].to_numpy() == raw["item_id"].to_numpy()).all())
        if not same:
            raise SystemExit(f"{name}: порядок строк кэша и сырых данных не совпал")

    log("учу текстовые словари")
    t0 = time.time()
    models = fit_text_models(raw_tr, raw_te)
    log(f"готово ({time.time() - t0:.0f} c), считаю train")

    ext_tr = text_features2(raw_tr, models)
    ext_tr = pd.concat([ext_tr.reset_index(drop=True),
                        extra_relative_features(ext_tr, raw_tr["search_id"]).reset_index(drop=True)],
                       axis=1)
    log(f"train готов ({time.time() - t0:.0f} c), считаю test")
    ext_te = text_features2(raw_te, models)
    ext_te = pd.concat([ext_te.reset_index(drop=True),
                        extra_relative_features(ext_te, raw_te["search_id"]).reset_index(drop=True)],
                       axis=1)
    log(f"test готов ({time.time() - t0:.0f} c)")

    tr2 = pd.concat([tr.reset_index(drop=True), ext_tr.reset_index(drop=True)], axis=1)
    te2 = pd.concat([te.reset_index(drop=True), ext_te.reset_index(drop=True)], axis=1)
    for c in FEATURES_V2:
        tr2[c] = tr2[c].astype(np.float32)
        te2[c] = te2[c].astype(np.float32)
    tr2.to_parquet(ART / "train_features_v2.parquet", index=False)
    te2.to_parquet(ART / "test_features_v2.parquet", index=False)
    (ART / "features_v2.json").write_text(json.dumps(FEATURES_V2, ensure_ascii=False),
                                          encoding="utf-8")
    log(f"сохранено: {len(FEATURES_V2)} признаков "
        f"(+{len(FEATURES_V2) - len(FEATURES)} новых)")


def evaluate(days: list[int], rounds: int = 2000) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feats = pd.read_parquet(ART / "train_features_v2.parquet")
    rows = []
    for day in days:
        tr = feats[feats["day"] < day].reset_index(drop=True)
        va = feats[feats["day"] == day].reset_index(drop=True)
        log(f"--- день {day} ---")
        for name, cols in [("v1", FEATURES), ("v2", FEATURES_V2)]:
            m = train_generic(tr, va, RANK, features=cols, kind="rank",
                              rounds=rounds, early_stopping=150)
            p = predict_with(m, va, cols)
            sc = float(ndcg_at(va, p))
            np.save(OUT / f"x_{name}_d{day}.npy", p.astype(np.float32))
            rows.append({"day": day, "variant": name, "ndcg@10": sc,
                         "best_iter": int(m.best_iteration or 0), "n_features": len(cols)})
            log(f"{name}: NDCG@10={sc:.4f} iter={m.best_iteration} ({len(cols)} призн.)")
            pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)

        # ансамбль v2 + click и v1 + click для контроля
        click = train_generic(tr, va, dict(RANK, objective="binary", metric="auc"),
                              features=FEATURES_V2, kind="binary", rounds=rounds,
                              early_stopping=100)
        pc = predict_with(click, va, FEATURES_V2)
        np.save(OUT / f"click_d{day}.npy", pc.astype(np.float32))
        for name in ["v1", "v2"]:
            p = np.load(OUT / f"x_{name}_d{day}.npy")
            ens = rank_avg(va["search_id"], [p, pc], [0.7, 0.3])
            rows.append({"day": day, "variant": f"ens_{name}", "ndcg@10": float(ndcg_at(va, ens)),
                         "best_iter": 0, "n_features": 0})
            log(f"ens_{name}: NDCG@10={ndcg_at(va, ens):.4f}")

    tab = pd.DataFrame(rows)
    piv = tab.pivot_table(index="variant", columns="day", values="ndcg@10")
    piv["mean"] = piv.mean(axis=1)
    print("\n=== PHASE 2 ===")
    print(piv.round(4).sort_values("mean", ascending=False).to_string())
    piv.to_csv(OUT / "summary.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--days", type=int, nargs="+", default=[4, 3])
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    if not a.build and not a.eval:
        a.build = a.eval = True
    if a.build:
        build(a.data)
    if a.eval:
        evaluate(a.days, a.rounds)


if __name__ == "__main__":
    main()
