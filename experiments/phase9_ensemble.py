"""Phase 9b: ансамбль двух GBM-семейств с two_seeds на днях 4/3/2.

  * cat — CatBoost YetiRank;
  * xgb — XGBoost rank:ndcg;
  * two — текущий сабмит (xendcg + xendcg2).

Перебираем веса cat/xgb при остатке на two и смотрим на все три дня сразу.
  python experiments/phase9_ensemble.py --days 4 3 2
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRanker, Pool

from rank.features import FEATURES
from rank.metrics import ndcg_at, ndcg_per_query
from rank.models import rank_avg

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


def rank_xy(df: pd.DataFrame):
    work = df[["search_id", "target"] + FEATURES].copy()
    work["_row"] = np.arange(len(work))
    pos = (df.groupby("search_id", sort=False)["target"].transform("max") > 0).to_numpy()
    d = work[pos].sort_values("search_id", kind="mergesort").reset_index(drop=True)
    g = d.groupby("search_id", sort=False).size().to_numpy()
    return d, d[FEATURES], d["target"].to_numpy(np.float32), g


def fit_cat(tr, va):
    dtr = rank_xy(tr)[0]
    dva = rank_xy(va)[0]
    ptr = Pool(dtr[FEATURES], label=dtr["target"], group_id=dtr["search_id"])
    pva = Pool(dva[FEATURES], label=dva["target"], group_id=dva["search_id"])
    model = CatBoostRanker(loss_function="YetiRank", iterations=600, depth=6,
                           learning_rate=0.05, l2_leaf_reg=10.0, random_seed=42,
                           od_type="Iter", od_wait=100, verbose=False, thread_count=16)
    t0 = time.time()
    model.fit(ptr, eval_set=pva, use_best_model=True)
    p = model.predict(dva[FEATURES])
    full = np.zeros(len(va), dtype=np.float64)
    full[dva["_row"].to_numpy()] = p
    log(f"cat: ndcg={ndcg_at(va, full):.4f} iter={model.get_best_iteration()} "
        f"({time.time() - t0:.0f} c)")
    return full.astype(np.float32)


def fit_xgb(tr, va):
    dtr, Xtr, ytr, gtr = rank_xy(tr)
    dva, Xva, yva, gva = rank_xy(va)
    params = dict(objective="rank:ndcg", eval_metric="ndcg@10", tree_method="hist",
                  eta=0.03, max_depth=8, min_child_weight=10, subsample=0.8,
                  colsample_bytree=0.6, reg_lambda=10.0, nthread=16, seed=42)
    dtrain = xgb.DMatrix(Xtr, label=ytr, feature_names=FEATURES)
    dtrain.set_group(gtr)
    dvalid = xgb.DMatrix(Xva, label=yva, feature_names=FEATURES)
    dvalid.set_group(gva)
    t0 = time.time()
    bst = xgb.train(params, dtrain, num_boost_round=800, evals=[(dvalid, "valid")],
                    early_stopping_rounds=120, verbose_eval=False)
    p = bst.predict(dvalid, iteration_range=(0, bst.best_iteration + 1))
    full = np.zeros(len(va), dtype=np.float64)
    full[dva["_row"].to_numpy()] = p
    log(f"xgb: ndcg={ndcg_at(va, full):.4f} iter={bst.best_iteration} "
        f"({time.time() - t0:.0f} c)")
    return full.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[4, 3, 2])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    feats = pd.read_parquet(ART / "train_features.parquet")
    rows = []

    for day in a.days:
        tr = feats[feats["day"] < day].reset_index(drop=True)
        va = feats[feats["day"] == day].reset_index(drop=True)
        log(f"--- день {day} ---")
        sid = va["search_id"]

        x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
        x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
        two = rank_avg(sid, [x, x2], [0.5, 0.5])

        path_cat = OUT / f"cat_d{day}.npy"
        path_xgb = OUT / f"xgb_d{day}.npy"
        cat = (np.load(path_cat) if path_cat.exists() else fit_cat(tr, va))
        xgb_ = (np.load(path_xgb) if path_xgb.exists() else fit_xgb(tr, va))
        np.save(path_cat, cat)
        np.save(path_xgb, xgb_)

        cur_pq = ndcg_per_query(va, two)
        variants = {"two": (two, None)}
        for w_cat in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            for w_xgb in (0.0, 0.1, 0.2):
                if w_cat + w_xgb < 1e-9 or w_cat + w_xgb > 0.6:
                    continue
                w_two = 1.0 - w_cat - w_xgb
                sc = rank_avg(sid, [x, x2, cat, xgb_],
                              [0.5 * w_two, 0.5 * w_two, w_cat, w_xgb])
                variants[f"c{w_cat:.1f}_x{w_xgb:.1f}"] = (sc, (w_cat, w_xgb))

        for name, (sc, w) in variants.items():
            if name == "two":
                rows.append({"day": day, "variant": name, "w_cat": 0.0, "w_xgb": 0.0,
                             "ndcg@10": float(ndcg_at(va, sc)), "delta": 0.0,
                             "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_win": 1.0})
                continue
            stat = paired_bootstrap(cur_pq, ndcg_per_query(va, sc))
            rows.append({"day": day, "variant": name, "w_cat": w[0], "w_xgb": w[1],
                         "ndcg@10": float(ndcg_at(va, sc)), **stat})
            log(f"{name:>9}: ndcg={rows[-1]['ndcg@10']:.4f} d={stat['delta']:+.4f} "
                f"[{stat['ci_low']:+.4f},{stat['ci_high']:+.4f}]")
        pd.DataFrame(rows).to_csv(OUT / "ensemble_results.csv", index=False)

    tab = pd.DataFrame(rows)
    piv = tab.pivot_table(index="variant", columns="day", values="ndcg@10")
    dpiv = tab.pivot_table(index="variant", columns="day", values="delta")
    piv["mean"] = piv.mean(axis=1)
    dpiv["mean"] = dpiv.mean(axis=1)
    dpiv["min"] = dpiv.min(axis=1)
    print("\n=== NDCG@10 ===")
    print(piv.round(4).sort_values("mean", ascending=False).to_string())
    print("\n=== delta vs two_seeds ===")
    print(dpiv.round(4).sort_values("min", ascending=False).to_string())
    tab.to_csv(OUT / "ensemble_results.csv", index=False)


if __name__ == "__main__":
    main()
