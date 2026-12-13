"""Phase 9f: варианты меток/гейнов для rank_xendcg.

  * graded  — текущий [0,1,3,3] (gain = target);
  * binary  — label = (target>0), gain [0,1]; весь парный вес на отделение
              позитивов от негативов (именно это решает top-10);
  * c3/c6/c9 — усиление target=3 в gain.

  python experiments/phase9_labels.py --days 4 3
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank.features import FEATURES
from rank.metrics import ndcg_at, ndcg_per_query
from rank.models import XENDCG_PARAMS, rank_avg, predict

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


def rank_xy(df, mode):
    work = df[["search_id", "target"] + FEATURES].copy()
    work["_row"] = np.arange(len(work))
    pos = (df.groupby("search_id", sort=False)["target"].transform("max") > 0).to_numpy()
    d = work[pos].sort_values("search_id", kind="mergesort").reset_index(drop=True)
    g = d.groupby("search_id", sort=False).size().to_numpy()
    t = d["target"].to_numpy(np.int32)
    if mode == "binary":
        y = (t > 0).astype(np.int32)
    else:
        y = t
    return d, d[FEATURES], y, g


def fit(tr, va, mode, gain, rounds):
    import lightgbm as lgb
    dtr, Xtr, ytr, gtr = rank_xy(tr, mode)
    dva, Xva, yva, gva = rank_xy(va, mode)
    params = dict(XENDCG_PARAMS, label_gain=gain)
    dtrain = lgb.Dataset(Xtr, label=ytr, group=gtr, free_raw_data=False)
    dvalid = lgb.Dataset(Xva, label=yva, group=gva, reference=dtrain)
    m = lgb.train(params, dtrain, num_boost_round=rounds, valid_sets=[dvalid],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    p = m.predict(dva[FEATURES])
    full = np.zeros(len(va), dtype=np.float64)
    full[dva["_row"].to_numpy()] = p
    return full.astype(np.float32), m.best_iteration


VARIANTS = [
    ("graded", "graded", [0, 1, 3, 3]),
    ("binary", "binary", [0, 1]),
    ("c6", "graded", [0, 1, 3, 6]),
    ("c9", "graded", [0, 1, 3, 9]),
    ("c2", "graded", [0, 1, 3, 2]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[4, 3])
    ap.add_argument("--rounds", type=int, default=3500)
    a = ap.parse_args()
    feats = pd.read_parquet(ART / "train_features.parquet")
    rows = []
    for day in a.days:
        tr = feats[feats["day"] < day].reset_index(drop=True)
        va = feats[feats["day"] == day].reset_index(drop=True)
        sid = va["search_id"]
        x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
        x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
        two = rank_avg(sid, [x, x2], [0.5, 0.5])
        two_pq = ndcg_per_query(va, two)
        log(f"--- day {day}: two={ndcg_at(va, two):.4f} ---")
        for name, mode, gain in VARIANTS:
            path = OUT / f"lab_{name}_d{day}.npy"
            if path.exists():
                p = np.load(path)
                it = -1
            else:
                t0 = time.time()
                p, it = fit(tr, va, mode, gain, a.rounds)
                np.save(path, p)
                log(f"{name:>10}: ndcg={ndcg_at(va, p):.4f} iter={it} "
                    f"({time.time() - t0:.0f} c)")
            stat = paired_bootstrap(two_pq, ndcg_per_query(va, p))
            sc = rank_avg(sid, [x, x2, p], [0.4, 0.4, 0.2])
            sc2 = rank_avg(sid, [x, x2, p], [0.35, 0.35, 0.3])
            rows.append({"day": day, "variant": name,
                         "ndcg@10": float(ndcg_at(va, p)), "delta": stat["delta"],
                         "p_win": stat["p_win"],
                         "ndcg_b20": float(ndcg_at(va, sc)),
                         "delta_b20": paired_bootstrap(two_pq, ndcg_per_query(va, sc))["delta"],
                         "ndcg_b30": float(ndcg_at(va, sc2)),
                         "delta_b30": paired_bootstrap(two_pq, ndcg_per_query(va, sc2))["delta"]})
        pd.DataFrame(rows).to_csv(OUT / "label_results.csv", index=False)
    tab = pd.DataFrame(rows)
    for col in ("ndcg@10", "ndcg_b20", "ndcg_b30"):
        print(f"\n=== {col} ===")
        print(tab.pivot_table(index="variant", columns="day", values=col)
              .round(4).assign(mean=lambda d: d.mean(axis=1))
              .sort_values("mean", ascending=False).to_string())
    for col in ("delta", "delta_b20", "delta_b30"):
        print(f"\n=== {col} vs two ===")
        print(tab.pivot_table(index="variant", columns="day", values=col)
              .round(4).assign(mean=lambda d: d.mean(axis=1))
              .assign(min=lambda d: d.min(axis=1))
              .sort_values("mean", ascending=False).to_string())
    tab.to_csv(OUT / "label_results.csv", index=False)


if __name__ == "__main__":
    main()
