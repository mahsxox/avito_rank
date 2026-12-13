"""Phase 10d: трансдуктивные признаки популярности item внутри дня.

Идея: в test 88% item новые, но некоторые item встречаются во многих запросах
текущего дня. Добавляем item_freq_day (и производные) — они доступны на момент
предсказания и не используют target. Проверяем на d4/d3.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank.features import FEATURES
from rank.metrics import ndcg_at, ndcg_per_query
from rank.models import XENDCG_PARAMS, predict, rank_avg, train_generic

ART = Path("artifacts")
OUT = ART / "phase9"
BOOT = 5000
EXTRA = ["item_freq_day", "item_freq_day_pct", "item_freq_day_z",
         "item_freq_share", "item_freq_rank_inv"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def paired_bootstrap(cur, cand, seed=42):
    idx = cur.index.intersection(cand.index)
    d = cand.loc[idx].to_numpy(float) - cur.loc[idx].to_numpy(float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(0, BOOT, 500):
        take = rng.integers(0, len(d), size=(min(500, BOOT - len(vals)), len(d)))
        vals.append(d[take].mean(axis=1))
    vals = np.concatenate(vals)
    return {"delta": float(d.mean()), "p_win": float((vals > 0).mean()),
            "ci_low": float(np.percentile(vals, 2.5)),
            "ci_high": float(np.percentile(vals, 97.5))}


def add_features(df):
    d = df.copy()
    # Считаем популярность item в рамках ЕГО дня (в test день — это day 8..12,
    # в train — 0..4). Так семантика train и test совпадает.
    keys = ["day", "item_id"] if "day" in d.columns else ["item_id"]
    cnt = d.groupby(keys, sort=False)["item_id"].transform("size").astype(np.float32)
    d["item_freq_day"] = cnt
    g = d.groupby("search_id", sort=False)["item_freq_day"]
    d["item_freq_day_pct"] = g.rank(pct=True).astype(np.float32)
    mean = g.transform("mean")
    std = g.transform("std").replace(0, np.nan)
    d["item_freq_day_z"] = ((d["item_freq_day"] - mean) / std).fillna(0).astype(np.float32)
    d["item_freq_share"] = (d["item_freq_day"] / g.transform("size")).astype(np.float32)
    d["item_freq_rank_inv"] = (1.0 / g.rank(method="average")).astype(np.float32)
    return d, EXTRA


def main():
    full = pd.read_parquet(ART / "train_features.parquet")
    rows = []
    for day in (4, 3):
        tr = full[full["day"] < day].reset_index(drop=True)
        va = full[full["day"] == day].reset_index(drop=True)
        sid = va["search_id"]
        x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
        x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
        two = rank_avg(sid, [x, x2], [0.5, 0.5])
        two_pq = ndcg_per_query(va, two)
        log(f"--- day {day}: two={ndcg_at(va, two):.4f} ---")

        va2, extra = add_features(va)
        tr2, _ = add_features(tr)
        feats = FEATURES + extra
        path = OUT / f"trans_d{day}.npy"
        if path.exists():
            p = np.load(path)
        else:
            t0 = time.time()
            m = train_generic(tr2, va2, XENDCG_PARAMS, features=feats, kind="rank",
                              rounds=3500, early_stopping=100)
            p = predict(m, va2, feats).astype(np.float32)
            np.save(path, p)
            log(f"trans: ndcg={ndcg_at(va, p):.4f} iter={m.best_iteration} "
                f"({time.time() - t0:.0f} c)")
        st = paired_bootstrap(two_pq, ndcg_per_query(va, p))
        sc = rank_avg(sid, [x, x2, p], [0.4, 0.4, 0.2])
        st2 = paired_bootstrap(two_pq, ndcg_per_query(va, sc))
        rows.append({"day": day, "ndcg": float(ndcg_at(va, p)), "delta": st["delta"],
                     "p_win": st["p_win"], "ndcg_b": float(ndcg_at(va, sc)),
                     "delta_b": st2["delta"], "p_win_b": st2["p_win"]})
        log(f"  single d={st['delta']:+.4f} p={st['p_win']:.2f} | "
            f"blend d={st2['delta']:+.4f} p={st2['p_win']:.2f}")
    tab = pd.DataFrame(rows)
    print(tab.round(4).to_string(index=False))
    tab.to_csv(OUT / "transductive_results.csv", index=False)


if __name__ == "__main__":
    main()
