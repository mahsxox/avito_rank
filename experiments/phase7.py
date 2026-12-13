"""
Phase 7: v3-признаки (контекст + экспозиция) и веса свежести.

Pre-registered сетка:
  base   — текущие 113 признаков, равные веса;
  A      — + category/location/тип запроса;
  B      — + нормализация истории на число дней экспозиции;
  AB     — A + B;
  base_w — base + recency-веса (tau=1.5);
  AB_w   — AB + recency-веса.

Сначала дни 4 и 3. Если кандидат проходит гейт (d3 >= +0.005, d4 >= +0.001),
отдельно запускается день 2: python experiments/phase7.py --days 2.
Запуск: python experiments/phase7.py [--days 4 3] [--rounds 2500]
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank.features import (
    CATEGORICAL_FEATURES, FEATURES, FEATURES_A, FEATURES_AB, FEATURES_B,
)
from rank.metrics import ndcg_at, ndcg_per_query
from rank.models import XENDCG_PARAMS, XENDCG_PARAMS_2, predict, rank_avg, train_generic

ART = Path("artifacts")
OUT = ART / "phase7"
TAU = 1.5
BOOT = 5000

CONFIGS = {
    "base": (FEATURES, None),
    "A": (FEATURES_A, None),
    "B": (FEATURES_B, None),
    "AB": (FEATURES_AB, None),
    "base_w": (FEATURES, TAU),
    "AB_w": (FEATURES_AB, TAU),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def paired_bootstrap(cur: pd.Series, cand: pd.Series, seed: int = 42) -> dict:
    """Парный bootstrap по выдачам: разница средних NDCG."""
    idx = cur.index.intersection(cand.index)
    a = cur.loc[idx].to_numpy(dtype=np.float64)
    b = cand.loc[idx].to_numpy(dtype=np.float64)
    d = b - a
    n = len(d)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(0, BOOT, 500):
        take = rng.integers(0, n, size=(min(500, BOOT - len(vals)), n))
        vals.append(d[take].mean(axis=1))
    vals = np.concatenate(vals)
    return {
        "delta": float(d.mean()),
        "se": float(d.std(ddof=1) / np.sqrt(n)),
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
        "p_win": float((vals > 0).mean()),
    }


def load_current(day: int, valid: pd.DataFrame) -> np.ndarray | None:
    """Предсказания текущего two_seeds (phase5) на те же строки."""
    paths = [ART / "phase5" / f"xendcg_d{day}.npy",
             ART / "phase5" / f"xendcg2_d{day}.npy"]
    if not all(p.exists() for p in paths):
        return None
    a, b = (np.load(p) for p in paths)
    if len(a) != len(valid):
        log(f"день {day}: phase5 предсказания длины {len(a)} != {len(valid)}, пропускаю сравнение")
        return None
    return rank_avg(valid["search_id"], [a, b], [0.5, 0.5])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[4, 3])
    ap.add_argument("--rounds", type=int, default=2500)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    feats = pd.read_parquet(ART / "train_features_v3.parquet")
    log(f"v3 признаки: {len(feats):,} строк, {feats.shape[1]} колонок")

    res_path = OUT / "results.csv"
    if res_path.exists():
        rows = pd.read_csv(res_path).to_dict("records")
    else:
        rows = []

    for day in a.days:
        tr = feats[feats["day"] < day].reset_index(drop=True)
        va = feats[feats["day"] == day].reset_index(drop=True)
        keys_path = OUT / f"keys_d{day}.npz"
        if not keys_path.exists():
            np.savez_compressed(keys_path, search_id=va["search_id"].to_numpy(),
                                item_id=va["item_id"].to_numpy(),
                                target=va["target"].to_numpy())
        current = load_current(day, va)
        cur_pq = (ndcg_per_query(va, current) if current is not None else None)
        if current is not None:
            log(f"--- день {day}: train={len(tr):,}, valid={len(va):,}; "
                f"текущий two_seeds={ndcg_at(va, current):.4f} ---")
        else:
            log(f"--- день {day}: train={len(tr):,}, valid={len(va):,} ---")

        for name in a.configs:
            features, tau = CONFIGS[name]
            score_path = OUT / f"{name}_d{day}.npy"
            if score_path.exists():
                pred = np.load(score_path)
                log(f"{name:>8}: пропускаю, уже посчитан")
            else:
                cat = CATEGORICAL_FEATURES if "category" in features else None
                preds, iters = [], []
                for seed_name, params in (("s42", XENDCG_PARAMS), ("s7", XENDCG_PARAMS_2)):
                    t0 = time.time()
                    m = train_generic(tr, va, params, features=features, kind="rank",
                                      rounds=a.rounds, early_stopping=150,
                                      recency_tau=tau, categorical_features=cat)
                    preds.append(predict(m, va))
                    iters.append(int(m.best_iteration or 0))
                    log(f"{name:>8}/{seed_name}: idcg={float(ndcg_at(va, preds[-1])):.4f} "
                        f"iter={iters[-1]} ({time.time() - t0:.0f} c)")
                pred = rank_avg(va["search_id"], preds, [0.5, 0.5])
                np.save(score_path, pred.astype(np.float32))
                (OUT / f"{name}_d{day}.json").write_text(
                    json.dumps({"iters": iters, "tau": tau, "n_features": len(features)}),
                    encoding="utf-8")

            sc = float(ndcg_at(va, pred))
            row = {"day": day, "config": name, "ndcg@10": sc,
                   "n_features": len(features), "tau": tau or 0.0}
            if current is not None:
                stat = paired_bootstrap(cur_pq, ndcg_per_query(va, pred))
                row.update(stat)
                log(f"{name:>8}: NDCG={sc:.4f}  d={stat['delta']:+.4f} "
                    f"[{stat['ci_low']:+.4f},{stat['ci_high']:+.4f}] p_win={stat['p_win']:.2f}")
            else:
                log(f"{name:>8}: NDCG={sc:.4f}")
            rows = [r for r in rows if not (int(r["day"]) == day and r["config"] == name)]
            rows.append(row)
            pd.DataFrame(rows).to_csv(res_path, index=False)

    tab = pd.DataFrame(rows)
    if tab.empty:
        return
    piv = tab.pivot_table(index="config", columns="day", values="ndcg@10")
    piv["mean"] = piv.mean(axis=1)
    piv["min"] = piv.min(axis=1)
    print("\n=== PHASE 7 ===")
    print(piv.round(4).sort_values("mean", ascending=False).to_string())
    gate = []
    for name, g in tab.groupby("config"):
        d3 = g[g.day == 3]
        d4 = g[g.day == 4]
        if len(d3) and len(d4):
            ok = (float(d3["delta"].iloc[0]) >= 0.005 and float(d3["ci_low"].iloc[0]) > 0
                  and float(d4["delta"].iloc[0]) >= 0.001)
            gate.append({"config": name, "d3_delta": float(d3["delta"].iloc[0]),
                         "d3_ci_low": float(d3["ci_low"].iloc[0]),
                         "d4_delta": float(d4["delta"].iloc[0]), "pass": bool(ok)})
    if gate:
        gdf = pd.DataFrame(gate).sort_values("d3_delta", ascending=False)
        print("\n=== GATE (d3 >= +0.005 & CI>0, d4 >= +0.001) ===")
        print(gdf.round(4).to_string(index=False))
        gdf.to_csv(OUT / "gate.csv", index=False)
    tab.to_csv(res_path, index=False)


if __name__ == "__main__":
    main()
