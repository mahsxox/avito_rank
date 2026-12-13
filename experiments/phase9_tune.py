"""Phase 9c: тюнинг rank-объектива под NDCG@10.

Гипотеза: по умолчанию truncation level большой (30), но метрика смотрит только
топ-10. Пробуем truncation=10/15, lambdarank vs xendcg, и пару параметров
сложности. База — существующий xendcg (те же параметры, что в сабмите).

  python experiments/phase9_tune.py --days 3 4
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
from rank.models import XENDCG_PARAMS, predict, rank_avg, train_generic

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


def variants() -> dict[str, dict]:
    base = dict(XENDCG_PARAMS)
    out = {
        "base": base,
        "trunc10": dict(base, lambdarank_truncation_level=10),
        "trunc15": dict(base, lambdarank_truncation_level=15),
        "trunc20": dict(base, lambdarank_truncation_level=20),
        "lambdarank_t10": dict(base, objective="lambdarank",
                               lambdarank_truncation_level=10),
        "leaves15_t10": dict(base, num_leaves=15, lambdarank_truncation_level=10),
        "leaves63_t10": dict(base, num_leaves=63, lambdarank_truncation_level=10),
        "ff04_t10": dict(base, feature_fraction=0.4,
                         lambdarank_truncation_level=10),
        "l2_30_t10": dict(base, lambda_l2=30.0, lambdarank_truncation_level=10),
        "minleaf300_t10": dict(base, min_data_in_leaf=300,
                               lambdarank_truncation_level=10),
        "lr01_t10": dict(base, learning_rate=0.01,
                         lambdarank_truncation_level=10),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--rounds", type=int, default=3500)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    feats = pd.read_parquet(ART / "train_features.parquet")
    rows = []

    for day in a.days:
        tr = feats[feats["day"] < day].reset_index(drop=True)
        va = feats[feats["day"] == day].reset_index(drop=True)
        sid = va["search_id"]
        log(f"--- день {day}: train={len(tr):,} valid={len(va):,} ---")

        x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
        x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
        two = rank_avg(sid, [x, x2], [0.5, 0.5])
        two_pq = ndcg_per_query(va, two)
        log(f"two_seeds: ndcg={ndcg_at(va, two):.4f}")

        cands = {}
        for name, params in variants().items():
            path = OUT / f"tune_{name}_d{day}.npy"
            if path.exists():
                p = np.load(path)
            else:
                t0 = time.time()
                m = train_generic(tr, va, params, features=FEATURES, kind="rank",
                                  rounds=a.rounds, early_stopping=100)
                p = predict(m, va).astype(np.float32)
                np.save(path, p)
                log(f"{name:>16}: ndcg={ndcg_at(va, p):.4f} iter={m.best_iteration} "
                    f"({time.time() - t0:.0f} c)")
            cands[name] = p
            stat = paired_bootstrap(two_pq, ndcg_per_query(va, p))
            sc_two = rank_avg(sid, [x, x2, p], [0.4, 0.4, 0.2])
            stat2 = paired_bootstrap(two_pq, ndcg_per_query(va, sc_two))
            rows.append({"day": day, "variant": name, "ndcg@10": float(ndcg_at(va, p)),
                         "delta_vs_two": stat["delta"], "p_win": stat["p_win"],
                         "ndcg_blend20": float(ndcg_at(va, sc_two)),
                         "delta_blend20": stat2["delta"], "p_win_blend": stat2["p_win"]})
        pd.DataFrame(rows).to_csv(OUT / "tune_results.csv", index=False)

    tab = pd.DataFrame(rows)
    print("\n=== single model ===")
    print(tab.pivot_table(index="variant", columns="day", values="ndcg@10")
          .round(4).assign(mean=lambda d: d.mean(axis=1)).sort_values("mean", ascending=False)
          .to_string())
    print("\n=== delta vs two_seeds (single) ===")
    print(tab.pivot_table(index="variant", columns="day", values="delta_vs_two")
          .round(4).assign(mean=lambda d: d.mean(axis=1)).to_string())
    print("\n=== blend 0.4/0.4/0.2 ===")
    print(tab.pivot_table(index="variant", columns="day", values="ndcg_blend20")
          .round(4).assign(mean=lambda d: d.mean(axis=1)).sort_values("mean", ascending=False)
          .to_string())
    print("\n=== delta of blend vs two_seeds ===")
    print(tab.pivot_table(index="variant", columns="day", values="delta_blend20")
          .round(4).assign(mean=lambda d: d.mean(axis=1)).to_string())
    tab.to_csv(OUT / "tune_results.csv", index=False)


if __name__ == "__main__":
    main()
