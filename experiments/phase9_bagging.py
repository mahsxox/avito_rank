"""Phase 9a: seed bagging и бленд с lr015 на днях 4/3/2.

Сравниваем с текущим two_seeds (xendcg + xendcg2, 50/50):
  * bag4   — + сиды 13/21, равные веса;
  * bag4b  — + сиды 13/21, 35/35/15/15;
  * two+lr015, bag4+lr015 — бленд с моделью learning_rate=0.015;
  * bag6   — bag4 + click + multiclass (те уже посчитаны в phase5).

  python experiments/phase9_bagging.py --days 4 3 2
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
from rank.models import XENDCG_PARAMS, XENDCG_PARAMS_2, predict, rank_avg, train_generic

ART = Path("artifacts")
OUT = ART / "phase9"
BOOT = 5000
DAYS = (4, 3, 2)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def paired_bootstrap(cur: pd.Series, cand: pd.Series, seed: int = 42) -> dict:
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


def load_or_train(day: int, tr: pd.DataFrame, va: pd.DataFrame, name: str,
                  params: dict, rounds: int, fallback: Path | None = None
                  ) -> np.ndarray:
    path = OUT / f"{name}_d{day}.npy"
    for candidate in (path, fallback):
        if candidate is not None and candidate.exists():
            p = np.load(candidate)
            if len(p) == len(va):
                if candidate != path:
                    np.save(path, p.astype(np.float32))
                log(f"{name:>8}: загружен {candidate.name} ({ndcg_at(va, p):.4f})")
                return p
    t0 = time.time()
    m = train_generic(tr, va, params, features=FEATURES, kind="rank",
                      rounds=rounds, early_stopping=150)
    p = predict(m, va).astype(np.float32)
    np.save(path, p)
    log(f"{name:>8}: NDCG={ndcg_at(va, p):.4f} iter={m.best_iteration} "
        f"({time.time() - t0:.0f} c)")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=list(DAYS))
    ap.add_argument("--rounds", type=int, default=2500)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    feats = pd.read_parquet(ART / "train_features.parquet")
    log(f"признаки: {len(feats):,} строк, {len(FEATURES)} фич")
    rows = []

    for day in a.days:
        tr = feats[feats["day"] < day].reset_index(drop=True)
        va = feats[feats["day"] == day].reset_index(drop=True)
        log(f"--- день {day}: train={len(tr):,} valid={len(va):,} ---")

        x = load_or_train(day, tr, va, "xendcg", XENDCG_PARAMS, a.rounds,
                          ART / "phase5" / f"xendcg_d{day}.npy")
        x2 = load_or_train(day, tr, va, "xendcg2", XENDCG_PARAMS_2, a.rounds,
                           ART / "phase5" / f"xendcg2_d{day}.npy")
        s13 = load_or_train(day, tr, va, "xendcg_s13",
                            dict(XENDCG_PARAMS, seed=13), a.rounds)
        s21 = load_or_train(day, tr, va, "xendcg_s21",
                            dict(XENDCG_PARAMS_2, seed=21), a.rounds)
        lr = load_or_train(day, tr, va, "lr015",
                           dict(XENDCG_PARAMS, learning_rate=0.015), 3000,
                           ART / "phase6" / f"lr015_d{day}.npy")

        # уже существующие модели для проверки широкого ансамбля
        extra = {}
        for name in ("click", "multiclass"):
            p = ART / "phase5" / f"{name}_d{day}.npy"
            if p.exists():
                arr = np.load(p)
                if len(arr) == len(va):
                    extra[name] = arr

        sid = va["search_id"]
        variants = {
            "two": (rank_avg(sid, [x, x2], [0.5, 0.5]), "текущий сабмит"),
            "bag4": (rank_avg(sid, [x, x2, s13, s21], [0.25] * 4), "4 сида"),
            "bag4b": (rank_avg(sid, [x, x2, s13, s21], [0.35, 0.35, 0.15, 0.15]),
                      "4 сида, старым больше веса"),
            "two_lr50": (rank_avg(sid, [x, x2, lr], [0.25, 0.25, 0.5]),
                         "two + lr015 50/50"),
            "two_lr20": (rank_avg(sid, [x, x2, lr], [0.4, 0.4, 0.2]),
                         "two + lr015 80/20"),
            "bag4_lr20": (rank_avg(sid, [x, x2, s13, s21, lr],
                                   [0.2, 0.2, 0.2, 0.2, 0.2]),
                          "bag4 + lr015 80/20"),
        }
        if extra:
            names = [n for n in extra]
            variants["bag4_extra"] = (
                rank_avg(sid, [x, x2, s13, s21] + [extra[n] for n in names],
                         [0.2, 0.2, 0.2, 0.2] + [0.2 / len(names)] * len(names)),
                f"bag4 + {'+'.join(names)}")

        cur = variants["two"][0]
        cur_pq = ndcg_per_query(va, cur)
        for name, (sc, desc) in variants.items():
            pq = ndcg_per_query(va, sc)
            stat = paired_bootstrap(cur_pq, pq) if name != "two" else {
                "delta": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_win": 1.0}
            rows.append({"day": day, "variant": name, "desc": desc,
                         "ndcg@10": float(ndcg_at(va, sc)),
                         "delta": stat["delta"], "se": stat["se"],
                         "ci_low": stat["ci_low"], "ci_high": stat["ci_high"],
                         "p_win": stat["p_win"]})
            log(f"{name:>11}: ndcg={rows[-1]['ndcg@10']:.4f} "
                f"d={stat['delta']:+.4f} [{stat['ci_low']:+.4f},{stat['ci_high']:+.4f}] "
                f"p_win={stat['p_win']:.2f}")
        pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)

    tab = pd.DataFrame(rows)
    print("\n=== PHASE 9a: NDCG@10 ===")
    piv = tab.pivot_table(index="variant", columns="day", values="ndcg@10")
    piv["mean"] = piv.mean(axis=1)
    piv["min"] = piv.min(axis=1)
    print(piv.round(4).sort_values("mean", ascending=False).to_string())
    print("\n=== delta vs two_seeds ===")
    dpiv = tab.pivot_table(index="variant", columns="day", values="delta")
    dpiv["mean"] = dpiv.mean(axis=1)
    print(dpiv.round(4).sort_values("mean", ascending=False).to_string())
    tab.to_csv(OUT / "results.csv", index=False)


if __name__ == "__main__":
    main()
