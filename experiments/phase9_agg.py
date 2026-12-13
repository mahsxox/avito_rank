"""Phase 9d: сравнение способов агрегации моделей внутри выдачи.

rank_avg использует перцентили (грубо при ~33 объектах). Пробуем:
raw, z-score, min-max, reciprocal rank, geometric mean, median, Borda.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank.metrics import ndcg_at, ndcg_per_query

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


def agg(sid, scores, method, weights=None):
    s = pd.Series(np.asarray(sid))
    w = np.asarray(weights if weights else [1.0] * len(scores), dtype=float)
    w = w / w.sum()
    out = np.zeros(len(scores[0]), dtype=np.float64)
    for sc, wi in zip(scores, w):
        v = pd.Series(np.asarray(sc, dtype=np.float64))
        g = v.groupby(s.to_numpy())
        if method == "pct":
            t = g.rank(pct=True)
        elif method == "rank":
            t = g.rank(method="average")
        elif method == "raw":
            t = v
        elif method == "z":
            m = g.transform("mean")
            sd = g.transform("std").replace(0, np.nan)
            t = ((v - m) / sd).fillna(0.0)
        elif method == "minmax":
            mn, mx = g.transform("min"), g.transform("max")
            t = ((v - mn) / (mx - mn).replace(0, np.nan)).fillna(0.5)
        else:
            raise ValueError(method)
        out += wi * t.to_numpy()
    return out


def main() -> None:
    feats = pd.read_parquet(ART / "train_features.parquet",
                            columns=["search_id", "item_id", "day", "target"])
    rows = []
    for day in (4, 3, 2):
        va = feats[feats["day"] == day].reset_index(drop=True)
        sid = va["search_id"].to_numpy()
        x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
        x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
        models = {"x": x, "x2": x2}
        catp = OUT / f"cat_d{day}.npy"
        if catp.exists():
            models["cat"] = np.load(catp)

        cur = agg(sid, [x, x2], "pct")
        cur_pq = ndcg_per_query(va, cur)
        variants = {}
        for m in ("pct", "rank", "raw", "z", "minmax"):
            variants[f"two_{m}"] = agg(sid, [x, x2], m)
        variants["two_softmax"] = agg(sid, [x, x2], "z")  # duplicate sanity
        if "cat" in models:
            for m in ("pct", "z", "minmax"):
                variants[f"two+cat_{m}"] = agg(sid, [x, x2, models["cat"]], m,
                                               [0.4, 0.4, 0.2])
                variants[f"two+cat03_{m}"] = agg(sid, [x, x2, models["cat"]], m,
                                                 [0.35, 0.35, 0.3])
        for name, sc in variants.items():
            if name == "two_pct":
                continue
            stat = paired_bootstrap(cur_pq, ndcg_per_query(va, sc))
            rows.append({"day": day, "variant": name, "ndcg@10": float(ndcg_at(va, sc)),
                         **stat})
            log(f"d{day} {name:>16}: ndcg={rows[-1]['ndcg@10']:.4f} "
                f"d={stat['delta']:+.4f} [{stat['ci_low']:+.4f},{stat['ci_high']:+.4f}] "
                f"p={stat['p_win']:.2f}")
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "agg_results.csv", index=False)
    print("\n=== NDCG@10 ===")
    print(tab.pivot_table(index="variant", columns="day", values="ndcg@10")
          .round(4).assign(mean=lambda d: d.mean(axis=1)).sort_values("mean", ascending=False)
          .to_string())
    print("\n=== delta vs two_pct ===")
    print(tab.pivot_table(index="variant", columns="day", values="delta")
          .round(4).assign(mean=lambda d: d.mean(axis=1))
          .assign(min=lambda d: d.min(axis=1)).sort_values("mean", ascending=False)
          .to_string())


if __name__ == "__main__":
    main()
