"""Phase 12b: no-pctr XENDCG на срезе pctr_gap < 0.005 (проверка гипотезы).

Срез: позитивные запросы, где top1_pctr - top2_pctr < GAP.
Сравниваем текущую two_seeds и no-pctr модель на срезе и вне среза.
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
OUT = ART / "phase12"
OUT.mkdir(parents=True, exist_ok=True)

DROP = {
    "pctr", "ih_pctr", "pctr_pct", "pctr_z", "pctr_maxdiff",
    "combo_rank", "rank_prod", "pctr_x_ccos", "is_top_pctr",
}
NO_PCTR = [c for c in FEATURES if c not in DROP]
GAP = 0.005


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gap_by_query(df: pd.DataFrame) -> pd.Series:
    def f(s):
        a = np.sort(s.to_numpy())
        return float(a[-1] - a[-2]) if len(a) > 1 else 0.0
    return df.groupby("search_id", sort=False)["pctr"].apply(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--gap", type=float, default=GAP)
    args = ap.parse_args()

    feats = pd.read_parquet(ART / "train_features.parquet")
    log(f"features: {len(FEATURES)} -> no_pctr {len(NO_PCTR)}; removed {sorted(DROP)}")

    rows = []
    for day in args.days:
        tr = feats[feats["day"] < day].reset_index(drop=True)
        va = feats[feats["day"] == day].reset_index(drop=True)
        sid = va["search_id"]
        x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
        x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
        base = rank_avg(sid, [x, x2], [0.5, 0.5])

        path = OUT / f"nopctr_d{day}.npy"
        if path.exists():
            p = np.load(path)
        else:
            t0 = time.time()
            m = train_generic(tr, va, XENDCG_PARAMS, features=NO_PCTR, kind="rank",
                              rounds=args.rounds, early_stopping=100)
            p = predict(m, va, NO_PCTR).astype(np.float32)
            np.save(path, p)
            log(f"day {day}: trained no-pctr iter={m.best_iteration} "
                f"({time.time() - t0:.0f}s) full_ndcg={ndcg_at(va, p):.4f}")

        # pctr gap per query
        gap = gap_by_query(va)
        posq = va.groupby("search_id", sort=False)["target"].max()
        posq = posq[posq > 0].index
        gap_pos = gap.reindex(posq)
        small = set(gap_pos[gap_pos < args.gap].index)
        rest = set(posq) - small

        def on(idx):
            mask = va["search_id"].isin(idx).to_numpy()
            d = va[mask]
            if d.empty:
                return np.nan
            return ndcg_at(d, base[mask])

        def on_p(idx, score):
            mask = va["search_id"].isin(idx).to_numpy()
            d = va[mask]
            if d.empty:
                return np.nan
            return ndcg_at(d, score[mask])

        # бленды на полном дне
        best = (-1, None)
        for w in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 1.0):
            if w == 0:
                sc = base
            elif w == 1:
                sc = p
            else:
                sc = rank_avg(sid, [x, x2, p], [0.5 * (1 - w), 0.5 * (1 - w), w])
            nd = ndcg_at(va, sc)
            if nd > best[0]:
                best = (nd, w)
        row = {
            "day": day,
            "n_pos_q": len(posq),
            "n_small": len(small),
            "n_rest": len(rest),
            "base_full": ndcg_at(va, base),
            "nopctr_full": ndcg_at(va, p),
            "base_small": on(small),
            "nopctr_small": on_p(small, p),
            "base_rest": on(rest),
            "nopctr_rest": on_p(rest, p),
            "best_full": best[0],
            "best_w": best[1],
            "base_small_w0": on(small),
            "nopctr_small_w1": on_p(small, p),
        }
        # бленд только на small: применяем в малом срезе, но замеряем на нём
        for w in (0.1, 0.2, 0.3, 0.5):
            sc = rank_avg(sid, [x, x2, p], [0.5 * (1 - w), 0.5 * (1 - w), w])
            row[f"blend_small_w{w}"] = on_p(small, sc)
            row[f"blend_rest_w{w}"] = on_p(rest, sc)
        rows.append(row)
        log(f"day {day}: {row}")

    tab = pd.DataFrame(rows)
    print("\n=== no-pctr vs two_seeds ===")
    print(tab.round(5).to_string(index=False))
    tab.to_csv(OUT / "nopctr_gap_results.csv", index=False)


if __name__ == "__main__":
    main()
