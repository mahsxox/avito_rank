"""Phase 12d: специализированный no-pctr XENDCG, обученный ТОЛЬКО на
запросах с pctr_gap < G. Проверяем, учится ли модель лучше использовать
текст там, где pctr не различает кандидатов.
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
OUT = ART / "phase12"
OUT.mkdir(parents=True, exist_ok=True)
DROP = {"pctr", "ih_pctr", "pctr_pct", "pctr_z", "pctr_maxdiff",
        "combo_rank", "rank_prod", "pctr_x_ccos", "is_top_pctr"}
NO_PCTR = [c for c in FEATURES if c not in DROP]
G = 0.005
WS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gap_series(df: pd.DataFrame) -> pd.Series:
    def f(s):
        a = np.sort(s.to_numpy())
        return float(a[-1] - a[-2]) if len(a) > 1 else 0.0
    return df.groupby("search_id", sort=False)["pctr"].apply(f)


def main() -> None:
    feats = pd.read_parquet(ART / "train_features.parquet")
    gap = gap_series(feats)
    feats["_gap"] = feats["search_id"].map(gap)
    rows = []
    for day in (2, 3, 4):
        tr_all = feats[feats["day"] < day].reset_index(drop=True)
        va = feats[feats["day"] == day].reset_index(drop=True)
        tr = tr_all[tr_all["_gap"] < G].reset_index(drop=True)
        log(f"day {day}: train rows {len(tr):,} / {len(tr_all):,} "
            f"({len(tr) / len(tr_all):.1%}), queries {tr['search_id'].nunique():,}")
        sid = va["search_id"]
        x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
        x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
        base = rank_avg(sid, [x, x2], [0.5, 0.5])
        path = OUT / f"nopctr_hard_d{day}.npy"
        if path.exists():
            p = np.load(path)
        else:
            t0 = time.time()
            m = train_generic(tr, va, XENDCG_PARAMS, features=NO_PCTR,
                              kind="rank", rounds=400, early_stopping=1000)
            p = predict(m, va, NO_PCTR).astype(np.float32)
            np.save(path, p)
            log(f"day {day}: trained iter={m.best_iteration} ({time.time()-t0:.0f}s)")

        gapv = gap_series(va)
        posq = va.groupby("search_id", sort=False)["target"].max()
        posq = posq[posq > 0].index
        gpos = gapv.reindex(posq)
        small = set(gpos[gpos < G].index)
        m_small = va["search_id"].isin(small).to_numpy()
        base_nd = ndcg_at(va, base)
        row = {
            "day": day, "n_small": len(small),
            "base_full": base_nd,
            "hard_solo_full": ndcg_at(va, p),
            "base_small": ndcg_at(va[m_small], base[m_small]),
            "hard_solo_small": ndcg_at(va[m_small], p[m_small]),
        }
        for w in WS:
            sc = rank_avg(sid, [x, x2, p],
                          [0.5 * (1 - w), 0.5 * (1 - w), w])
            final = base.copy()
            final[m_small] = sc[m_small]
            row[f"gated_w{w}"] = ndcg_at(va, final)
            row[f"gated_delta_w{w}"] = row[f"gated_w{w}"] - base_nd
            row[f"small_gated_w{w}"] = ndcg_at(va[m_small], sc[m_small])
        rows.append(row)

    tab = pd.DataFrame(rows)
    print("\n=== specialized no-pctr on hard queries ===")
    print(tab.round(5).to_string(index=False))
    tab.to_csv(OUT / "gapspecial_results.csv", index=False)


if __name__ == "__main__":
    main()
