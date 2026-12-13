"""Phase 12c: confidence-weighted ensemble по pctr_gap.

Идея: там, где top1_pctr - top2_pctr мал, текущая модель «гадает».
Проверяем, помогает ли подмешать no-pctr XENDCG ТОЛЬКО на этих запросах.
Правило фиксировано: if gap < G: blend(two_seeds, no_pctr, w), else two_seeds.
Смотрим d2/d3/d4 и сетку G/w — ищем устойчивость, а не максимум на d3.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank.features import FEATURES
from rank.metrics import ndcg_at
from rank.models import XENDCG_PARAMS, predict, rank_avg, train_generic

ART = Path("artifacts")
OUT = ART / "phase12"
OUT.mkdir(parents=True, exist_ok=True)
DROP = {"pctr", "ih_pctr", "pctr_pct", "pctr_z", "pctr_maxdiff",
        "combo_rank", "rank_prod", "pctr_x_ccos", "is_top_pctr"}
NO_PCTR = [c for c in FEATURES if c not in DROP]
DAYS = (2, 3, 4)
GAPS = (0.002, 0.005, 0.01, 0.02, 0.05)
WS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gap_by_query(df: pd.DataFrame) -> pd.Series:
    def f(s):
        a = np.sort(s.to_numpy())
        return float(a[-1] - a[-2]) if len(a) > 1 else 0.0
    return df.groupby("search_id", sort=False)["pctr"].apply(f)


def ensure_nopctr(feats: pd.DataFrame, day: int) -> None:
    path = OUT / f"nopctr_d{day}.npy"
    if path.exists():
        return
    tr = feats[feats["day"] < day].reset_index(drop=True)
    va = feats[feats["day"] == day].reset_index(drop=True)
    t0 = time.time()
    m = train_generic(tr, va, XENDCG_PARAMS, features=NO_PCTR, kind="rank",
                      rounds=3000, early_stopping=100)
    p = predict(m, va, NO_PCTR).astype(np.float32)
    np.save(path, p)
    log(f"day {day}: trained no-pctr iter={m.best_iteration} ({time.time()-t0:.0f}s)")


def main() -> None:
    feats = pd.read_parquet(ART / "train_features.parquet")
    for d in DAYS:
        ensure_nopctr(feats, d)

    rows = []
    for day in DAYS:
        va = feats[feats["day"] == day].reset_index(drop=True)
        sid = va["search_id"]
        x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
        x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
        p = np.load(OUT / f"nopctr_d{day}.npy")
        base = rank_avg(sid, [x, x2], [0.5, 0.5])
        base_nd = ndcg_at(va, base)
        gap = gap_by_query(va)
        posq = va.groupby("search_id", sort=False)["target"].max()
        posq = posq[posq > 0].index
        gap_pos = gap.reindex(posq)
        for g in GAPS:
            small = set(gap_pos[gap_pos < g].index)
            rest = set(posq) - small
            m_small = va["search_id"].isin(small).to_numpy()
            m_rest = va["search_id"].isin(rest).to_numpy()
            for w in WS:
                sc = rank_avg(sid, [x, x2, p],
                              [0.5 * (1 - w), 0.5 * (1 - w), w])
                # gated score: base outside, blend inside
                final = base.copy()
                final[m_small] = sc[m_small]
                nd = ndcg_at(va, final)
                rows.append({
                    "day": day, "gap": g, "w": w,
                    "n_small": len(small), "share": len(small) / len(posq),
                    "base": base_nd, "gated": nd, "delta": nd - base_nd,
                    "small_base": ndcg_at(va[m_small], base[m_small]),
                    "small_gated": ndcg_at(va[m_small], sc[m_small]),
                    "rest_base": ndcg_at(va[m_rest], base[m_rest]),
                    "rest_gated": ndcg_at(va[m_rest], sc[m_rest]),
                })
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "gapgate_results.csv", index=False)

    print("\n=== gated delta by day/gap/w ===")
    piv = tab.pivot_table(index=["gap", "w"], columns="day", values="delta")
    print(piv.round(5).to_string())

    print("\n=== rows with all days >= 0 (sorted by min delta) ===")
    mins = tab.groupby(["gap", "w"])["delta"].min().rename("min_delta")
    means = tab.groupby(["gap", "w"])["delta"].mean().rename("mean_delta")
    out = pd.concat([mins, means], axis=1).reset_index()
    out = out.sort_values("min_delta", ascending=False)
    print(out.head(25).round(5).to_string(index=False))

    # лучший по min(d2,d3,d4)
    best = out.iloc[0]
    g, w = float(best["gap"]), float(best["w"])
    print(f"\nBEST by min: gap={g} w={w} min_delta={best['min_delta']:+.5f} "
          f"mean_delta={best['mean_delta']:+.5f}")
    print(tab[(tab.gap == g) & (tab.w == w)][
        ["day", "n_small", "share", "base", "gated", "delta",
         "small_base", "small_gated", "rest_base", "rest_gated"]
    ].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
