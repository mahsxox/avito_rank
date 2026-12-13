"""Phase 14: комбинируем два семантических представления.

  * rel   — query-relative be_cos (pct/z/maxdiff): сильно на d3;
  * gpct  — day-global percentile be_cos: сильно на d4.
Оба выводятся из одного be_cos, поэтому заявка не требует новых энкодеров.

1) Ансамбль предсказаний (кэш из phase14_ci и phase14_rel) — без обучения.
2) Набор признаков combo: FEATURES + [be_pct] + rel3 — обучение 2 сидов.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from rank.features import FEATURES
from rank.metrics import ndcg_at, ndcg_per_query
from rank.models import (XENDCG_PARAMS, XENDCG_PARAMS_2, predict, rank_avg,
                         train_generic)

ART = Path("artifacts")
COLAB = ART / "colab"
P14 = ART / "phase14"
REL = P14 / "rel"
GATE = 0.0015
N_BOOT = 2000


def load_merged() -> pd.DataFrame:
    tr = pd.read_parquet(ART / "train_features.parquet")
    parts = [pd.read_parquet(COLAB / "be_cos_train.parquet"),
             pd.read_parquet(COLAB / "be_cos_d4.parquet")]
    bc = pd.concat(parts, ignore_index=True).drop_duplicates(
        subset=["search_id", "item_id", "day"], keep="last")
    tr = tr.merge(bc, on=["search_id", "item_id", "day"], how="left")
    assert tr["be_cos"].notna().all()
    tr["be_pct"] = tr.groupby("day")["be_cos"].rank(pct=True).astype(np.float32)
    g = tr.groupby("search_id", sort=False)["be_cos"]
    tr["be_cos_pct"] = g.rank(pct=True, method="average").astype(np.float32)
    mean = g.transform("mean")
    std = g.transform("std").replace(0, np.nan)
    tr["be_cos_z"] = ((tr["be_cos"] - mean) / std).fillna(0).astype(np.float32)
    tr["be_cos_maxdiff"] = (tr["be_cos"] - g.transform("max")).astype(np.float32)
    return tr


def two_seeds_pred(day: int, va: pd.DataFrame) -> np.ndarray:
    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    return rank_avg(va["search_id"], [x, x2], [0.5, 0.5])


def cached(day: int, col: str, tag: str) -> np.ndarray:
    p = P14 / f"d{day}_{col}_{tag}.npy"
    if p.exists():
        return np.load(p)
    p = REL / f"d{day}_{col}_{tag}.npy"
    return np.load(p)


def train_combo(tr: pd.DataFrame, day: int) -> np.ndarray:
    extra = ["be_pct", "be_cos_pct", "be_cos_z", "be_cos_maxdiff"]
    tr_d = tr[tr["day"] < day]
    va = tr[tr["day"] == day].reset_index(drop=True)
    feats = list(FEATURES) + extra
    preds = []
    for tag, params in (("s42", XENDCG_PARAMS), ("s7", XENDCG_PARAMS_2)):
        key = P14 / f"d{day}_combo_{tag}.npy"
        if key.exists():
            p = np.load(key)
        else:
            m = train_generic(tr_d, va, params, features=feats, kind="rank",
                              rounds=3000, early_stopping=100)
            p = predict(m, va, feats).astype(np.float32)
            np.save(key, p)
        preds.append(p)
    return rank_avg(va["search_id"], preds, [0.5, 0.5])


def paired_ci(cand_pq: pd.Series, base_pq: pd.Series, seed: int = 0):
    idx = cand_pq.index.intersection(base_pq.index)
    d = cand_pq.loc[idx].to_numpy() - base_pq.loc[idx].to_numpy()
    rng = np.random.default_rng(seed)
    n = len(d)
    boot = rng.choice(d, size=(N_BOOT, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main() -> int:
    tr = load_merged()
    rows = []
    for day in (3, 4):
        print(f"\n=== day {day} ===")
        va = tr[tr["day"] == day].reset_index(drop=True)
        sid = va["search_id"]
        base_pq = ndcg_per_query(va, two_seeds_pred(day, va))
        nd_base = float(np.mean(base_pq))

        cands: dict[str, np.ndarray] = {
            "rel2": rank_avg(sid, [cached(day, "rel", "s42"), cached(day, "rel", "s7")]),
            "gpct2": rank_avg(sid, [cached(day, "be_pct", "s42"), cached(day, "be_pct", "s7")]),
            "combo4": rank_avg(sid, [cached(day, "rel", "s42"), cached(day, "rel", "s7"),
                                     cached(day, "be_pct", "s42"), cached(day, "be_pct", "s7")]),
            "combo6": rank_avg(sid, [cached(day, "rel", "s42"), cached(day, "rel", "s7"),
                                     cached(day, "be_pct", "s42"), cached(day, "be_pct", "s7"),
                                     cached(day, "raw", "s42"), cached(day, "raw", "s7")]),
            "feat": train_combo(tr, day),
        }
        for name, p in cands.items():
            pq = ndcg_per_query(va, p)
            nd = float(np.mean(pq))
            m, lo, hi = paired_ci(pq, base_pq, seed=day)
            rows.append({"day": day, "cand": name, "ndcg": nd, "base": nd_base,
                         "delta": nd - nd_base, "ci_lo": lo, "ci_hi": hi})
            print(f"  {name:<7}: ndcg={nd:.5f} delta={nd - nd_base:+.5f} "
                  f"CI=[{lo:+.5f},{hi:+.5f}]")

    df = pd.DataFrame(rows)
    print("\n=== delta ===")
    print(df.pivot_table(index="cand", columns="day", values="delta")
          .to_string(float_format=lambda x: f"{x:+.5f}"))
    print("\n=== гейт ===")
    for name, g in df.groupby("cand"):
        sub = g.set_index("day")
        d3_ok = sub.loc[3, "delta"] >= GATE and sub.loc[3, "ci_lo"] > 0
        d4_ok = sub.loc[4, "delta"] >= GATE and sub.loc[4, "ci_lo"] > 0
        print(f"  {name:<7}: d3={d3_ok} d4={d4_ok} -> "
              f"{'ПРОЙДЕН' if (d3_ok and d4_ok) else 'НЕ ПРОЙДЕН'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
