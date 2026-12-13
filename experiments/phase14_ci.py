"""Phase 14: paired bootstrap CI для кандидатов ensemble + be_cos/be_pct.

Обучаем на d3 и d4 по 2 сида для каждого набора признаков, строим:
  * cand_cos  — ансамбль 2 сидов с be_cos;
  * cand_pct  — ансамбль 2 сидов с be_pct;
  * cand_all  — ансамбль 4 моделей (cos+pct, поровну).
Считаем per-query NDCG@10 и paired bootstrap 95% CI разницы с two_seeds.
Предсказания сохраняем в artifacts/phase14/.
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
SAVE = ART / "phase14"
GATE = 0.0015
N_BOOT = 2000

BE_FILES = [COLAB / "be_cos_train.parquet", COLAB / "be_cos_d4.parquet"]


def load_merged() -> pd.DataFrame:
    tr = pd.read_parquet(ART / "train_features.parquet")
    parts = [pd.read_parquet(p) for p in BE_FILES]
    bc = pd.concat(parts, ignore_index=True).drop_duplicates(
        subset=["search_id", "item_id", "day"], keep="last")
    tr = tr.merge(bc, on=["search_id", "item_id", "day"], how="left")
    assert tr["be_cos"].notna().all()
    tr["be_pct"] = tr.groupby("day")["be_cos"].rank(pct=True)
    return tr


def two_seeds_pred(day: int, va: pd.DataFrame) -> np.ndarray:
    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    return rank_avg(va["search_id"], [x, x2], [0.5, 0.5])


def train_preds(tr: pd.DataFrame, day: int, cols: list[str]) -> dict[str, np.ndarray]:
    tr_d = tr[tr["day"] < day]
    va = tr[tr["day"] == day].reset_index(drop=True)
    out: dict[str, np.ndarray] = {}
    for col in cols:
        feats = list(FEATURES) + [col]
        preds = []
        for tag, params in (("s42", XENDCG_PARAMS), ("s7", XENDCG_PARAMS_2)):
            key = SAVE / f"d{day}_{col}_{tag}.npy"
            if key.exists():
                p = np.load(key)
                print(f"    {col}/{tag}: cached")
            else:
                m = train_generic(tr_d, va, params, features=feats, kind="rank",
                                  rounds=3000, early_stopping=100)
                p = predict(m, va, feats).astype(np.float32)
                np.save(key, p)
                print(f"    {col}/{tag}: iter={m.best_iteration}")
            preds.append(p)
        out[col] = rank_avg(va["search_id"], preds, [0.5, 0.5])
    return out


def paired_ci(cand_pq: pd.Series, base_pq: pd.Series, seed: int = 0):
    idx = cand_pq.index.intersection(base_pq.index)
    c = cand_pq.loc[idx].to_numpy()
    b = base_pq.loc[idx].to_numpy()
    d = c - b
    rng = np.random.default_rng(seed)
    n = len(d)
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        s = rng.integers(0, n, n)
        boot[i] = d[s].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main() -> int:
    SAVE.mkdir(parents=True, exist_ok=True)
    tr = load_merged()
    cols = ["be_cos", "be_pct"]
    rows = []

    for day in (3, 4):
        print(f"\n=== day {day} ===")
        va = tr[tr["day"] == day].reset_index(drop=True)
        preds = train_preds(tr, day, cols)
        base = two_seeds_pred(day, va)
        base_pq = ndcg_per_query(va, base)
        nd_base = float(np.mean(base_pq))

        cands = {"cos": preds["be_cos"], "pct": preds["be_pct"]}
        allp = [preds["be_cos"], preds["be_pct"]]  # уже ансамбли по 2 сида
        # 4 модели: пересобираем по отдельным сидам из кэша
        four = []
        for col in cols:
            for tag in ("s42", "s7"):
                four.append(np.load(SAVE / f"d{day}_{col}_{tag}.npy"))
        cands["all4"] = rank_avg(va["search_id"], four, [0.25] * 4)

        for name, p in cands.items():
            pq = ndcg_per_query(va, p)
            nd = float(np.mean(pq))
            mean_d, lo, hi = paired_ci(pq, base_pq, seed=day)
            rows.append({"day": day, "cand": name, "ndcg": nd, "base": nd_base,
                         "delta": nd - nd_base, "ci_lo": lo, "ci_hi": hi})
            print(f"  {name:<5}: ndcg={nd:.5f} base={nd_base:.5f} "
                  f"delta={nd - nd_base:+.5f} CI95=[{lo:+.5f},{hi:+.5f}]")

    print("\n=== СВОДКА ===")
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: f"{x:+.5f}"))

    print("\n=== гейт (delta >= +0.0015 и CI_lo > 0 на d3 и d4) ===")
    for name, g in df.groupby("cand"):
        sub = g.set_index("day")
        d3_ok = sub.loc[3, "delta"] >= GATE and sub.loc[3, "ci_lo"] > 0
        d4_ok = sub.loc[4, "delta"] >= GATE and sub.loc[4, "ci_lo"] > 0
        print(f"  {name:<5}: d3={d3_ok} d4={d4_ok} -> "
              f"{'ПРОЙДЕН' if (d3_ok and d4_ok) else 'НЕ ПРОЙДЕН'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
