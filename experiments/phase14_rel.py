"""Phase 14: внутризапросные (relative) версии be_cos как признаки.

Гипотеза: NDCG считается внутри выдачи, а сырой be_cos даёт лишь глобальный
уровень. Относительные признаки (per-search_id rank/z/maxdiff) — тот же приём,
что уже работает для ccos в FEATURES.

Сравниваем на d3/d4 (дни гейта) ансамбль 2 сидов:
  raw   : FEATURES + [be_cos]
  pct   : FEATURES + [be_cos_pct]
  rel   : FEATURES + [be_cos_pct, be_cos_z, be_cos_maxdiff]
  full  : FEATURES + [be_cos] + rel
Плюс paired bootstrap CI против кэшированных two_seeds.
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
SAVE = ART / "phase14" / "rel"
GATE = 0.0015
N_BOOT = 2000

BE_FILES = [COLAB / "be_cos_train.parquet", COLAB / "be_cos_d4.parquet"]

SETS: dict[str, list[str]] = {
    "raw": ["be_cos"],
    "pct": ["be_cos_pct"],
    "rel": ["be_cos_pct", "be_cos_z", "be_cos_maxdiff"],
    "full": ["be_cos", "be_cos_pct", "be_cos_z", "be_cos_maxdiff"],
}


def load_merged() -> pd.DataFrame:
    tr = pd.read_parquet(ART / "train_features.parquet")
    parts = [pd.read_parquet(p) for p in BE_FILES]
    bc = pd.concat(parts, ignore_index=True).drop_duplicates(
        subset=["search_id", "item_id", "day"], keep="last")
    tr = tr.merge(bc, on=["search_id", "item_id", "day"], how="left")
    assert tr["be_cos"].notna().all()
    g = tr.groupby("search_id", sort=False)["be_cos"]
    tr["be_cos_pct"] = g.rank(pct=True, method="average").astype(np.float32)
    mean = g.transform("mean")
    std = g.transform("std").replace(0, np.nan)
    tr["be_cos_z"] = ((tr["be_cos"] - mean) / std).fillna(0).astype(np.float32)
    tr["be_cos_maxdiff"] = (tr["be_cos"] - g.transform("max")).astype(np.float32)
    del g, mean, std
    return tr


def two_seeds_pred(day: int, va: pd.DataFrame) -> np.ndarray:
    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    return rank_avg(va["search_id"], [x, x2], [0.5, 0.5])


def train_set(tr: pd.DataFrame, day: int, name: str, extra: list[str]) -> np.ndarray:
    tr_d = tr[tr["day"] < day]
    va = tr[tr["day"] == day].reset_index(drop=True)
    feats = list(FEATURES) + extra
    preds = []
    for tag, params in (("s42", XENDCG_PARAMS), ("s7", XENDCG_PARAMS_2)):
        key = SAVE / f"d{day}_{name}_{tag}.npy"
        if key.exists():
            p = np.load(key)
        else:
            m = train_generic(tr_d, va, params, features=feats, kind="rank",
                              rounds=3000, early_stopping=100)
            p = predict(m, va, feats).astype(np.float32)
            np.save(key, p)
            if tag == "s42" and day == 3:
                imp = m.feature_importance(importance_type="gain")
                names = m.feature_name()
                for c in extra:
                    i = names.index(c)
                    print(f"    gain({c})={imp[i]:.1f} rank={int(np.argsort(-imp).tolist().index(i)) + 1}/{len(names)}")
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
    SAVE.mkdir(parents=True, exist_ok=True)
    tr = load_merged()
    rows = []
    for day in (3, 4):
        print(f"\n=== day {day} ===")
        va = tr[tr["day"] == day].reset_index(drop=True)
        base_pq = ndcg_per_query(va, two_seeds_pred(day, va))
        nd_base = float(np.mean(base_pq))
        print(f"  two_seeds: {nd_base:.5f}")
        for name, extra in SETS.items():
            print(f"  -- {name}: {extra}")
            p = train_set(tr, day, name, extra)
            pq = ndcg_per_query(va, p)
            nd = float(np.mean(pq))
            m, lo, hi = paired_ci(pq, base_pq, seed=day)
            rows.append({"day": day, "set": name, "ndcg": nd, "base": nd_base,
                         "delta": nd - nd_base, "ci_lo": lo, "ci_hi": hi})
            print(f"    ndcg={nd:.5f} delta={nd - nd_base:+.5f} CI=[{lo:+.5f},{hi:+.5f}]")

    df = pd.DataFrame(rows)
    print("\n=== сводка ===")
    print(df.pivot_table(index="set", columns="day", values="delta")
          .to_string(float_format=lambda x: f"{x:+.5f}"))
    print("\n=== CI_lo ===")
    print(df.pivot_table(index="set", columns="day", values="ci_lo")
          .to_string(float_format=lambda x: f"{x:+.5f}"))
    print("\n=== гейт ===")
    for name, g in df.groupby("set"):
        sub = g.set_index("day")
        d3_ok = sub.loc[3, "delta"] >= GATE and sub.loc[3, "ci_lo"] > 0
        d4_ok = sub.loc[4, "delta"] >= GATE and sub.loc[4, "ci_lo"] > 0
        print(f"  {name:<5}: d3={d3_ok} d4={d4_ok} -> "
              f"{'ПРОЙДЕН' if (d3_ok and d4_ok) else 'НЕ ПРОЙДЕН'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
