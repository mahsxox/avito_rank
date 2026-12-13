"""Phase 14: двухсидовый ансамбль XENDCG с be_cos как признаком.

Кандидат на платформу должен повторять текущий лучший рецепт (two_seeds:
XENDCG seed42 + XENDCG2 seed7, 50/50 percentile), но с добавленным be_cos.
Проверяем d2/d3/d4 против кэшированных two_seeds.

be_cos (raw) и be_pct (per-day percentile ранги, убирают межсуточный сдвиг).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from rank.features import FEATURES
from rank.metrics import ndcg_at
from rank.models import (XENDCG_PARAMS, XENDCG_PARAMS_2, predict, rank_avg,
                         train_generic)

ART = Path("artifacts")
COLAB = ART / "colab"
GATE = 0.0015

BE_FILES = [COLAB / "be_cos_train.parquet", COLAB / "be_cos_d4.parquet"]


def load_merged() -> pd.DataFrame:
    tr = pd.read_parquet(ART / "train_features.parquet")
    parts = [pd.read_parquet(p) for p in BE_FILES]
    bc = pd.concat(parts, ignore_index=True).drop_duplicates(
        subset=["search_id", "item_id", "day"], keep="last")
    tr = tr.merge(bc, on=["search_id", "item_id", "day"], how="left")
    assert tr["be_cos"].notna().all(), "be_cos coverage < 100%"
    tr["be_pct"] = tr.groupby("day")["be_cos"].rank(pct=True)
    return tr


def two_seeds(day: int, va: pd.DataFrame) -> float:
    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    return float(ndcg_at(va, rank_avg(va["search_id"], [x, x2], [0.5, 0.5])))


def run(tr: pd.DataFrame, day: int, col: str | None) -> dict:
    train_days = list(range(day))
    tr_d = tr[tr["day"].isin(train_days)]
    va = tr[tr["day"] == day].reset_index(drop=True)
    feats = list(FEATURES) + ([col] if col else [])

    preds = []
    iters = []
    for tag, params in (("s42", XENDCG_PARAMS), ("s7", XENDCG_PARAMS_2)):
        m = train_generic(tr_d, va, params, features=feats, kind="rank",
                          rounds=3000, early_stopping=100)
        preds.append(predict(m, va, feats).astype(np.float32))
        iters.append(m.best_iteration)
        print(f"    {tag} iter={m.best_iteration}")
    p = rank_avg(va["search_id"], preds, [0.5, 0.5])
    nd = float(ndcg_at(va, p))
    nd_two = two_seeds(day, va)
    return {"day": day, "col": col or "none", "nd": nd, "nd_two": nd_two,
            "delta": nd - nd_two, "iters": iters}


def main() -> int:
    tr = load_merged()
    days = (2, 3, 4)
    cols = ("be_pct", "be_cos")

    # baseline без be_cos: тот же двухсидовый рецепт (контроль на дне)
    rows = []
    print("\n=== ensemble baseline (no be_cos) ===")
    for d in days:
        r = run(tr, d, None)
        rows.append(r)
        print(f"  d{d}: ndcg={r['nd']:.5f} two_seeds={r['nd_two']:.5f} "
              f"delta={r['delta']:+.5f}")

    for col in cols:
        print(f"\n=== ensemble + {col} ===")
        for d in days:
            r = run(tr, d, col)
            rows.append(r)
            print(f"  d{d}: ndcg={r['nd']:.5f} two_seeds={r['nd_two']:.5f} "
                  f"delta={r['delta']:+.5f} iters={r['iters']}")

    print("\n=== сводка (delta vs two_seeds) ===")
    df = pd.DataFrame(rows)
    piv = df.pivot_table(index="col", columns="day", values="delta")
    print(piv.to_string(float_format=lambda x: f"{x:+.5f}"))

    print("\n=== гейт ===")
    for col in cols:
        sub = df[df["col"] == col].set_index("day")["delta"]
        signs_ok = (sub > 0).all()
        d3_ok = sub.get(3, -1) >= GATE
        d4_ok = sub.get(4, -1) >= GATE
        ok = bool(signs_ok and d3_ok and d4_ok)
        print(f"  {col}: same_sign={signs_ok} d3>={GATE}:{d3_ok} "
              f"d4>={GATE}:{d4_ok} -> {'ПРОЙДЕН' if ok else 'НЕ ПРОЙДЕН'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
