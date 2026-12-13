"""Phase 14 diagnostics: почему be_cos помогает на d3, но вредит на d4?

Ключевая асимметрия: be_cos посчитан энкодером be3_fold3 (обучен на днях 0-2).
- fold 3: train = дни 0-2 -> be_cos in-sample для энкодера; val day 3 out-of-sample.
- fold 4: train = дни 0-3, но дни 0-2 in-sample, а день 3 out-of-sample -> train смешан.

Проверяем:
  1. Диагностика be_cos по дням (mean/std, AUC, corr с ccos/base_score).
  2. Probe A: train только дни 0-2 (однородный in-sample) -> val day 4.
  3. Probe B: per-day percentile be_cos (убирает межсуточный сдвиг) ->
     train 0-2 -> val 3 и train 0-3 -> val 4.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from rank.features import FEATURES
from rank.metrics import ndcg_at
from rank.models import XENDCG_PARAMS, predict, rank_avg, train_generic
from sklearn.metrics import roc_auc_score

ART = Path("artifacts")
COLAB = ART / "colab"
GATE = 0.0015

BE_FILES = [COLAB / "be_cos_train.parquet", COLAB / "be_cos_d4.parquet"]


def load_merged() -> pd.DataFrame:
    tr = pd.read_parquet(ART / "train_features.parquet")
    parts = []
    for p in BE_FILES:
        x = pd.read_parquet(p)
        parts.append(x)
        print(f"  {p.name}: {x.shape} days={x['day'].value_counts().sort_index().to_dict()}")
    bc = pd.concat(parts, ignore_index=True).drop_duplicates(
        subset=["search_id", "item_id", "day"], keep="last")
    tr = tr.merge(bc, on=["search_id", "item_id", "day"], how="left")
    print(f"coverage be_cos: {tr['be_cos'].notna().mean():.4f}")
    return tr


def day_diagnostics(tr: pd.DataFrame) -> None:
    print("\n=== диагностика be_cos по дням ===")
    print(f"{'day':>3} {'rows':>9} {'pos%':>6} {'mean':>8} {'std':>7} "
          f"{'auc':>7} {'corr_ccos':>10} {'corr_base':>10}")
    for d, g in tr.groupby("day"):
        y = (g["target"].to_numpy() > 0).astype(int)
        s = g["be_cos"].to_numpy(dtype=np.float64)
        ok = np.isfinite(s)
        auc = roc_auc_score(y[ok], s[ok]) if len(np.unique(y[ok])) > 1 else float("nan")
        cc = g["be_cos"].corr(g["ccos"]) if "ccos" in g.columns else float("nan")
        cb = g["be_cos"].corr(g["base_score"]) if "base_score" in g.columns else float("nan")
        print(f"{d:>3} {len(g):>9,} {100*y.mean():>5.2f}% {np.nanmean(s):>8.4f} "
              f"{np.nanstd(s):>7.4f} {auc:>7.4f} {cc:>10.4f} {cb:>10.4f}")


def train_eval(tr: pd.DataFrame, day: int, train_days: list[int],
               feats: list[str], label: str) -> float:
    tr_d = tr[tr["day"].isin(train_days)]
    va_d = tr[tr["day"] == day].reset_index(drop=True)
    m = train_generic(tr_d, va_d, XENDCG_PARAMS, features=feats, kind="rank",
                      rounds=3000, early_stopping=100)
    p = predict(m, va_d, feats).astype(np.float32)
    nd = float(ndcg_at(va_d, p))
    print(f"  {label:<42} ndcg={nd:.5f} iter={m.best_iteration}")
    return nd


def two_seeds(day: int, va: pd.DataFrame) -> float:
    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    return float(ndcg_at(va, rank_avg(va["search_id"], [x, x2], [0.5, 0.5])))


def probe(tr: pd.DataFrame, day: int, train_days: list[int],
          col: str, tag: str) -> None:
    feats_new = list(FEATURES) + [col]
    print(f"\n--- {tag}: train days {train_days} -> val day {day}, col={col} ---")
    nd_base = train_eval(tr, day, train_days, list(FEATURES), "base (no be_cos)")
    nd_new = train_eval(tr, day, train_days, feats_new, f"+{col}")
    va = tr[tr["day"] == day]
    nd_two = two_seeds(day, va.reset_index(drop=True))
    print(f"  two_seeds d{day} = {nd_two:.5f}")
    print(f"  delta base->+{col}: {nd_new - nd_base:+.5f} | vs two_seeds: {nd_new - nd_two:+.5f}")


def main() -> int:
    tr = load_merged()
    day_diagnostics(tr)

    # per-day percentile: убирает сдвиг распределения be_cos между днями
    tr["be_pct"] = tr.groupby("day")["be_cos"].rank(pct=True)

    # Probe A: однородная train (дни 0-2 in-sample для энкодера) -> d4
    probe(tr, 4, [0, 1, 2], "be_cos", "Probe A (однородный train)")

    # Probe B: per-day percentile be_cos, sym fold 3 и fold 4
    probe(tr, 3, [0, 1, 2], "be_pct", "Probe B (pct) fold3")
    probe(tr, 4, [0, 1, 2, 3], "be_pct", "Probe B (pct) fold4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
