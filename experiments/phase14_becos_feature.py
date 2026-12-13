"""Phase 14: variant A — `be_cos` как признак в XENDCG (не бленд percentile).

Обучаем XENDCG на днях < d с фичами FEATURES + ['be_cos'], валидируем на дне d.
Сравниваем с two_seeds (кешированные предсказания двух семян).

Диагностика сигнала:
- corr(be_cos, ccos), corr(be_cos, base_score) — дублирование既有 сигналов
- AUC be_cos на train-строках (цель: разделять ли позитивы от негативов)

Строгий гейт variant A: NDCG(XENDCG+be_cos) на дне d - two_seeds_d >= +0.0015.
Нужно пройти на d3 и d4 (>= +0.0015), d2 >= 0, одинаковый знак.

Использование:
  python experiments/phase14_becos_feature.py --day 3   # train дни 0-2, val день 3
  python experiments/phase14_becos_feature.py --day 4   # train дни 0-3, val день 4 (нужен be_cos на дне 4)
  python experiments/phase14_becos_feature.py --day 2   # train дни 0-1, val день 2
"""
from __future__ import annotations

import argparse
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

FEAT_WITH_BECOS = list(FEATURES) + ["be_cos"]
GATE = 0.0015


def load_two_seeds(day: int, sid: pd.Series) -> np.ndarray:
    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    return rank_avg(sid, [x, x2], [0.5, 0.5])


def run_day(day: int, be_paths: list[Path]) -> dict:
    be_paths = [p for p in be_paths if p is not None]
    missing = [p for p in be_paths if not p.exists()]
    if missing:
        for p in missing:
            print(f"Нет файла {p}. Сначала скачайте из Drive (notebook 03).")
        return {"day": day, "error": "missing_be_cos"}

    tr_all = pd.read_parquet(ART / "train_features.parquet")
    print(f"train_features: {tr_all.shape}")

    # объединяем все be_cos-файлы (для fold 4 нужны дни 0-3 из be_cos_train
    # и день 4 из be_cos_d4); строки уникальны по (search_id,item_id,day)
    parts = []
    for p in be_paths:
        x = pd.read_parquet(p)
        parts.append(x)
        print(f"  {p.name}: {x.shape} days={x['day'].value_counts().sort_index().to_dict()}")
    bc = pd.concat(parts, ignore_index=True)
    bc = bc.drop_duplicates(subset=["search_id", "item_id", "day"], keep="last")
    print(f"be_cos merged: {bc.shape} days={bc['day'].value_counts().sort_index().to_dict()}")

    tr = tr_all.merge(bc, on=["search_id", "item_id", "day"], how="left")
    cov = tr["be_cos"].notna().mean()
    n_nan = int(tr["be_cos"].isna().sum())
    print(f"be_cos coverage in train_features: {cov:.4f} (NaN={n_nan:,} / {len(tr):,})")
    if cov < 1.0:
        tr["be_cos"] = tr["be_cos"].fillna(tr["be_cos"].mean())
        print("  -> NaN заполнены средним")

    # ---------- диагностика сигнала ----------
    if "ccos" in tr.columns:
        print(f"corr(be_cos, ccos) = {tr['be_cos'].corr(tr['ccos']):.4f}")
    if "base_score" in tr.columns:
        print(f"corr(be_cos, base_score) = {tr['be_cos'].corr(tr['base_score']):.4f}")

    # ---------- обучение: train дни < d, val день d ----------
    tr_d = tr[tr["day"] < day].reset_index(drop=True)
    va_d = tr[tr["day"] == day].reset_index(drop=True)
    print(f"\nfold{day} train: {len(tr_d):,} rows, {tr_d['search_id'].nunique():,} queries")
    print(f"fold{day} val:   {len(va_d):,} rows, {va_d['search_id'].nunique():,} queries")
    print(f"be_cos coverage on val day{day}: {va_d['be_cos'].notna().mean():.4f}")

    # AUC be_cos на train
    y_tr = (tr_d["target"].to_numpy() > 0).astype(int)
    s_tr = tr_d["be_cos"].to_numpy(dtype=np.float64)
    ok = np.isfinite(s_tr)
    print(f"AUC be_cos (train days <{day}): {roc_auc_score(y_tr[ok], s_tr[ok]):.4f} n={ok.sum():,}")

    feats_base = list(FEATURES)
    feats_new = FEAT_WITH_BECOS

    missing_base = [c for c in feats_base if c not in tr_d.columns]
    missing_new = [c for c in feats_new if c not in tr_d.columns]
    if missing_base:
        print("MISSING base features:", missing_base); return {"day": day, "error": "missing_features"}
    if missing_new:
        print("MISSING new features:", missing_new); return {"day": day, "error": "missing_features"}

    # baseline: XENDCG без be_cos
    print(f"\n--- обучение XENDCG (без be_cos), дни <{day} -> валидация день {day} ---")
    m_base = train_generic(tr_d, va_d, XENDCG_PARAMS, features=feats_base, kind="rank",
                           rounds=3000, early_stopping=100)
    p_base = predict(m_base, va_d, feats_base).astype(np.float32)
    nd_base = float(ndcg_at(va_d, p_base))
    print(f"XENDCG base (no be_cos) d{day} ndcg = {nd_base:.5f} iter={m_base.best_iteration}")

    # new: XENDCG с be_cos
    print(f"\n--- обучение XENDCG (с be_cos), дни <{day} -> валидация день {day} ---")
    m_new = train_generic(tr_d, va_d, XENDCG_PARAMS, features=feats_new, kind="rank",
                          rounds=3000, early_stopping=100)
    p_new = predict(m_new, va_d, feats_new).astype(np.float32)
    nd_new = float(ndcg_at(va_d, p_new))
    print(f"XENDCG + be_cos d{day} ndcg = {nd_new:.5f} iter={m_new.best_iteration}")

    # two_seeds reference (кешированные предсказания двух семян)
    sid = va_d["search_id"]
    two_seeds = load_two_seeds(day, sid)
    nd_two = float(ndcg_at(va_d, two_seeds))

    delta_vs_base = nd_new - nd_base
    delta_vs_two = nd_new - nd_two
    gate = delta_vs_two >= GATE

    print(f"\n=== РЕЗУЛЬТАТ variant A (fold {day}) ===")
    print(f"XENDCG base (no be_cos) : {nd_base:.5f}")
    print(f"XENDCG + be_cos        : {nd_new:.5f}  delta vs base = {delta_vs_base:+.5f}")
    print(f"two_seeds (кэш)         : {nd_two:.5f}")
    print(f"delta +be_cos vs two_seeds = {delta_vs_two:+.5f}")
    print(f"ГЕЙТ variant A (d{day}): {'ПРОЙДЕН' if gate else 'НЕ ПРОЙДЕН'} "
          f"(need >= +{GATE} over two_seeds={nd_two:.5f})")

    # важность be_cos
    try:
        imp = m_new.feature_importance(importance_type="gain")
        names = m_new.feature_name()
        if "be_cos" in names:
            be_idx = names.index("be_cos")
            rank_pos = int(np.argsort(-imp).tolist().index(be_idx)) + 1
            print(f"be_cos feature importance (gain) = {imp[be_idx]:.4f}, rank = {rank_pos} / {len(names)}")
    except Exception as e:
        print(f"не удалось получить feature importance: {e}")

    return {
        "day": day,
        "nd_base": nd_base,
        "nd_new": nd_new,
        "nd_two": nd_two,
        "delta_vs_base": delta_vs_base,
        "delta_vs_two": delta_vs_two,
        "gate": gate,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, choices=(2, 3, 4), required=True,
                    help="день валидации (fold)")
    ap.add_argument("--be-file", default=None,
                    help="доп. путь к be_cos parquet (напр. be_cos_d4.parquet); "
                         "be_cos_train.parquet подключается всегда")
    args = ap.parse_args()

    paths = [COLAB / "be_cos_train.parquet"]
    if args.be_file:
        paths.append(Path(args.be_file))
    result = run_day(args.day, paths)

    if "error" in result:
        return 1
    return 0 if result["gate"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
