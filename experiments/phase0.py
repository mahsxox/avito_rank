"""
Phase 0: быстрые диагностики, где реально лежит запас качества.

Для каждого отложенного дня (4 и 3) считает точный NDCG@10:
  * базовые оракулы (pctr, текст);
  * ablations XENDCG: без pctr, без истории, без item-истории, без текста;
  * альтернативные цели: регрессия L1/L2/Tweedie, multiclass, двухступенчатый contact.

Результат: artifacts/phase0/results.csv и предсказания artifacts/phase0/*.npz.
Запуск: python experiments/phase0.py [--days 4 3]
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank.features import FEATURES, HIST_FEATURES, TEXT_FEATURES
from rank.metrics import ndcg_at
from rank.models import ENSEMBLE, MODELS, predict_with, rank_avg, train_generic, train_model

ART = Path("artifacts")
OUT = ART / "phase0"

# ---------------------------------------------------------------- feature groups
PCTR_FEATURES = list(dict.fromkeys(
    [f for f in FEATURES if "pctr" in f.lower()]
    + ["combo_rank", "rank_prod", "is_top_pctr"]))
TEXT_COLS = set(TEXT_FEATURES) | {"q_cover", "t_cover", "idf_common", "wtcov", "ccont"}
TEXT_FEATURES_ALL = [f for f in FEATURES
                     if f in TEXT_COLS or any(f == f"{c}_{s}" for c in TEXT_COLS
                                              for s in ("pct", "z", "maxdiff"))
                     ] + ["pctr_x_ccos", "rank_prod", "combo_rank"]
ITEM_FEATURES_ALL = [f for f in FEATURES
                     if f.startswith(("ih_", "qi_"))
                     or f in ("item_seen", "item_all_freq", "log_item_all_freq")]
HIST_FEATURES_ALL = [f for f in FEATURES
                     if f.startswith(("ih_", "qi_", "q_freq", "q_tgt"))
                     or f in ("item_seen",)]


def minus(all_features: list[str], drop: list[str]) -> list[str]:
    bad = set(drop)
    out = [f for f in all_features if f not in bad]
    if not out:
        raise ValueError("пустой набор признаков")
    return out


# ---------------------------------------------------------------------- params
GBDT = dict(
    learning_rate=0.04, num_leaves=63, min_data_in_leaf=50, feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=42,
    deterministic=True, force_row_wise=True, num_threads=16,
)
RANK = dict(GBDT, objective="rank_xendcg", metric="ndcg", eval_at=[10],
            label_gain=[0, 1, 3, 3])
BINARY = dict(GBDT, objective="binary", metric="auc")
REG_L2 = dict(GBDT, objective="regression", metric="l2")
REG_L1 = dict(GBDT, objective="regression_l1", metric="l1")
REG_TW = dict(GBDT, objective="tweedie", tweedie_variance_power=1.3, metric="l2")
MULTI = dict(GBDT, objective="multiclass", num_class=3, metric="multi_logloss",
             learning_rate=0.05, num_leaves=63)
CONTACT = dict(GBDT, objective="binary", metric="auc", learning_rate=0.03,
               num_leaves=31, min_data_in_leaf=30, feature_fraction=0.7, lambda_l2=5.0)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def eval_day(feats: pd.DataFrame, val_day: int, rounds: int = 1800) -> dict:
    tr = feats[feats["day"] < val_day].reset_index(drop=True)
    va = feats[feats["day"] == val_day].reset_index(drop=True)
    log(f"--- день {val_day}: train={len(tr):,} ({tr.search_id.nunique():,} выдач), "
        f"valid={len(va):,} ({va.search_id.nunique():,}) ---")

    sid = va["search_id"]
    res: dict[str, dict] = {}

    def record(name: str, score, iters: int = 0) -> None:
        if isinstance(score, np.ndarray):
            np.save(OUT / f"{name}_d{val_day}.npy", score.astype(np.float32))
        sc = float(ndcg_at(va, score))
        res[name] = {"ndcg": sc, "best_iter": iters}
        log(f"{name:>16}: NDCG@10 = {sc:.4f}  (iter={iters})")

    # --- оракулы по одному признаку
    record("pctr_raw", va["pctr"].to_numpy())
    record("text_ccos", va["ccos"].to_numpy())
    record("text_ccos_wqcov", (va["ccos"] + va["wqcov"]).to_numpy())

    # --- ablations XENDCG
    subsets = {
        "x_full": FEATURES,
        "x_no_pctr": minus(FEATURES, PCTR_FEATURES),
        "x_no_hist": minus(FEATURES, HIST_FEATURES_ALL),
        "x_no_item": minus(FEATURES, ITEM_FEATURES_ALL),
        "x_no_text": minus(FEATURES, TEXT_FEATURES_ALL),
    }
    for name, feats_ in subsets.items():
        m = train_generic(tr, va, RANK, features=feats_, kind="rank",
                          rounds=rounds, early_stopping=100)
        p = predict_with(m, va, feats_)
        record(name, p, int(m.best_iteration or 0))

    # --- item ablation отдельно на «тёплых» объявлениях
    if "item_seen" in va:
        warm = va["item_seen"].to_numpy() > 0
        if warm.sum() > 500:
            base = np.load(OUT / f"x_full_d{val_day}.npy")
            no_item = np.load(OUT / f"x_no_item_d{val_day}.npy")
            log(f"item_seen=True: доля {warm.mean():.3f}; "
                f"full={ndcg_at(va[warm], base[warm]):.4f} "
                f"no_item={ndcg_at(va[warm], no_item[warm]):.4f}")

    # --- альтернативные цели
    for name, params, kind in [
        ("reg_l2", REG_L2, "regression"),
        ("reg_l1", REG_L1, "regression"),
        ("reg_tweedie", REG_TW, "regression"),
        ("multiclass", MULTI, "multiclass"),
    ]:
        m = train_generic(tr, va, params, kind=kind, rounds=rounds, early_stopping=100)
        raw = m.predict(va[FEATURES])
        if kind == "multiclass":
            raw = np.asarray(raw)
            score = raw[:, 1] + 3.0 * raw[:, 2]  # E[gain]
        else:
            score = np.asarray(raw).ravel()
        record(name, score, int(m.best_iteration or 0))

    # --- двухступенчатая contact-модель
    m_click = train_generic(tr, va, BINARY, kind="binary", rounds=rounds,
                            early_stopping=100)
    p_click = predict_with(m_click, va)
    pos_tr = tr[tr["target"] > 0].reset_index(drop=True)
    contact_tr = pos_tr.copy()
    contact_tr["y3"] = (contact_tr["target"] == 3).astype(np.int8)
    # обучаем на позитивах; для early stopping используем все позитивные строки дня
    pos_va = va[va["target"] > 0].reset_index(drop=True)
    contact_va = pos_va.copy()
    contact_va["y3"] = (contact_va["target"] == 3).astype(np.int8)
    m_contact = train_generic(contact_tr, contact_va, CONTACT, kind="binary",
                              rounds=rounds, early_stopping=100)
    p_contact = predict_with(m_contact, va)
    record("click", p_click, int(m_click.best_iteration or 0))
    record("contact2stage", p_click * (1.0 + 2.0 * p_contact),
           int(m_contact.best_iteration or 0))

    # --- ансамбль baseline, чтобы сравнить на том же прогоне
    ens = rank_avg(sid, [np.load(OUT / f"x_full_d{val_day}.npy"),
                         np.load(OUT / f"click_d{val_day}.npy")], [0.7, 0.3])
    record("ens_full_click", ens)

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[4, 3])
    ap.add_argument("--rounds", type=int, default=1800)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    log("читаю кэш признаков")
    feats = pd.read_parquet(ART / "train_features.parquet")
    log(f"{len(feats):,} строк, {len(FEATURES)} признаков")
    log(f"item-блок: {ITEM_FEATURES_ALL}")
    log(f"hist-блок: {len(HIST_FEATURES_ALL)} признаков")

    rows = []
    for day in a.days:
        res = eval_day(feats, day, rounds=a.rounds)
        for name, r in res.items():
            rows.append({"day": day, "method": name, "ndcg@10": r["ndcg"],
                         "best_iter": r["best_iter"]})
        pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)

    tab = pd.DataFrame(rows)
    # среднее по дням + требование «оба дня не хуже»
    piv = tab.pivot_table(index="method", columns="day", values="ndcg@10")
    piv["mean"] = piv.mean(axis=1)
    piv = piv.sort_values("mean", ascending=False)
    print("\n=== PHASE 0 ===")
    print(piv.round(4).to_string())
    piv.to_csv(OUT / "summary.csv")
    (OUT / "summary.json").write_text(
        json.dumps(tab.to_dict("records"), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
