"""Имена и merge семантических признаков, посчитанных в Colab."""
from __future__ import annotations

import numpy as np
import pandas as pd

SEM_FEATURES = [
    "sem_qt_cos",
    "sem_qt_cos_pct",
    "sem_qt_cos_z",
    "sem_qt_cos_maxdiff",
    "sem_head_score",
    "sem_head_pct",
    "sem_head_z",
    "sem_has_pool",
    "knn_item_cos_max",
    "knn_item_cos_top5",
    "knn_item_tgt_w",
    "knn_item_tgt_top1",
    "knn_item_pctr_w",
    "knn_item_log_n_w",
    "knn_item_recency_w",
    "knn_pair_cos_max",
    "knn_pair_cos_top5",
    "knn_pair_gain_w",
    "knn_pair_gain_top1",
    "knn_pair_log_n_w",
    "knn_pair_recency_w",
    "knn_pair_n_near",
]


def merge_semantic(base: pd.DataFrame, sem: pd.DataFrame,
                   keys: list[str] | None = None) -> pd.DataFrame:
    """Присоединить sem-признаки и проверить, что все строки base получили значения.

    base: search_id, item_id, day (train) или search_id, item_id (test).
    sem: те же ключи + SEM_FEATURES.

    Если порядок строк совпадает (как после обновлённого Colab-ноутбука),
    колонки присоединяются напрямую, без дорогого merge по строковым ключам.
    """
    keys = keys or [c for c in ("search_id", "item_id", "day") if c in base.columns]
    missing = [c for c in keys if c not in sem.columns]
    if missing:
        raise ValueError(f"в sem нет ключей: {missing}")
    if len(sem) != len(base):
        raise ValueError(f"sem ({len(sem)}) и base ({len(base)}) разной длины")
    cols = [c for c in SEM_FEATURES if c in sem.columns]
    if len(cols) == 0:
        raise ValueError("в sem нет ни одного SEM_FEATURE")
    existing = [c for c in cols if c in base.columns]
    if existing:
        base = base.drop(columns=existing)

    aligned = True
    for c in keys:
        a = base[c].astype(str).to_numpy()
        b = sem[c].astype(str).to_numpy()
        if not np.array_equal(a, b):
            aligned = False
            break
    if aligned:
        out = base
        for c in cols:
            out[c] = sem[c].to_numpy(np.float32)
    else:
        if sem.duplicated(keys).any():
            raise ValueError("в sem есть дубли по ключам")
        out = base.merge(sem[keys + cols], on=keys, how="left",
                         validate="one_to_one", sort=False)
        if len(out) != len(base):
            raise ValueError("merge изменил число строк")
    n_missing = out[cols].isna().all(axis=1).sum() if len(out) else 0
    if n_missing:
        raise ValueError(f"{n_missing} строк base остались без sem-признаков")
    for c in cols:
        out[c] = out[c].astype(np.float32)
    return out
