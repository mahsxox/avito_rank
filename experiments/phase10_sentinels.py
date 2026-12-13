"""Phase 10f: аудит сырых значений / сентинелов в числовых колонках."""
from __future__ import annotations

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

COLS = [
    "pctr", "price", "item_age_days", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d", "category", "location_id",
]
for path, name in (("data/train.csv.gz", "train"), ("data/test.csv.gz", "test")):
    df = pd.read_csv(path, usecols=COLS)
    print(f"\n================ {name} ================")
    for c in COLS:
        s = df[c]
        vc = s.value_counts(dropna=False)
        top = vc.head(3).to_dict()
        q = s.quantile([0, .01, .5, .99, 1]).round(4).to_dict()
        neg = int((s < 0).sum())
        print(f"{c:>36}: neg={neg:<9,} nan={s.isna().sum():<9,} "
              f"min={q[0]} p1={q[0.01]} p50={q[0.5]} p99={q[0.99]} max={q[1]} | top={top}")
    del df
