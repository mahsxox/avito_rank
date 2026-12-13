"""Диагностика после валидации: важность признаков и худшие выдачи."""
import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from rank.metrics import ndcg_per_query
from rank.models import ENSEMBLE, rank_avg


def main(art: str = "artifacts") -> None:
    path = os.path.join(art, "val_predictions.npz")
    if not os.path.exists(path):
        raise SystemExit(f"нет {path}: сначала запустите python run.py val")
    z = np.load(path, allow_pickle=True)
    val = pd.DataFrame({"search_id": z["search_id"], "item_id": z["item_id"],
                        "target": z["target"]})
    meta_path = os.path.join(art, "meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    weights = meta.get("weights")
    score = rank_avg(val["search_id"], [z[n] for n in ENSEMBLE], weights)
    per_q = ndcg_per_query(val, score)
    print(f"выдач с действием: {len(per_q):,}; NDCG@10 = {per_q.mean():.4f}")
    print("распределение NDCG@10 по выдачам:")
    print(per_q.describe(percentiles=[.1, .25, .5, .75, .9]).round(4).to_string())

    stats = val.groupby("search_id").agg(
        n=("target", "size"), pos=("target", lambda s: (s > 0).sum()),
        target_sum=("target", "sum"))
    worst = per_q.sort_values().head(15).to_frame("ndcg").join(stats)
    print("\nхудшие выдачи:")
    print(worst.round(4).to_string())

    print("\nважность признаков (gain), топ-25:")
    for name in ENSEMBLE:
        p = os.path.join(art, "models", f"val_{name}.pkl")
        if not os.path.exists(p):
            continue
        with open(p, "rb") as f:
            model = pickle.load(f)
        imp = pd.Series(model.feature_importance("gain"), index=model.feature_name())
        print(f"\n{name}:")
        print(imp.sort_values(ascending=False).head(25).round(0).to_string())


if __name__ == "__main__":
    main()
