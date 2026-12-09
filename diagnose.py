"""Диагностика после валидации: важность признаков и худшие выдачи."""
import os
import pickle

import numpy as np
import pandas as pd

from rank.metrics import ndcg_per_query
from rank.models import ENSEMBLE


def main(art: str = "artifacts") -> None:
    path = os.path.join(art, "val_predictions.npz")
    if not os.path.exists(path):
        raise SystemExit(f"нет {path}: сначала запустите python run.py val")
    z = np.load(path, allow_pickle=True)
    val = pd.DataFrame({"search_id": z["search_id"], "item_id": z["item_id"],
                        "target": z["target"]})
    score = np.mean([pd.Series(z[n]).groupby(val["search_id"]).rank(pct=True).to_numpy()
                     for n in ENSEMBLE], axis=0)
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
