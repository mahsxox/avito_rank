"""Собрать кандидат «two_seeds + CatBoost YetiRank w=0.2» на полном train.

Переиспользуем финальные xendcg/xendcg2 (те же, что в текущем сабмите),
дообучаем CatBoost на всех днях и блендим перцентили 0.4/0.4/0.2.
НЕ трогаем submission-top10.txt.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from rank import data
from rank.features import FEATURES
from rank.models import predict, rank_avg

ART = Path("artifacts")
OUT = ART / "phase9"
DATA = "data"
CAT_ITERS = 500


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rank_pool(df: pd.DataFrame) -> pd.DataFrame:
    work = df[["search_id", "target"] + FEATURES].copy()
    work["_row"] = np.arange(len(work))
    pos = (df.groupby("search_id", sort=False)["target"].transform("max") > 0).to_numpy()
    return work[pos].sort_values("search_id", kind="mergesort").reset_index(drop=True)


def main() -> None:
    tr = pd.read_parquet(ART / "train_features.parquet")
    te = pd.read_parquet(ART / "test_features.parquet")
    log(f"train={len(tr):,} test={len(te):,}")

    # 1) предсказания текущих финальных моделей
    test_preds = {}
    for name in ("xendcg", "xendcg2"):
        path = ART / "models" / f"final_{name}.pkl"
        with open(path, "rb") as f:
            model = pickle.load(f)
        t0 = time.time()
        p = predict(model, te).astype(np.float32)
        np.save(OUT / f"test_{name}.npy", p)
        test_preds[name] = p
        log(f"{name}: предсказан за {time.time() - t0:.0f} c")

    # 2) CatBoost на полном train
    cat_path = OUT / "test_cat.npy"
    if cat_path.exists():
        cat = np.load(cat_path)
    else:
        dtr = rank_pool(tr)
        log(f"cat: train={len(dtr):,} queries={dtr.search_id.nunique():,}, "
            f"iters={CAT_ITERS}")
        ptr = Pool(dtr[FEATURES], label=dtr["target"], group_id=dtr["search_id"])
        model = CatBoostRanker(
            loss_function="YetiRank", iterations=CAT_ITERS, depth=6,
            learning_rate=0.05, l2_leaf_reg=10.0, random_seed=42,
            verbose=100, thread_count=16,
        )
        t0 = time.time()
        model.fit(ptr)
        log(f"cat: обучен за {time.time() - t0:.0f} c, предсказываю test")
        cat = model.predict(te[FEATURES]).astype(np.float32)
        np.save(cat_path, cat)
        log("cat: сохранён")
    del tr

    # 3) бленд
    sid = te["search_id"]
    x, x2 = test_preds["xendcg"], test_preds["xendcg2"]
    base = rank_avg(sid, [x, x2], [0.5, 0.5])
    score = rank_avg(sid, [x, x2, cat], [0.4, 0.4, 0.2])
    if not np.isfinite(score).all():
        raise ValueError("score содержит NaN/inf")
    log(f"бленд готов; корреляция pct-скоров с текущим: "
        f"{np.corrcoef(base, score)[0, 1]:.5f}")

    sub = te[["search_id", "item_id"]].copy()
    sub["score"] = score
    sample = data.load_sample(DATA)
    data.check_keys(te, sample)
    out_df = sample[["search_id", "item_id"]].merge(
        sub, on=["search_id", "item_id"], how="left", validate="one_to_one", sort=False)
    if out_df["score"].isna().any():
        raise ValueError("не всем парам достался score")
    out_path = Path("submissions/submission_boost.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, lineterminator="\n")
    log(f"сохранено {out_path}: {len(out_df):,} строк")

    # 4) упаковка в отдельный файл
    packed = Path("submissions/submission_boost-top10.txt")
    packed.unlink(missing_ok=True)
    cmd = ["python", str(Path(DATA) / "pack_submission.py"), str(out_path),
           "--candidates", str(Path(DATA) / "test.csv.gz"), "--output", str(packed)]
    subprocess.run(cmd, check=True)
    raw = packed.read_bytes().replace(b"\r\n", b"\n")
    packed.write_bytes(raw)
    log(f"упаковано {packed}: {len(raw):,} байт")


if __name__ == "__main__":
    main()
