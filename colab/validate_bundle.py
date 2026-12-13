"""Проверки bundle перед загрузкой в Colab.

  python colab/validate_bundle.py --bundle colab_bundle
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="colab_bundle")
    ap.add_argument("--topk", type=int, default=None)
    a = ap.parse_args()
    b = Path(a.bundle)
    manifest = json.loads((b / "manifest.json").read_text(encoding="utf-8"))
    errs = []

    def check(cond, msg):
        if not cond:
            errs.append(msg)

    for rel, meta in manifest["files"].items():
        p = b / rel
        check(p.exists(), f"нет файла {rel}")
        if p.exists():
            check(p.stat().st_size == meta["bytes"], f"размер {rel} не совпал")
            check(sha256(p) == meta["sha256"], f"sha256 {rel} не совпал")
            check(pq.ParquetFile(p).metadata.num_rows == meta["rows"], f"строки {rel} не совпали")

    q = pd.read_parquet(b / "queries.parquet")
    t = pd.read_parquet(b / "titles.parquet")
    tr = pd.read_parquet(b / "train_pairs.parquet")
    te = pd.read_parquet(b / "test_pairs.parquet")
    check(len(q) == manifest["n_queries"], "queries: неверное число строк")
    check(len(t) == manifest["n_titles"], "titles: неверное число строк")
    check(len(tr) == manifest["n_train"], "train_pairs: неверное число строк")
    check(len(te) == manifest["n_test"], "test_pairs: неверное число строк")
    check(q["qid"].is_unique and (q["qid"].to_numpy() == np.arange(len(q))).all(), "queries: qid не 0..n-1")
    check(t["tid"].is_unique and (t["tid"].to_numpy() == np.arange(len(t))).all(), "titles: tid не 0..n-1")
    check(tr["qid"].between(0, len(q) - 1).all(), "train qid вне диапазона")
    check(tr["tid"].between(0, len(t) - 1).all(), "train tid вне диапазона")
    check(te["qid"].between(0, len(q) - 1).all(), "test qid вне диапазона")
    check(te["tid"].between(0, len(t) - 1).all(), "test tid вне диапазона")
    check(tr["target"].isin([0, 1, 3]).all(), "train target вне {0,1,3}")
    check((tr["target"] > 0).sum() > 0, "train без позитивов")

    topk = a.topk or manifest["topk"]
    for name in ("cand_d2", "cand_d3", "cand_d4", "cand_test"):
        p = b / "candidates" / f"{name}.parquet"
        c = pd.read_parquet(p)
        check(c.groupby("search_id").size().max() <= topk, f"{name}: больше topk")
        check(c["base_pct"].between(0, 1).all(), f"{name}: base_pct вне [0,1]")
        check(c["rank"].min() == 1, f"{name}: rank не с 1")
        if name != "cand_test":
            check("target" in c.columns, f"{name}: нет target")
            check(set(c["target"].unique()) <= {0, 1, 3}, f"{name}: target вне {{0,1,3}}")
        # все ли выдачи представлены
        n_search = tr[tr.day == int(name[-1])]["search_id"].nunique() if name != "cand_test" else te["search_id"].nunique()
        check(c["search_id"].nunique() == n_search, f"{name}: не все search_id")

    hn = pd.read_parquet(b / "hard_negatives.parquet")
    for fold, g in hn.groupby("fold"):
        limit = 4 if fold == 9 else fold - 1
        check(g["day"].max() <= limit, f"hard_negatives fold={fold}: есть день позже {limit}")
        check(g["tid"].between(0, len(t) - 1).all(), f"hn fold={fold}: tid вне диапазона")
        check(not g.duplicated(["fold", "qid", "tid"]).any(), f"hn fold={fold}: дубли")

    if errs:
        print("ОШИБКИ:")
        for e in errs:
            print(" -", e)
        raise SystemExit(1)
    print("OK: bundle корректен")
    print(f"  train={len(tr):,} test={len(te):,} queries={len(q):,} titles={len(t):,}")
    print(f"  hard_negatives={len(hn):,}; folds={sorted(hn['fold'].unique().tolist())}")
    for name in ("cand_d2", "cand_d3", "cand_d4", "cand_test"):
        n = pq.ParquetFile(b / "candidates" / f"{name}.parquet").metadata.num_rows
        print(f"  {name}: {n:,}")


if __name__ == "__main__":
    main()
