"""Phase 17: hard negatives for the bi-encoder (MNR triplets).

Три варианта отбора негатива для каждого позитива (search_id, item_id):

  * ``cosmax``  — самый близкий по ccos негатив из той же выдачи;
  * ``guard00`` — самый близкий негатив с ``ccos_neg <= ccos_pos``;
  * ``guard03`` — то же с запасом 0.03 (``ccos_neg <= ccos_pos - 0.03``).

Зачем guard: в v1 (CE и bi-encoder) негативы, отобранные по max ccos,
оказались семантически ближе к запросу, чем реальные клики (ccos 0.63 vs
0.48), и модель выучила «похоже → не клик» (AUC 0.47). Поэтому max-ccos
оставлен только как контрольный вариант, а рабочие — guard.

Дополнительно из негативов исключаются пары (qid, tid), которые являются
позитивом для этого же запроса где-либо внутри fold-а (ложные негативы).

Один триплет на уникальную пару (qid, tid_pos): из всех выдач с этим
запросом и позитивом берём самый трудный допустимый негатив.

Fold-ы:
  * fold=3 — дни < 3 (честное обучение для гейта на d3);
  * fold=9 — весь train (финальный энкодер для test).

Выход: colab_bundle/hard_negs_mnr.parquet
  variant, fold, qid, tid_pos, tid_neg, day, ccos_pos, ccos_neg
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


KEYS = ["qid", "tid_pos"]


def pick_best(df: pd.DataFrame) -> pd.DataFrame:
    """Самый трудный негатив на (qid, tid_pos); tie-break детерминированный."""
    return (df.sort_values(KEYS + ["ccos_neg", "tid_neg"],
                           ascending=[True, True, False, True], kind="mergesort")
              .drop_duplicates(KEYS))


def build_fold(df: pd.DataFrame, fold: int, margins: list[float]) -> pd.DataFrame:
    src = df if fold == 9 else df[df["day"] < fold]
    pos = (src[src["target"] > 0][["search_id", "day", "qid", "tid", "ccos"]]
           .rename(columns={"tid": "tid_pos", "ccos": "ccos_pos"}))
    neg = (src[src["target"] == 0][["search_id", "tid", "ccos"]]
           .rename(columns={"tid": "tid_neg", "ccos": "ccos_neg"}))
    log(f"fold {fold}: src={len(src):,} pos_rows={len(pos):,} neg_rows={len(neg):,}")

    # отрицательные кандидаты этой же выдачи; qid берём из позитива
    m = pos.merge(neg, on="search_id", how="inner")
    m = m[m["tid_pos"] != m["tid_neg"]]
    log(f"fold {fold}: positive x negative pairs={len(m):,}")

    # ложные негативы: tid_neg — позитив этого же qid где-либо в src
    known = (src[src["target"] > 0][["qid", "tid"]].drop_duplicates()
             .rename(columns={"tid": "tid_chk"}))
    known["is_pos"] = True
    m = m.merge(known, left_on=["qid", "tid_neg"],
                right_on=["qid", "tid_chk"], how="left")
    n_false = int(m["is_pos"].notna().sum())
    m = m[m["is_pos"].isna()].drop(columns=["tid_chk", "is_pos"])
    log(f"fold {fold}: dropped false negatives={n_false:,} "
        f"({100 * n_false / max(n_false + len(m), 1):.1f}%), left={len(m):,}")

    out = []
    # контроль: max ccos (рецепт v1, который инвертировал модель)
    a = pick_best(m).copy()
    a["variant"] = "cosmax"
    out.append(a)
    log(f"fold {fold}: cosmax triplets={len(a):,} "
        f"gap p50={(a['ccos_pos'] - a['ccos_neg']).median():+.3f} "
        f"gap>0={100 * ((a['ccos_pos'] - a['ccos_neg']) > 0).mean():.1f}%")

    # рабочие варианты: max ccos при условии, что негатив не ближе позитива
    for margin in margins:
        g = m[m["ccos_neg"] <= m["ccos_pos"] - margin]
        b = pick_best(g).copy()
        b["variant"] = f"guard{int(round(margin * 100)):02d}"
        out.append(b)
        log(f"fold {fold}: {b['variant'].iloc[0]} triplets={len(b):,} "
            f"gap p50={(b['ccos_pos'] - b['ccos_neg']).median():+.3f} "
            f"gap>0={100 * ((b['ccos_pos'] - b['ccos_neg']) > 0).mean():.1f}%")

    res = pd.concat(out, ignore_index=True)
    res["fold"] = np.int8(fold)
    res = res[["variant", "fold", "qid", "tid_pos", "tid_neg", "day",
               "ccos_pos", "ccos_neg"]].copy()
    res["qid"] = res["qid"].astype(np.int32)
    res["tid_pos"] = res["tid_pos"].astype(np.int32)
    res["tid_neg"] = res["tid_neg"].astype(np.int32)
    res["day"] = res["day"].astype(np.int8)
    res["ccos_pos"] = res["ccos_pos"].astype(np.float32)
    res["ccos_neg"] = res["ccos_neg"].astype(np.float32)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="colab_bundle/train_pairs.parquet")
    ap.add_argument("--out", default="colab_bundle/hard_negs_mnr.parquet")
    ap.add_argument("--folds", default="3,9")
    ap.add_argument("--margin", default="0.0,0.03",
                    help="guard: ccos_neg <= ccos_pos - margin (список через запятую)")
    a = ap.parse_args()

    cols = ["search_id", "day", "qid", "tid", "target", "ccos"]
    df = pd.read_parquet(a.pairs, columns=cols)
    log(f"train pairs: {len(df):,}")
    folds = [int(x) for x in a.folds.split(",")]
    margins = [float(x) for x in a.margin.split(",")]
    parts = [build_fold(df, f, margins) for f in folds]
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["variant", "fold", "qid", "tid_pos"],
                          kind="mergesort").reset_index(drop=True)

    # sanity
    assert not out.duplicated(["variant", "fold", "qid", "tid_pos"]).any()
    assert (out["tid_pos"] != out["tid_neg"]).all()

    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(p, index=False)
    log(f"saved {p}: {len(out):,} rows, {p.stat().st_size / 1e6:.2f} MB")
    print(out.groupby(["variant", "fold"]).agg(
        rows=("qid", "size"), qids=("qid", "nunique"),
        pos=("tid_pos", "nunique"), neg=("tid_neg", "nunique")).to_string())


if __name__ == "__main__":
    main()
