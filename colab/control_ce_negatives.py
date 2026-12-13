"""Быстрый локальный контроль CE-рецепта v2 на TF-IDF (без GPU).

Сравниваем два варианта негативов для fold 4:
  * uniform  — равномерные непрокликанные пары (как fallback fold 2);
  * cand     — непрокликанные top-50 кандидаты d2/d3 (рецепт v2).

Метрики: AUC на d4, средний per-query AUC, NDCG@10 на top-50 d4
(базовый base_pct vs бленд с LR-скором).

  python colab/control_ce_negatives.py --train-queries 4000 --eval-queries 3000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from rank.metrics import ndcg_at, ndcg_per_query

BUNDLE = Path("colab_bundle")
NEG_PER_QUERY = 8


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sample_negs(pos, cand, seed):
    neg = pd.concat([
        c[(c["target"] == 0) & c["qid"].isin(pos["qid"])][["qid", "tid"]]
        for c in cand
    ], ignore_index=True).drop_duplicates(["qid", "tid"])
    neg = neg.sample(frac=1.0, random_state=seed)
    neg["_c"] = neg.groupby("qid", sort=False).cumcount()
    return neg[neg["_c"] < NEG_PER_QUERY][["qid", "tid"]]


def build_train(pos, neg, qtext, ttext):
    qid = np.concatenate([pos["qid"].to_numpy(np.int64), neg["qid"].to_numpy(np.int64)])
    tid = np.concatenate([pos["tid"].to_numpy(np.int64), neg["tid"].to_numpy(np.int64)])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    docs = [qtext[int(a)] + " || " + ttext[int(b)] for a, b in zip(qid, tid)]
    return docs, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-queries", type=int, default=4000)
    ap.add_argument("--eval-queries", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    q = pd.read_parquet(BUNDLE / "queries.parquet")
    t = pd.read_parquet(BUNDLE / "titles.parquet")
    train = pd.read_parquet(BUNDLE / "train_pairs.parquet",
                            columns=["qid", "tid", "day", "target"])
    qtext = dict(zip(q["qid"].to_numpy(), q["query"]))
    ttext = dict(zip(t["tid"].to_numpy(), t["title"]))
    log(f"queries={len(q):,} titles={len(t):,} train={len(train):,}")

    pos_all = train[(train["day"] < 4) & (train["target"] > 0)]
    pos_all = pos_all.sort_values("target", ascending=False).drop_duplicates(["qid", "tid"])
    rng = np.random.default_rng(a.seed)
    tr_q = rng.choice(pos_all["qid"].unique(), size=min(a.train_queries, pos_all["qid"].nunique()),
                      replace=False)
    pos = pos_all[pos_all["qid"].isin(tr_q)][["qid", "tid"]]
    log(f"train queries={len(tr_q):,} positives={len(pos):,}")

    cand = [pd.read_parquet(BUNDLE / "candidates" / f"cand_d{d}.parquet",
                            columns=["qid", "tid", "target"]) for d in (2, 3)]
    variants = {}
    neg_c = sample_negs(pos, cand, a.seed)
    variants["cand"] = neg_c
    uni = train[(train["day"] < 4) & (train["target"] == 0) & train["qid"].isin(pos["qid"])]
    uni = uni[["qid", "tid"]].drop_duplicates().sample(frac=1.0, random_state=a.seed + 1)
    uni["_c"] = uni.groupby("qid", sort=False).cumcount()
    variants["uniform"] = uni[uni["_c"] < NEG_PER_QUERY][["qid", "tid"]]
    for k, v in variants.items():
        log(f"variant {k}: negatives={len(v):,} neg/q={len(v) / len(tr_q):.2f}")

    d4 = pd.read_parquet(BUNDLE / "candidates" / "cand_d4.parquet",
                         columns=["search_id", "item_id", "qid", "tid", "base_pct",
                                  "target", "rank"])
    ev_q = rng.choice(d4["qid"].unique(), size=min(a.eval_queries, d4["qid"].nunique()),
                      replace=False)
    ev = d4[d4["qid"].isin(ev_q)].reset_index(drop=True)
    log(f"eval queries={len(ev_q):,} rows={len(ev):,} positives={int((ev['target'] > 0).sum()):,}")
    y = (ev["target"].to_numpy() > 0).astype(int)
    base_pct = ev["base_pct"].to_numpy()
    nd0 = ndcg_at(ev[["search_id", "item_id", "target"]], base_pct)
    log(f"base (top-50 subset) ndcg@10={nd0:.4f}")

    eval_docs = [qtext[int(x)] + " || " + ttext[int(y_)] for x, y_ in zip(ev["qid"], ev["tid"])]

    results = []
    for name, neg in variants.items():
        docs, yy = build_train(pos, neg, qtext, ttext)
        log(f"{name}: fit tfidf on {len(docs):,} docs")
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                              max_features=400_000, sublinear_tf=True, dtype=np.float32)
        X = vec.fit_transform(docs)
        log(f"{name}: lr on {X.shape}")
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear")
        clf.fit(X, yy)
        s = clf.decision_function(vec.transform(eval_docs))
        auc = roc_auc_score(y, s)
        pq_auc = pd.DataFrame({"q": ev["search_id"].to_numpy(), "y": y, "s": s}) \
            .groupby("q").apply(lambda g: roc_auc_score(g["y"], g["s"])
                                if g["y"].nunique() > 1 else np.nan,
                                include_groups=False).mean()
        band = {}
        for lo, hi in ((1, 10), (11, 20), (21, 50)):
            m = (ev["rank"] >= lo) & (ev["rank"] <= hi)
            band[f"auc_r{lo}_{hi}"] = (roc_auc_score(y[m.to_numpy()], s[m.to_numpy()])
                                       if y[m.to_numpy()].min() != y[m.to_numpy()].max() else np.nan)
        pct = pd.Series(s).groupby(ev["search_id"].to_numpy()).rank(pct=True).to_numpy()
        for alpha in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
            sc = (1 - alpha) * base_pct + alpha * pct
            nd = ndcg_at(ev[["search_id", "item_id", "target"]], sc)
            results.append({"variant": name, "auc": auc, "pq_auc": pq_auc,
                            "alpha": alpha, "nd": nd, "delta": nd - nd0,
                            "mask": "all", **band})
            log(f"{name} a={alpha:.2f}: ndcg={nd:.4f} delta={nd - nd0:+.4f}")
        # переранжируем только top-K, снаружи оставляем base_pct как есть
        for K in (10, 20, 30):
            inside = (ev["rank"] <= K).to_numpy()
            ce_m = np.where(inside, pct, base_pct)
            for alpha in (0.1, 0.2, 0.3):
                sc = (1 - alpha) * base_pct + alpha * ce_m
                nd = ndcg_at(ev[["search_id", "item_id", "target"]], sc)
                results.append({"variant": name, "auc": auc, "pq_auc": pq_auc,
                                "alpha": alpha, "nd": nd, "delta": nd - nd0,
                                "mask": f"top{K}", **band})
                log(f"{name} top{K} a={alpha:.2f}: delta={nd - nd0:+.4f}")
        del X

    res = pd.DataFrame(results)
    print("\n=== AUC ===")
    print(res.groupby("variant")[["auc", "pq_auc", "auc_r1_10", "auc_r11_20",
                                  "auc_r21_50"]].first().round(4).to_string())
    print("\n=== NDCG delta: all candidates ===")
    print(res[res["mask"] == "all"].pivot_table(index="alpha", columns="variant",
                                               values="delta").round(4).to_string())
    print("\n=== NDCG delta: rerank only top-K ===")
    print(res[res["mask"] != "all"].pivot_table(index=["mask", "alpha"],
                                               columns="variant",
                                               values="delta").round(4).to_string())
    print(f"\nbase top-50-subset ndcg@10 = {nd0:.4f}")


if __name__ == "__main__":
    main()
