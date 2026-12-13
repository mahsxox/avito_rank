"""
Собрать компактный bundle для Google Colab.

Bundle содержит только то, что нужно нейросетевым этапам:
  * словари уникальных текстов (query/title);
  * пары train/test с qid/tid и item_key;
  * hard negatives, отдельно для каждого fold (день < d);
  * top-K кандидатов из текущей OOF-модели для d2/d3/d4 и из submission для test.

Запуск:
  python colab/prepare_bundle.py --data data --art artifacts --out colab_bundle --topk 50

Важно: порядок строк train/test сохраняется как в исходных csv. Это позволяет
сверить bundle с artifacts/phase5/*.npy и artifacts/phase7/keys_d*.npz.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["search_id", "item_id"]
TEXT_COLS = ["query", "title"]
SPACE_RE = re.compile(r"\s+")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def normalize(s: str) -> str:
    s = str(s).lower().replace("ё", "е")
    return SPACE_RE.sub(" ", s).strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rank_avg(search_id: pd.Series, scores: list[np.ndarray],
             weights: list[float] | None = None) -> np.ndarray:
    if weights is None:
        weights = [1.0] * len(scores)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    out = np.zeros(len(scores[0]), dtype=np.float64)
    for sc, wi in zip(scores, w):
        out += wi * pd.Series(sc).groupby(np.asarray(search_id)).rank(pct=True).to_numpy()
    return out


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log(f"  {path.name}: {len(df):,} строк, {path.stat().st_size / 1e6:.1f} МБ")


def make_candidates(df: pd.DataFrame, scores: np.ndarray, topk: int,
                    with_target: bool) -> pd.DataFrame:
    """top-K внутри search_id; tie-break как в метрике: item_id по возрастанию."""
    d = pd.DataFrame({
        "search_id": df["search_id"].to_numpy(),
        "item_id": df["item_id"].to_numpy(),
        "item_key": df["item_key"].to_numpy(),
        "qid": df["qid"].to_numpy(),
        "tid": df["tid"].to_numpy(),
        "base_score": np.asarray(scores, dtype=np.float64),
    })
    if with_target:
        d["target"] = df["target"].to_numpy()
    d["base_pct"] = d.groupby("search_id", sort=False)["base_score"].rank(pct=True)
    d = d.sort_values(["search_id", "base_score", "item_id"],
                      ascending=[True, False, True], kind="mergesort")
    d["rank"] = d.groupby("search_id", sort=False).cumcount() + 1
    d = d[d["rank"] <= topk].reset_index(drop=True)
    cols = ["search_id", "item_id", "item_key", "qid", "tid", "rank",
            "base_score", "base_pct"]
    if with_target:
        cols.append("target")
    return d[cols]


def hard_negatives(train: pd.DataFrame, topk_hard: int = 5) -> pd.DataFrame:
    """Для каждого fold брать негативы только из дней < fold.

    fold=2/3/4 — для валидации, fold=9 — весь train (для test-модели).
    Негативы сортируются по смеси внутризапросных перцентилей pctr и ccos.
    На запрос берём topk_hard сложных и 1 случайный негатив; позитивные tid
    этого запроса исключаются (иначе заголовок-дубль считается негативом).
    """
    rows = []
    for fold in (2, 3, 4, 9):
        src = train if fold == 9 else train[train["day"] < fold]
        pos = src[src["target"] > 0]
        neg = src[src["target"] == 0]
        if pos.empty or neg.empty:
            continue
        pos_q = set(pos["qid"].unique())
        neg = neg[neg["qid"].isin(pos_q)].copy()
        if neg.empty:
            continue
        pos_tids = pos.groupby("qid", sort=False)["tid"].agg(set).to_dict()
        neg = neg[[not (t in pos_tids.get(q, set())) for q, t in zip(neg["qid"], neg["tid"])]]
        if neg.empty:
            continue
        neg["pctr_pct"] = neg.groupby("qid", sort=False)["pctr"].rank(pct=True)
        neg["ccos_pct"] = neg.groupby("qid", sort=False)["ccos"].rank(pct=True)
        neg["neg_score"] = 0.5 * neg["pctr_pct"].fillna(0.0) + 0.5 * neg["ccos_pct"].fillna(0.0)
        neg = neg.sort_values(["qid", "neg_score"], ascending=[True, False], kind="mergesort")
        hard = neg.groupby("qid", sort=False).head(topk_hard).copy()
        hard["kind"] = 0
        hard["weight"] = 1.0
        rest = neg[~neg.index.isin(hard.index)]
        if rest.empty:
            random_neg = rest.copy()
        else:
            random_neg = rest.groupby("qid", sort=False).sample(
                n=1, random_state=fold).reset_index(drop=True)
        random_neg["kind"] = 1
        random_neg["weight"] = 1.0
        for part in (hard, random_neg):
            if part.empty:
                continue
            part = part[["qid", "tid", "day", "kind", "weight"]].drop_duplicates(["qid", "tid"])
            merged = pos[["qid"]].drop_duplicates().merge(part, on="qid", how="inner")
            merged = merged.sample(frac=1.0, random_state=fold).reset_index(drop=True)
            merged["fold"] = fold
            rows.append(merged)
    if not rows:
        return pd.DataFrame(columns=["fold", "qid", "tid", "day", "kind", "weight"])
    out = pd.concat(rows, ignore_index=True)
    return out.drop_duplicates(["fold", "qid", "tid"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--out", default="colab_bundle")
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--submission", default=None, help="путь к submission.csv (по умолчанию в корне проекта)")
    ap.add_argument("--no-hard-negatives", action="store_true")
    a = ap.parse_args()

    data_dir = Path(a.data)
    art = Path(a.art)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    (out / "code").mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    for name in ("semantic_lib.py", "ndcg.py"):
        if (here / name).exists():
            shutil.copy2(here / name, out / "code" / name)

    log("читаю train/test (только нужные колонки)")
    tr = pd.read_csv(
        data_dir / "train.csv.gz",
        usecols=["search_id", "item_id", "day", "query", "title", "target", "pctr"],
        dtype={"search_id": "string", "item_id": "string"},
        na_values=[""],
    )
    te = pd.read_csv(
        data_dir / "test.csv.gz",
        usecols=["search_id", "item_id", "day", "query", "title", "pctr"],
        dtype={"search_id": "string", "item_id": "string"},
        na_values=[""],
    )
    for df in (tr, te):
        for c in TEXT_COLS:
            df[c] = df[c].fillna("").astype(str).map(normalize)
    log(f"train={len(tr):,} test={len(te):,}")

    log("строю словари текстов и item_key")
    q_codes, q_texts = pd.factorize(pd.concat([tr["query"], te["query"]], ignore_index=True),
                                    sort=False)
    t_codes, t_texts = pd.factorize(pd.concat([tr["title"], te["title"]], ignore_index=True),
                                    sort=False)
    i_codes, i_texts = pd.factorize(pd.concat([tr["item_id"], te["item_id"]], ignore_index=True),
                                    sort=False)
    ntr = len(tr)
    tr["qid"] = q_codes[:ntr].astype(np.int32)
    te["qid"] = q_codes[ntr:].astype(np.int32)
    tr["tid"] = t_codes[:ntr].astype(np.int32)
    te["tid"] = t_codes[ntr:].astype(np.int32)
    tr["item_key"] = i_codes[:ntr].astype(np.int64)
    te["item_key"] = i_codes[ntr:].astype(np.int64)
    pd.DataFrame({"qid": np.arange(len(q_texts), dtype=np.int32),
                  "query": q_texts}).to_parquet(out / "queries.parquet", index=False)
    pd.DataFrame({"tid": np.arange(len(t_texts), dtype=np.int32),
                  "title": t_texts}).to_parquet(out / "titles.parquet", index=False)
    log(f"queries={len(q_texts):,} titles={len(t_texts):,} items={len(i_texts):,}")

    log("добавляю ccos из v1-кэша (проверяю порядок строк)")
    v1 = pd.read_parquet(art / "train_features.parquet", columns=["search_id", "item_id", "day", "ccos"])
    if not (v1["search_id"].astype(str).to_numpy() == tr["search_id"].astype(str).to_numpy()).all():
        raise ValueError("v1-кэш не совпадает с train по search_id/порядку")
    if not (v1["item_id"].astype(str).to_numpy() == tr["item_id"].astype(str).to_numpy()).all():
        raise ValueError("v1-кэш не совпадает с train по item_id/порядку")
    tr["ccos"] = v1["ccos"].to_numpy(dtype=np.float32)

    train_cols = ["search_id", "item_id", "item_key", "day", "qid", "tid",
                  "target", "pctr", "ccos"]
    test_cols = ["search_id", "item_id", "item_key", "day", "qid", "tid", "pctr"]
    write_parquet(tr[train_cols], out / "train_pairs.parquet")
    write_parquet(te[test_cols], out / "test_pairs.parquet")

    if not a.no_hard_negatives:
        log("собираю hard negatives по folds")
        hn = hard_negatives(tr)
        write_parquet(hn, out / "hard_negatives.parquet")

    log("строю кандидатов d2/d3/d4 из phase5 OOF")
    for d in (2, 3, 4):
        day = tr[tr["day"] == d].reset_index(drop=True)
        p1 = np.load(art / "phase5" / f"xendcg_d{d}.npy")
        p2 = np.load(art / "phase5" / f"xendcg2_d{d}.npy")
        if len(day) != len(p1) or len(day) != len(p2):
            raise ValueError(f"день {d}: длина phase5 не совпадает с train ({len(day)} vs {len(p1)}/{len(p2)})")
        score = rank_avg(day["search_id"], [p1, p2], [0.5, 0.5])
        cand = make_candidates(day, score, a.topk, with_target=True)
        write_parquet(cand, out / "candidates" / f"cand_d{d}.parquet")

    log("строю кандидатов test из submission.csv")
    sub_path = Path(a.submission) if a.submission else (data_dir.parent / "submission.csv")
    if not sub_path.exists():
        sub_path = Path("submission.csv")
    sub = pd.read_csv(sub_path, dtype={"search_id": "string", "item_id": "string"})
    if not (sub["search_id"].astype(str).to_numpy() == te["search_id"].astype(str).to_numpy()).all():
        raise ValueError("submission.csv не совпадает с test по порядку search_id")
    if not (sub["item_id"].astype(str).to_numpy() == te["item_id"].astype(str).to_numpy()).all():
        raise ValueError("submission.csv не совпадает с test по порядку item_id")
    cand = make_candidates(te, sub["score"].to_numpy(), a.topk, with_target=False)
    write_parquet(cand, out / "candidates" / "cand_test.parquet")

    manifest = {
        "version": "colab-v1",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "topk": a.topk,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "n_queries": int(len(q_texts)),
        "n_titles": int(len(t_texts)),
        "n_items": int(len(i_texts)),
        "pos_by_day": {int(k): int(v) for k, v in tr[tr["target"] > 0].groupby("day").size().items()},
        "files": {},
    }
    try:
        import pyarrow.parquet as pq
    except Exception:
        pq = None
    for p in sorted(out.rglob("*.parquet")):
        rel = p.relative_to(out).as_posix()
        n = int(pq.ParquetFile(p).metadata.num_rows) if pq is not None else None
        manifest["files"][rel] = {"rows": n, "bytes": p.stat().st_size, "sha256": sha256(p)}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    log(f"готово: {out} ({sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) / 1e6:.1f} МБ)")


if __name__ == "__main__":
    main()
