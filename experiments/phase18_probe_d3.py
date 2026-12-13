"""Phase 18: локальный зонд перед тратой Colab на CE v2.

Что измеряем:

1. **Потолок переранжирования d3.** Сколько выдач вообще можно спасти
   (позитив есть в top-50, но base_score не завёл его в top-10), и какой
   NDCG@10 достижим, если идеально выбирать один позитив.
2. **Есть ли сигнал в парных текстовых взаимодействиях сверх текущих
   текст-признаков.** Учим линейную модель на конъюнкциях
   «токен запроса × наличие в заголовке» (дни < 3) — дешёвый суррогат
   cross-encoder'а, который видит пару целиком. Смотрим AUC и прирост
   NDCG@10 при смешивании с base_score на cand_d3.

Если суррогат не даёт ничего сверх ccos, это не доказывает бесполезность
CE (он ловит семантику, а не лексику), но если даёт — у CE тем более есть
запас. Диагностика потолка ограничивает ожидания сверху.

Запуск: python experiments/phase18_probe_d3.py
"""
from __future__ import annotations

import json
import re
import time
import zlib
from array import array
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score

import sys
import _bootstrap  # noqa: F401
from rank.metrics import ndcg_at, ndcg_per_query  # noqa: E402

BUNDLE = Path("colab_bundle")
COLAB = Path("artifacts/colab")
OUT = Path("artifacts/phase18")
OUT.mkdir(parents=True, exist_ok=True)

K_HASH = 1 << 20
TOK = re.compile(r"\w+")
ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


_hash_cache: dict[str, int] = {}


def thash(tok: str) -> int:
    h = _hash_cache.get(tok)
    if h is None:
        h = zlib.crc32(tok.encode("utf-8")) & (K_HASH - 1)
        _hash_cache[tok] = h
    return h


def build_conj_csr(qids: np.ndarray, tids: np.ndarray,
                   qsets: dict[int, frozenset], texts: dict[int, str]) -> csr_matrix:
    """CSR: для каждой пары — бинарные признаки совпавших токенов."""
    indptr = array("i", [0])
    indices = array("i")
    getq = qsets.__getitem__
    gett = texts.__getitem__
    findall = TOK.findall
    for qi, ti in zip(qids, tids):
        qs = getq(int(qi))
        ts = set(findall(gett(int(ti))))
        n = 0
        for tok in qs.intersection(ts):
            indices.append(thash(tok))
            n += 1
        indptr.append(indptr[-1] + n)
    data = np.ones(len(indices), dtype=np.float32)
    return csr_matrix((data, np.frombuffer(indices, dtype=np.int32),
                       np.frombuffer(indptr, dtype=np.int32)),
                      shape=(len(qids), K_HASH))


def rank_pct(s: pd.Series, by: pd.Series) -> np.ndarray:
    return s.groupby(by, sort=False).rank(pct=True).to_numpy(np.float64)


def best_alpha(cand: pd.DataFrame, base: np.ndarray, feat: np.ndarray) -> tuple[float, float]:
    nd0 = ndcg_at(cand[["search_id", "item_id", "target"]], base)
    best = (-1.0, float("nan"))
    for a in ALPHAS:
        nd = ndcg_at(cand[["search_id", "item_id", "target"]],
                     (1 - a) * base + a * feat)
        if nd - nd0 > best[0]:
            best = (nd - nd0, a)
    return float(nd0), float(best[0]), float(best[1])


def main() -> None:
    t0 = time.time()
    log("loading data")
    tr = pd.read_parquet(BUNDLE / "train_pairs.parquet",
                         columns=["search_id", "item_id", "day", "qid", "tid",
                                  "target", "ccos"])
    q = pd.read_parquet(BUNDLE / "queries.parquet")
    t = pd.read_parquet(BUNDLE / "titles.parquet")
    cand = pd.read_parquet(BUNDLE / "candidates" / "cand_d3.parquet")
    be = pd.read_parquet(COLAB / "be_cos_d3.parquet")
    log(f"train={len(tr):,} cand_d3={len(cand):,} be={len(be):,}")

    qtext = dict(zip(q["qid"].to_numpy(), q["query"]))
    ttext = dict(zip(t["tid"].to_numpy(), t["title"]))
    qsets = {int(k): frozenset(TOK.findall(v.lower())) for k, v in qtext.items()}
    log(f"queries with token sets: {len(qsets):,}")

    # --- 1. суррогат cross-encoder'а: конъюнкции токенов
    trs = tr[tr["day"] < 3].reset_index(drop=True)
    log(f"building conj CSR train: {len(trs):,} rows")
    Xtr = build_conj_csr(trs["qid"].to_numpy(), trs["tid"].to_numpy(), qsets, ttext)
    ytr = (trs["target"].to_numpy() > 0).astype(np.int8)
    log(f"CSR train: {Xtr.shape}, nnz={Xtr.nnz:,}, "
        f"pos={int(ytr.sum()):,} ({100 * ytr.mean():.2f}%)")
    clf = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=5, tol=None,
                        random_state=0)
    log("fitting token-conjunction logreg")
    clf.fit(Xtr, ytr)
    del Xtr, trs
    log(f"fitted in {time.time() - t0:.0f}s")

    log(f"building conj CSR d3: {len(cand):,} rows")
    Xd = build_conj_csr(cand["qid"].to_numpy(), cand["tid"].to_numpy(), qsets, ttext)
    cand = cand.copy()
    cand["conj"] = clf.decision_function(Xd).astype(np.float32)
    del Xd

    # ccos и be_cos на те же строки
    c3 = tr[tr["day"] == 3][["search_id", "item_id", "ccos"]]
    cand = cand.merge(c3, on=["search_id", "item_id"], how="left", validate="one_to_one")
    cand = cand.merge(be, on=["search_id", "item_id"], how="left", validate="one_to_one")
    assert cand["ccos"].notna().all() and cand["be_cos"].notna().all()

    base = rank_pct(cand["base_score"], cand["search_id"])
    conj_p = rank_pct(cand["conj"], cand["search_id"])
    be_p = rank_pct(cand["be_cos"], cand["search_id"])
    y = (cand["target"].to_numpy() > 0).astype(int)

    auc = {
        "base_score": float(roc_auc_score(y, cand["base_score"])),
        "ccos": float(roc_auc_score(y, cand["ccos"])),
        "be_cos_v1": float(roc_auc_score(y, cand["be_cos"])),
        "conj": float(roc_auc_score(y, cand["conj"])),
    }
    log(f"AUC d3: {json.dumps(auc, indent=0)}")

    nd0, dconj, aconj = best_alpha(cand, base, conj_p)
    _, dbe, abe = best_alpha(cand, base, be_p)
    _, dmix, amix = best_alpha(cand, base, 0.5 * be_p + 0.5 * conj_p)
    log(f"NDCG@10 base={nd0:.4f} | +conj {dconj:+.4f} (a={aconj:.2f}) | "
        f"+be {dbe:+.4f} (a={abe:.2f}) | +0.5be+0.5conj {dmix:+.4f} (a={amix:.2f})")

    # --- 2. потолок переранжирования
    per_q = ndcg_per_query(cand[["search_id", "item_id", "target"]], base)
    zero = per_q[per_q == 0]
    zids = zero.index
    log(f"impressions={len(per_q):,}, NDCG=0: {len(zero):,} ({100 * len(zero) / len(per_q):.1f}%)")

    # порядок base: позиция 1..N внутри выдачи (tie-break как в упаковщике)
    order = cand.sort_values(["search_id", "base_score", "item_id"],
                             ascending=[True, False, True], kind="mergesort").copy()
    order["base_rank"] = order.groupby("search_id", sort=False).cumcount() + 1

    # лучший позитив каждой выдачи: минимальный base_rank, затем больший target
    best_pos = (order[order["target"] > 0]
                .sort_values(["search_id", "base_rank", "target"],
                             ascending=[True, True, False], kind="mergesort")
                .drop_duplicates("search_id")[["search_id", "item_id",
                                               "base_rank", "target"]])
    bz = best_pos[best_pos["search_id"].isin(zids)]
    buckets = pd.cut(bz["base_rank"], [0, 10, 20, 30, 50, 10 ** 9],
                     labels=["<=10", "11-20", "21-30", "31-50", ">50"])
    dist = {str(k): int(v) for k, v in
            buckets.value_counts().sort_index().items()}
    log(f"zero-NDCG impressions with positive: {len(bz):,}; "
        f"best-positive base rank: {dist}")

    # сколько дал бы идеальный top-1 ровно на нулевых выдачах
    flags = order[["search_id", "base_rank"]].merge(
        bz[["search_id", "base_rank"]].assign(_best=True),
        on=["search_id", "base_rank"], how="left")["_best"].notna().to_numpy()
    sc = order["base_score"].to_numpy(np.float64)
    sc2 = sc.copy()
    sc2[flags] = 1e9
    nd_top1 = float(ndcg_at(order[["search_id", "item_id", "target"]], sc2))
    log(f"NDCG if best positive of each zero-impression moved to top-1: "
        f"{nd_top1:.4f} ({nd_top1 - nd0:+.4f})")

    nd_oracle = float(ndcg_at(cand[["search_id", "item_id", "target"]],
                              cand["target"].to_numpy(dtype=np.float64)))
    log(f"oracle within candidates NDCG@10 = {nd_oracle:.4f} ({nd_oracle - nd0:+.4f})")

    # где находится лучший позитив нулевых выдач по разным скорам
    ranks = {}
    bp = best_pos[["search_id", "item_id", "base_rank"]]
    bp = bp[bp["search_id"].isin(zids)]
    for col in ("be_cos", "ccos", "conj"):
        r = (cand[["search_id", "item_id", col]]
             .sort_values(["search_id", col, "item_id"],
                          ascending=[True, False, True], kind="mergesort")
             .assign(rk=lambda x: x.groupby("search_id", sort=False).cumcount() + 1))
        rr = bp.merge(r[["search_id", "item_id", "rk"]],
                      on=["search_id", "item_id"], how="inner")
        ranks[col] = {"n": int(len(rr)),
                      "rank<=10": float((rr["rk"] <= 10).mean()),
                      "rank<=20": float((rr["rk"] <= 20).mean()),
                      "rank_p50": float(rr["rk"].median())}
    log(f"best-positive rank in zero-NDCG impressions: {json.dumps(ranks)}")

    # потолок «идеального использования» текущих скоров на нулевых выдачах:
    # двигаем лучший позитив в top-1 там, где скор и так держит его в top-k
    ccos_p = rank_pct(cand["ccos"], cand["search_id"])
    rescue = {}
    for name, feat in (("be_cos", be_p), ("ccos", ccos_p), ("conj", conj_p)):
        r = (cand[["search_id", "item_id"]].assign(_s=feat)
             .sort_values(["search_id", "_s", "item_id"],
                          ascending=[True, False, True], kind="mergesort")
             .assign(rk=lambda x: x.groupby("search_id", sort=False).cumcount() + 1))
        rr = bp.merge(r[["search_id", "item_id", "rk"]],
                      on=["search_id", "item_id"], how="inner")
        for k in (10, 20):
            sel = rr[rr["rk"] <= k][["search_id", "base_rank"]]
            fl = order[["search_id", "base_rank"]].merge(
                sel.assign(_sel=True), on=["search_id", "base_rank"],
                how="left")["_sel"].notna().to_numpy()
            sc3 = sc.copy()
            sc3[fl] = 1e9
            nd = float(ndcg_at(order[["search_id", "item_id", "target"]], sc3))
            rescue[f"{name}@top{k}"] = {"moved": int(fl.sum()),
                                        "ndcg": nd, "delta": nd - nd0}
        # что если нулевые выдачи целиком отсортировать этим скором
        sc4 = base.copy()
        m = cand["search_id"].isin(zids).to_numpy()
        sc4[m] = feat[m]
        nd = float(ndcg_at(cand[["search_id", "item_id", "target"]], sc4))
        rescue[f"{name}_resort_zero"] = {"ndcg": nd, "delta": nd - nd0}
    log(f"rescue ceiling: {json.dumps(rescue)}")

    out = {
        "n_cand": int(len(cand)),
        "impressions": int(len(per_q)),
        "ndcg_base": nd0,
        "auc": auc,
        "blend": {"conj": [dconj, aconj], "be_cos_v1": [dbe, abe],
                  "mix": [dmix, amix]},
        "zero_ndcg": {"count": int(len(zero)),
                      "share": float(len(zero) / len(per_q)),
                      "best_pos_base_rank": {str(k): int(v) for k, v in dist.items()},
                      "ndcg_if_top1": nd_top1},
        "oracle_ndcg": nd_oracle,
        "best_pos_rank_zero": ranks,
        "rescue_ceiling": rescue,
    }
    (OUT / "probe_d3.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    log(f"saved {OUT / 'probe_d3.json'}")

    # топ-веса конъюнкций — быстрая проверка, что модель выучила осмысленное
    w = clf.coef_.ravel()
    top = np.argsort(w)[-15:][::-1]
    rev = {}
    for tok, h in _hash_cache.items():
        rev.setdefault(h, tok)
    log("top conjunction tokens: " + ", ".join(
        f"{rev.get(int(i), '?')}={w[i]:+.2f}" for i in top))


if __name__ == "__main__":
    main()
