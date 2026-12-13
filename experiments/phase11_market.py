"""Phase 11, шаг 0: срез-анализ ошибок + рыночные признаки.

Читаем сырые category/location/price/age, джойним к кэшу фич.
Сначала смотрим, где модель теряет NDCG (срезы). Потом строим market-relative
признаки и гоняем XENDCG на d4/d3.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank.features import FEATURES
from rank.metrics import ndcg_at, ndcg_per_query
from rank.models import XENDCG_PARAMS, predict, rank_avg, train_generic

ART = Path("artifacts")
OUT = ART / "phase11"
OUT.mkdir(parents=True, exist_ok=True)
RAW_COLS = ["search_id", "item_id", "day", "category", "location_id", "price",
            "item_age_days", "pctr"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_join() -> tuple[pd.DataFrame, pd.DataFrame]:
    log("загружаю train_features...")
    tr = pd.read_parquet(ART / "train_features.parquet")
    log(f"  train_features: {len(tr):,} x {len(tr.columns)}")
    raw = pd.read_csv("data/train.csv.gz", usecols=RAW_COLS,
                      dtype={"search_id": "string", "item_id": "string"})
    raw["search_id"] = raw["search_id"].astype(str)
    raw["item_id"] = raw["item_id"].astype(str)
    tr["search_id"] = tr["search_id"].astype(str)
    tr["item_id"] = tr["item_id"].astype(str)
    merged = tr.merge(raw, on=["search_id", "item_id", "day"], how="left",
                      validate="one_to_one", suffixes=("", "_raw"))
    if merged["category"].isna().any():
        raise ValueError(f"не сджойнилось {merged['category'].isna().sum()} строк")
    log(f"  joined: {len(merged):,} rows")
    return merged, raw


def add_market_features(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    # справочники по ВСЕМ строкам ref (train+test позже; пока только train)
    # per-day category stats из ref до текущего дня включительно? Нет: утечка.
    # Но лучше использовать "глобальные" stats из ref (текущий датасет) — это
    # нормально, категория/локация/цена не target. Они известны в проде.
    ref2 = ref.copy()
    ref2["price"] = ref2["price"].fillna(0).clip(lower=0)
    ref2["log_price"] = np.log1p(ref2["price"])
    ref2["log_age"] = np.log1p(ref2["item_age_days"].fillna(0).clip(lower=0))

    cat = ref2.groupby("category", sort=False).agg(
        cat_n=("item_id", "size"),
        cat_price_med=("log_price", "median"),
        cat_price_mean=("log_price", "mean"),
        cat_age_med=("log_age", "median"),
        cat_pctr_mean_raw=("pctr", "mean"),
    )
    loc = ref2.groupby("location_id", sort=False).agg(
        loc_n=("item_id", "size"),
        loc_price_med=("log_price", "median"),
        loc_price_mean=("log_price", "mean"),
        loc_age_med=("log_age", "median"),
        loc_pctr_mean_raw=("pctr", "mean"),
    )
    cl = ref2.groupby(["category", "location_id"], sort=False).agg(
        cl_n=("item_id", "size"),
        cl_price_med=("log_price", "median"),
        cl_price_mean=("log_price", "mean"),
        cl_pctr_mean_raw=("pctr", "mean"),
    )
    for c in (cat, loc, cl):
        for col in c.columns:
            c[col] = c[col].astype(np.float32)

    d = d.merge(cat, on="category", how="left")
    d = d.merge(loc, on="location_id", how="left")
    d = d.merge(cl, on=["category", "location_id"], how="left")

    lp = d["log_price"].astype(np.float64)
    la = d["log_age"].astype(np.float64)
    for p, prefix in ((lp, "price"), (la, "age")):
        for level, med, mean in (("cat", f"cat_{'price' if p is lp else 'age'}_med",
                                  f"cat_{'price' if p is lp else 'age'}_mean"),
                                 ("loc", f"loc_{'price' if p is lp else 'age'}_med",
                                  f"loc_{'price' if p is lp else 'age'}_mean")):
            if med not in d.columns:
                continue
            d[f"{p.name if False else prefix}_vs_{level}_med"] = (p - d[med].astype(np.float64)).astype(np.float32)
            d[f"{p.name if False else prefix}_ratio_{level}_med"] = (p / (d[med].astype(np.float64) + 1e-3)).astype(np.float32)
    # cat+loc для цены
    d["price_vs_cl_med"] = (lp - d["cl_price_med"].astype(np.float64)).astype(np.float32)
    d["price_ratio_cl_med"] = (lp / (d["cl_price_med"].astype(np.float64) + 1e-3)).astype(np.float32)

    d["pctr_vs_cat"] = (d["pctr"].astype(np.float64) - d["cat_pctr_mean_raw"].astype(np.float64)).astype(np.float32)
    d["pctr_vs_loc"] = (d["pctr"].astype(np.float64) - d["loc_pctr_mean_raw"].astype(np.float64)).astype(np.float32)
    d["pctr_vs_cl"] = (d["pctr"].astype(np.float64) - d["cl_pctr_mean_raw"].astype(np.float64)).astype(np.float32)

    d["log_cat_n"] = np.log1p(d["cat_n"].fillna(0)).astype(np.float32)
    d["log_loc_n"] = np.log1p(d["loc_n"].fillna(0)).astype(np.float32)
    d["log_cl_n"] = np.log1p(d["cl_n"].fillna(0)).astype(np.float32)

    # price roundness
    pr = d["price"].fillna(0).clip(lower=0)
    d["price_round_100"] = ((pr % 100) == 0).astype(np.float32)
    d["price_round_1000"] = ((pr % 1000) == 0).astype(np.float32)
    d["price_round_500"] = ((pr % 500) == 0).astype(np.float32)
    d["price_trailing_zeros"] = pr.astype(np.int64).astype(str).str.extract(r'(0+)$', expand=False).fillna("").str.len().astype(np.float32)

    # category/local context per query
    d["same_cat_share"] = d.groupby("search_id", sort=False)["category"].transform(
        lambda s: s.value_counts(normalize=True).reindex(s).to_numpy()).astype(np.float32)
    d["same_loc_share"] = d.groupby("search_id", sort=False)["location_id"].transform(
        lambda s: s.value_counts(normalize=True).reindex(s).to_numpy()).astype(np.float32)
    d["cat_diversity"] = d.groupby("search_id", sort=False)["category"].transform("nunique").astype(np.float32)
    d["loc_diversity"] = d.groupby("search_id", sort=False)["location_id"].transform("nunique").astype(np.float32)

    new_cols = [c for c in d.columns if c not in df.columns and c not in ("category","location_id","price","item_age_days")]
    # fillna
    for c in new_cols:
        if d[c].dtype.kind in "fiu":
            d[c] = d[c].fillna(0)
    log(f"  добавлено признаков: {len(new_cols)}")
    return d, new_cols


def main():
    df, raw = load_join()
    # step 0a: slice analysis on day 3 (best platform proxy)
    day = 3
    va = df[df["day"] == day].reset_index(drop=True)
    sid = va["search_id"].to_numpy()
    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    score = rank_avg(sid, [x, x2], [0.5, 0.5])
    pq = ndcg_per_query(va, score)
    va["_ndcg"] = va["search_id"].map(pq)
    va["_score"] = score
    # only positive queries
    pos = va.groupby("search_id", sort=False).agg(
        ndcg=("_ndcg", "first"),
        n=("item_id", "size"),
        npos=("target", lambda s: int((s > 0).sum())),
        best_tgt=("target", "max"),
        day=("day", "first"),
        cat=("category", "first"),
        loc=("location_id", "first"),
        price_med=("price", "median"),
        age_med=("item_age_days", "median"),
        pctr_max=("pctr", "max"),
        pctr_gap=("pctr", lambda s: float(np.sort(s.values)[-1] - np.sort(s.values)[-2]) if len(s) > 1 else 0.0),
        q_len=("query_len", "first") if "query_len" in va.columns else ("target", "size"),
    ).dropna(subset=["ndcg"])
    log(f"day {day}: positive queries={len(pos):,} mean ndcg={pos['ndcg'].mean():.4f}")

    def bucket_report(name, series, bins):
        tmp = pos.copy()
        tmp["bucket"] = pd.cut(series.loc[tmp.index], bins=bins)
        g = tmp.groupby("bucket", observed=True).agg(n=("ndcg", "size"), ndcg=("ndcg", "mean"))
        print(f"\n=== {name} ===")
        print(g.to_string())

    # category top
    catg = pos.groupby("cat").agg(n=("ndcg", "size"), ndcg=("ndcg", "mean")).query("n>=50").sort_values("ndcg")
    print("\n=== worst categories (n>=50) ===")
    print(catg.head(15).to_string())
    print("\n=== best categories (n>=50) ===")
    print(catg.tail(10).to_string())

    # location
    locg = pos.groupby("loc").agg(n=("ndcg", "size"), ndcg=("ndcg", "mean")).query("n>=50").sort_values("ndcg")
    print("\n=== worst locations (n>=50) ===")
    print(locg.head(10).to_string())

    # price/age/pctr gap
    bucket_report("price_med deciles", pos["price_med"], bins=[-1,0,500,1500,3500,7000,15000,50000,10**12])
    bucket_report("age_med", pos["age_med"], bins=[-1,1,7,30,90,180,365,1000,10**6])
    bucket_report("pctr_gap (top1-top2)", pos["pctr_gap"], bins=[-1,0,0.005,0.01,0.02,0.05,0.1,1])
    bucket_report("n candidates", pos["n"], bins=[0,10,20,30,40,60,101])
    bucket_report("npos", pos["npos"], bins=[0,1,2,3,5,30])

    out = pos[["ndcg","n","npos","cat","loc","price_med","age_med","pctr_max","pctr_gap"]].copy()
    out.to_csv(OUT / "slices_d3.csv")

    # step 0b: market features + model
    log("строю market features...")
    # reference = full train (all days) - no target used, same as global_text_stats logic
    ref = raw[["item_id", "category", "location_id", "price", "item_age_days", "pctr", "day"]].copy()
    df2, new_cols = add_market_features(df, ref)
    log(f"new cols: {new_cols}")
    df2[new_cols].describe().T.to_csv(OUT / "market_features_stats.csv")

    rows = []
    for val_day in (4, 3):
        tr = df2[df2["day"] < val_day].reset_index(drop=True)
        va2 = df2[df2["day"] == val_day].reset_index(drop=True)
        sid = va2["search_id"]
        x = np.load(ART / "phase5" / f"xendcg_d{val_day}.npy")
        x2 = np.load(ART / "phase5" / f"xendcg2_d{val_day}.npy")
        two = rank_avg(sid, [x, x2], [0.5, 0.5])
        base = ndcg_at(va2, two)

        feats = FEATURES + [c for c in new_cols if c not in FEATURES]
        path = OUT / f"mkt_d{val_day}.npy"
        if path.exists():
            p = np.load(path)
        else:
            t0 = time.time()
            m = train_generic(tr, va2, XENDCG_PARAMS, features=feats, kind="rank",
                              rounds=3500, early_stopping=100)
            p = predict(m, va2, feats).astype(np.float32)
            np.save(path, p)
            log(f"day {val_day}: mkt ndcg={ndcg_at(va2, p):.4f} iter={m.best_iteration} "
                f"({time.time() - t0:.0f} c)")
        for w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0):
            if w == 0.0:
                sc = two
            elif w == 1.0:
                sc = p
            else:
                sc = rank_avg(sid, [x, x2, p], [0.5 * (1 - w), 0.5 * (1 - w), w])
            rows.append({"day": val_day, "variant": f"mkt_w{w:.1f}", "ndcg": float(ndcg_at(va2, sc)),
                         "delta_vs_two": float(ndcg_at(va2, sc) - base)})
    res = pd.DataFrame(rows)
    print("\n=== market feature results ===")
    print(res.pivot(index="variant", columns="day", values="ndcg").round(5).to_string())
    print("\n=== deltas ===")
    print(res.pivot(index="variant", columns="day", values="delta_vs_two").round(5).to_string())
    res.to_csv(OUT / "market_results.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
