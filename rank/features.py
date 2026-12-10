"""
Признаки для ранжирования.

Группа = выдача (search_id). Внутри группы сравниваем объявления по:
  * базовым числовым признакам (pctr, цена, возраст, история пользователя);
  * совпадению текста запроса и заголовка (слово/char TF-IDF, покрытие, IDF);
  * положению относительно соседей по выдаче (перцентили, z-score, отрыв от максимума);
  * истории объявления/запроса/пары — строго по дням ДО текущего показа.

Всё, что использует target, строится time-aware: для дня d берутся только дни < d.
Для test история строится по всем дням train (test идёт после них).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer

from .text import normalize, tokenize, upper_count, word_count

CHUNK = 100_000

BASE_FEATURES = [
    "pctr", "log_price", "zero_price", "log_age", "user_known", "user_history_present",
    "log_user_views_7d", "log_user_item_views_7d", "log_user_logcat_views_7d",
    "has_item_view", "item_hours", "logcat_hours", "share", "log_med_price",
    "has_med_price", "pvm",
    "query_len", "query_words", "title_len", "title_words", "has_digit", "n_caps",
    "q_in_title", "q_all_freq", "log_q_all_freq", "item_all_freq", "log_item_all_freq",
]

TEXT_FEATURES = [
    "n_q", "n_t", "n_common", "q_cover", "t_cover", "idf_common", "wqcov", "wtcov",
    "wcos", "ccos", "c24", "c46", "ccont", "num_common", "num_ratio",
]

HIST_FEATURES = [
    "ih_n", "log_ih_n", "ih_pctr", "ih_tgt", "ih_tgt_sm", "ih_contact",
    "q_freq", "log_q_freq", "q_tgt", "q_tgt_sm",
    "qi_n", "qi_tgt", "qi_tgt_sm", "item_seen",
]

REL_FEATURES = [
    "pctr", "log_price", "log_age", "q_cover", "t_cover", "idf_common", "wcos",
    "wqcov", "wtcov", "ccos", "c24", "c46", "ccont", "pvm", "share",
    "item_hours", "logcat_hours", "log_user_views_7d", "log_user_item_views_7d",
    "n_t", "title_len", "ih_tgt_sm", "q_tgt_sm",
]

MAXDIFF_FEATURES = ["pctr", "ccos", "wcos", "wqcov", "c24", "idf_common"]

# Итоговый список для моделей. Исключаем константы внутри выдачи (category,
# location_id): они не могут изменить порядок внутри группы.
FEATURES = (
    BASE_FEATURES + TEXT_FEATURES + HIST_FEATURES
    + [f"{c}_pct" for c in REL_FEATURES]
    + [f"{c}_z" for c in REL_FEATURES]
    + [f"{c}_maxdiff" for c in MAXDIFF_FEATURES]
    + ["n_items", "combo_rank", "rank_prod", "pctr_x_ccos", "is_top_pctr"]
)
FEATURES = list(dict.fromkeys(FEATURES))

# --- v3: контекст выдачи, тип запроса и нормализация истории на экспозицию. ---
# category/location_id константны внутри выдачи, но для деревьев это не мешает:
# сплит по ним изолирует подгруппы и включает разные взаимодействия по категориям.
CATEGORICAL_FEATURES = ["category", "location_id"]
CONTEXT_FEATURES = [
    "category", "location_id", "log_category_freq", "log_location_freq",
    "category_pctr_mean",
]
QUERY_TYPE_FEATURES = [
    "q_has_digit", "q_has_latin", "q_digit_ratio", "q_latin_ratio",
    "q_short", "q_brand_like",
]
# Счётчики истории растут с числом доступных дней: для train-дня d это d дней,
# для test — все дни train. Делим на экспозицию, чтобы распределения совпали.
EXPOSURE_FEATURES = [
    "hist_days", "q_freq_rate", "log_q_freq_rate", "ih_n_rate", "log_ih_n_rate",
    "qi_n_rate", "log_qi_n_rate",
]

FEATURES_A = list(dict.fromkeys(FEATURES + CONTEXT_FEATURES + QUERY_TYPE_FEATURES))
FEATURES_B = list(dict.fromkeys(FEATURES + EXPOSURE_FEATURES))
FEATURES_AB = list(dict.fromkeys(
    FEATURES + CONTEXT_FEATURES + QUERY_TYPE_FEATURES + EXPOSURE_FEATURES))

# Именованные срезы признаков для ablations и разных моделей ансамбля.
PCTR_FEATURES = list(dict.fromkeys(
    [f for f in FEATURES if "pctr" in f.lower()]
    + ["combo_rank", "rank_prod", "is_top_pctr"]))
_TEXT_DERIVED = {f for f in FEATURES
                 if f in TEXT_FEATURES
                 or any(f == f"{c}_{s}" for c in TEXT_FEATURES
                        for s in ("pct", "z", "maxdiff"))}
TEXT_FEATURES_ALL = [f for f in FEATURES if f in _TEXT_DERIVED] + [
    "pctr_x_ccos", "rank_prod", "combo_rank"]
ITEM_FEATURES_ALL = [f for f in FEATURES
                     if f.startswith(("ih_", "qi_"))
                     or f in ("item_seen", "item_all_freq", "log_item_all_freq")]
HIST_FEATURES_ALL = [f for f in FEATURES
                     if f.startswith(("ih_", "qi_", "q_freq", "q_tgt"))
                     or f in ("item_seen",)]


def _without(drop: list[str]) -> list[str]:
    bad = set(drop)
    return [f for f in FEATURES if f not in bad]


FEATURES_NO_PCTR = _without(PCTR_FEATURES)
FEATURES_NO_HIST = _without(HIST_FEATURES_ALL)
FEATURES_NO_ITEM = _without(ITEM_FEATURES_ALL)
FEATURES_NO_TEXT = _without(TEXT_FEATURES_ALL)


# ------------------------------------------------------------------ text models
def fit_text_models(train: pd.DataFrame, test: pd.DataFrame,
                    sample_size: int = 500_000, seed: int = 42) -> dict:
    """TF-IDF/Hashing модели. Словарь учится на train+test без target — утечки нет."""
    q = pd.concat([train["query"], test["query"]], ignore_index=True).dropna().unique()
    t = pd.concat([train["title"], test["title"]], ignore_index=True).dropna().unique()
    rng = np.random.default_rng(seed)
    t_sample = t if len(t) <= sample_size else t[rng.choice(len(t), sample_size, replace=False)]
    docs = np.concatenate([q, t_sample])

    word = TfidfVectorizer(
        tokenizer=tokenize, preprocessor=normalize, lowercase=False, token_pattern=None,
        ngram_range=(1, 2), min_df=3, max_features=300_000, sublinear_tf=True,
        dtype=np.float32,
    )
    word.fit(docs)

    char = TfidfVectorizer(
        analyzer="char_wb", preprocessor=normalize, ngram_range=(3, 5), min_df=5,
        max_features=250_000, sublinear_tf=True, dtype=np.float32,
    )
    char.fit(docs)

    hash24 = HashingVectorizer(
        analyzer="char_wb", preprocessor=normalize, ngram_range=(2, 4),
        n_features=2 ** 20, binary=True, norm=None, alternate_sign=False, dtype=np.float32,
    )
    hash46 = HashingVectorizer(
        analyzer="char_wb", preprocessor=normalize, ngram_range=(4, 6),
        n_features=2 ** 20, binary=True, norm=None, alternate_sign=False, dtype=np.float32,
    )

    idf = {term: float(word.idf_[idx]) for term, idx in word.vocabulary_.items() if " " not in term}
    default_idf = float(np.mean(word.idf_)) if len(word.idf_) else 1.0

    # Отдельные срезы словаря: униграммы (без пробела) и биграммы (с пробелом).
    names = word.get_feature_names_out()
    uni_mask = np.array([(" " not in n) for n in names], dtype=bool)
    bi_mask = ~uni_mask
    # Средние длины для BM25 — по небольшой подвыборке текстов.
    rng2 = np.random.default_rng(seed + 1)
    q_s = q if len(q) <= 20_000 else q[rng2.choice(len(q), 20_000, replace=False)]
    t_s = t if len(t) <= 20_000 else t[rng2.choice(len(t), 20_000, replace=False)]
    avg_q_len = float(np.mean([len(tokenize(x)) for x in q_s])) or 1.0
    avg_t_len = float(np.mean([len(tokenize(x)) for x in t_s])) or 1.0
    return {"word": word, "char": char, "hash24": hash24, "hash46": hash46,
            "idf": idf, "default_idf": default_idf,
            "word_uni_mask": uni_mask, "word_bi_mask": bi_mask,
            "avg_q_len": avg_q_len, "avg_t_len": avg_t_len}


def _token_features(qs: list[str], ts: list[str], idf: dict, default_idf: float):
    n = len(qs)
    out = {c: np.zeros(n, dtype=np.float32) for c in
           ["n_q", "n_t", "n_common", "q_cover", "t_cover", "idf_common",
            "wqcov", "wtcov", "num_common", "num_ratio"]}
    for i, (q, t) in enumerate(zip(qs, ts)):
        qset, tset = set(tokenize(q)), set(tokenize(t))
        common = qset & tset
        nq, nt, nc = len(qset), len(tset), len(common)
        q_idf = sum(idf.get(w, default_idf) for w in qset)
        t_idf = sum(idf.get(w, default_idf) for w in tset)
        c_idf = sum(idf.get(w, default_idf) for w in common)
        qnum = {w for w in qset if w.isdigit()}
        tnum = {w for w in tset if w.isdigit()}
        out["n_q"][i] = nq
        out["n_t"][i] = nt
        out["n_common"][i] = nc
        out["q_cover"][i] = nc / nq if nq else 0.0
        out["t_cover"][i] = nc / nt if nt else 0.0
        out["idf_common"][i] = c_idf
        out["wqcov"][i] = c_idf / q_idf if q_idf else 0.0
        out["wtcov"][i] = c_idf / t_idf if t_idf else 0.0
        out["num_common"][i] = len(qnum & tnum)
        out["num_ratio"][i] = len(qnum & tnum) / len(qnum) if qnum else 0.0
    return out


def _row_dot(a, b) -> np.ndarray:
    return np.asarray(a.multiply(b).sum(axis=1)).ravel().astype(np.float32, copy=False)


def text_features(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Текстовые признаки по парам (запрос, заголовок), чанками — экономит RAM."""
    n = len(df)
    cols = ["n_q", "n_t", "n_common", "q_cover", "t_cover", "idf_common",
            "wqcov", "wtcov", "wcos", "ccos", "c24", "c46", "ccont",
            "num_common", "num_ratio"]
    out = {c: np.zeros(n, dtype=np.float32) for c in cols}
    q_all = df["query"].to_numpy()
    t_all = df["title"].to_numpy()
    idf, default_idf = models["idf"], models["default_idf"]

    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        qs = [normalize(x) for x in q_all[start:end]]
        ts = [normalize(x) for x in t_all[start:end]]
        tok = _token_features(qs, ts, idf, default_idf)
        for c, v in tok.items():
            out[c][start:end] = v

        Qw, Tw = models["word"].transform(qs), models["word"].transform(ts)
        qn = np.sqrt(np.asarray(Qw.multiply(Qw).sum(axis=1)).ravel())
        tn = np.sqrt(np.asarray(Tw.multiply(Tw).sum(axis=1)).ravel())
        out["wcos"][start:end] = _row_dot(Qw, Tw) / (qn * tn + 1e-9)

        Qc, Tc = models["char"].transform(qs), models["char"].transform(ts)
        qn = np.sqrt(np.asarray(Qc.multiply(Qc).sum(axis=1)).ravel())
        tn = np.sqrt(np.asarray(Tc.multiply(Tc).sum(axis=1)).ravel())
        out["ccos"][start:end] = _row_dot(Qc, Tc) / (qn * tn + 1e-9)

        for name, key, col in [("hash24", "hash24", "c24"), ("hash46", "hash46", "c46")]:
            Q = models[key].transform(qs)
            T = models[key].transform(ts)
            shared = _row_dot(Q, T)
            denom = np.maximum(Q.getnnz(axis=1), 1).astype(np.float32)
            out[col][start:end] = shared / denom
        out["ccont"][start:end] = 0.5 * (out["c24"][start:end] + out["c46"][start:end])
    return pd.DataFrame(out, index=df.index)


# ------------------------------------------------------------------ text level 2
# Дополнительные текстовые признаки: BM25 в обе стороны, позиция первого
# совпадения, покрытие начала заголовка, отдельные uni/bi-граммы.
EXTRA_TEXT_FEATURES = [
    "bm25_q2t", "bm25_t2q", "first_pos", "prefix_cover", "first_in_title",
    "idf_first_q", "wuni_cos", "wbi_cos",
]
EXTRA_REL_FEATURES = ["bm25_q2t", "first_pos", "wuni_cos", "wbi_cos"]
EXTRA_MAXDIFF_FEATURES = ["bm25_q2t"]
EXTRA_FEATURES_REL = (
    [f"{c}_pct" for c in EXTRA_REL_FEATURES]
    + [f"{c}_z" for c in EXTRA_REL_FEATURES]
    + [f"{c}_maxdiff" for c in EXTRA_MAXDIFF_FEATURES]
)


def text_features2(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    """BM25 и позиционные текстовые признаки. Считается чанками, как text_features."""
    n = len(df)
    out = {c: np.zeros(n, dtype=np.float32) for c in EXTRA_TEXT_FEATURES}
    idf, dflt = models["idf"], models["default_idf"]
    avg_q, avg_t = models["avg_q_len"], models["avg_t_len"]
    uni_idx = np.flatnonzero(models["word_uni_mask"])
    bi_idx = np.flatnonzero(models["word_bi_mask"])
    k1, b = 1.2, 0.75
    q_all, t_all = df["query"].to_numpy(), df["title"].to_numpy()

    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        qs = [normalize(x) for x in q_all[start:end]]
        ts = [normalize(x) for x in t_all[start:end]]

        Qw, Tw = models["word"].transform(qs), models["word"].transform(ts)
        for idx, col in [(uni_idx, "wuni_cos"), (bi_idx, "wbi_cos")]:
            Qs, Ts = Qw[:, idx], Tw[:, idx]
            qn = np.sqrt(np.asarray(Qs.multiply(Qs).sum(axis=1)).ravel())
            tn = np.sqrt(np.asarray(Ts.multiply(Ts).sum(axis=1)).ravel())
            out[col][start:end] = _row_dot(Qs, Ts) / (qn * tn + 1e-9)

        for i, (q, t) in enumerate(zip(qs, ts)):
            qt, tt = tokenize(q), tokenize(t)
            qset, tset = set(qt), set(tt)
            tcnt, qcnt = Counter(tt), Counter(qt)
            dl, dq = len(tt) or 1, len(qt) or 1
            s = 0.0
            for w in qt:
                tf = tcnt.get(w, 0)
                if tf:
                    s += idf.get(w, dflt) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avg_t))
            out["bm25_q2t"][start + i] = s
            s = 0.0
            for w in tt:
                tf = qcnt.get(w, 0)
                if tf:
                    s += idf.get(w, dflt) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dq / avg_q))
            out["bm25_t2q"][start + i] = s
            fp = 1.0
            for j, w in enumerate(tt):
                if w in qset:
                    fp = j / dl
                    break
            out["first_pos"][start + i] = fp
            k = min(3, len(tt))
            out["prefix_cover"][start + i] = (
                sum(1 for w in tt[:k] if w in qset) / k if k else 0.0)
            out["first_in_title"][start + i] = 1.0 if tt and tt[0] in qset else 0.0
            out["idf_first_q"][start + i] = (
                idf.get(qt[0], dflt) if qt and qt[0] in tset else 0.0)
    return pd.DataFrame(out, index=df.index)


def extra_relative_features(df: pd.DataFrame, search_id) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    g = df.groupby(search_id, sort=False)
    for c in EXTRA_REL_FEATURES:
        x[f"{c}_pct"] = g[c].rank(pct=True, method="average").astype(np.float32)
        mean = g[c].transform("mean")
        std = g[c].transform("std").replace(0, np.nan)
        x[f"{c}_z"] = ((df[c] - mean) / std).fillna(0).astype(np.float32)
    for c in EXTRA_MAXDIFF_FEATURES:
        x[f"{c}_maxdiff"] = (df[c] - g[c].transform("max")).astype(np.float32)
    return x


# ------------------------------------------------------------------ base features
def global_text_stats(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Частоты текстов запросов/объявлений по train+test (без target)."""
    q = pd.concat([train["query"], test["query"]], ignore_index=True).map(normalize)
    items = pd.concat([train["item_id"], test["item_id"]], ignore_index=True)
    out = {"q": q.value_counts().to_dict(), "item": items.value_counts().to_dict()}

    # v3: контекст выдачи. Всё считается по train+test и не использует target.
    if "category" in train.columns and "category" in test.columns:
        cat = pd.concat([train["category"], test["category"]], ignore_index=True)
        loc = pd.concat([train["location_id"], test["location_id"]], ignore_index=True)
        out["cat"] = cat.value_counts().to_dict()
        out["loc"] = loc.value_counts().to_dict()
        # Компактные коды 0..N-1: LightGBM не любит разреженные категориальные значения.
        out["cat_map"] = {v: i for i, v in enumerate(sorted(cat.dropna().unique()))}
        out["loc_map"] = {v: i for i, v in enumerate(sorted(loc.dropna().unique()))}
        pctr = pd.concat([
            train[["category", "pctr"]], test[["category", "pctr"]],
        ], ignore_index=True).dropna(subset=["category"])
        out["cat_pctr"] = pctr.groupby("category")["pctr"].mean().to_dict()
    else:
        out["cat"] = {}
        out["loc"] = {}
        out["cat_map"] = {}
        out["loc_map"] = {}
        out["cat_pctr"] = {}
    return out


def base_features(df: pd.DataFrame, stats: dict | None = None) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["pctr"] = df["pctr"].fillna(0).astype(np.float32)
    price = df["price"].fillna(0).clip(lower=0)
    x["log_price"] = np.log1p(price).astype(np.float32)
    x["zero_price"] = (price <= 0).astype(np.float32)
    x["log_age"] = np.log1p(df["item_age_days"].fillna(0).clip(lower=0)).astype(np.float32)
    for c in ["user_known", "user_history_present"]:
        x[c] = df[c].fillna(0).astype(np.float32)
    for c in ["user_views_7d", "user_item_views_7d", "user_logcat_views_7d"]:
        x["log_" + c] = np.log1p(df[c].fillna(0).clip(lower=0)).astype(np.float32)
    x["has_item_view"] = (df["user_item_views_7d"].fillna(0) > 0).astype(np.float32)
    x["item_hours"] = df["user_item_hours_since_view"].fillna(24 * 365).clip(0, 24 * 365).astype(np.float32)
    x["logcat_hours"] = df["user_logcat_hours_since_view"].fillna(24 * 365).clip(0, 24 * 365).astype(np.float32)
    x["share"] = df["user_logcat_view_share_7d"].fillna(0).astype(np.float32)
    med_price = df["user_logcat_median_view_price_7d"].fillna(0).clip(lower=0)
    x["log_med_price"] = np.log1p(med_price).astype(np.float32)
    x["has_med_price"] = (med_price > 0).astype(np.float32)
    x["pvm"] = df["price_vs_user_logcat_median_7d"].fillna(0).astype(np.float32)

    qn = df["query"].map(normalize)
    tn = df["title"].map(normalize)
    x["query_len"] = qn.str.len().astype(np.float32)
    x["query_words"] = df["query"].map(word_count).astype(np.float32)

    # v3: контекст выдачи (константа внутри search_id) и тип запроса.
    if "category" in df.columns:
        cat_raw = df["category"]
        loc_raw = df["location_id"]
    else:
        cat_raw = pd.Series(np.nan, index=df.index)
        loc_raw = pd.Series(np.nan, index=df.index)
    cat_stats = (stats or {}).get("cat", {})
    loc_stats = (stats or {}).get("loc", {})
    cat_pctr = (stats or {}).get("cat_pctr", {})
    cat_map = (stats or {}).get("cat_map", {})
    loc_map = (stats or {}).get("loc_map", {})
    x["category"] = cat_raw.map(cat_map).fillna(-1).astype(np.int32)
    x["location_id"] = loc_raw.map(loc_map).fillna(-1).astype(np.int32)
    x["log_category_freq"] = np.log1p(cat_raw.map(cat_stats).fillna(0)).astype(np.float32)
    x["log_location_freq"] = np.log1p(loc_raw.map(loc_stats).fillna(0)).astype(np.float32)
    x["category_pctr_mean"] = cat_raw.map(cat_pctr).fillna(0).astype(np.float32)

    raw_q = df["query"].fillna("").astype(str)
    q_len = qn.str.len().clip(lower=1)
    x["q_has_digit"] = qn.str.contains(r"\d", regex=True).astype(np.float32)
    x["q_has_latin"] = qn.str.contains(r"[a-z]", regex=True).astype(np.float32)
    x["q_digit_ratio"] = (qn.str.count(r"\d") / q_len).astype(np.float32)
    x["q_latin_ratio"] = (qn.str.count(r"[a-z]") / q_len).astype(np.float32)
    x["q_short"] = (df["query"].map(word_count) <= 2).astype(np.float32)
    x["q_brand_like"] = raw_q.str.match(r"^[A-ZА-ЯЁ]").fillna(False).astype(np.float32)

    x["title_len"] = df["title"].str.len().astype(np.float32)
    x["title_words"] = df["title"].map(word_count).astype(np.float32)
    x["has_digit"] = df["title"].str.contains(r"\d", regex=True).astype(np.float32)
    x["n_caps"] = df["title"].map(upper_count).astype(np.float32)
    x["q_in_title"] = np.fromiter(
        (1.0 if q and q in t else 0.0 for q, t in zip(qn, tn)), dtype=np.float32, count=len(df))

    if stats is not None:
        x["q_all_freq"] = qn.map(stats["q"]).fillna(0).astype(np.float32)
        x["item_all_freq"] = df["item_id"].map(stats["item"]).fillna(0).astype(np.float32)
    else:
        x["q_all_freq"] = 0.0
        x["item_all_freq"] = 0.0
    x["log_q_all_freq"] = np.log1p(x["q_all_freq"]).astype(np.float32)
    x["log_item_all_freq"] = np.log1p(x["item_all_freq"]).astype(np.float32)
    return x


# ------------------------------------------------------------------ history
def _aggregates(hist: pd.DataFrame, prior: float):
    h = hist[["query", "item_id", "pctr", "target"]].copy()
    h["contact"] = (h["target"] == 3).astype(np.float32)
    item = h.groupby("item_id", sort=False).agg(
        ih_n=("target", "size"), ih_sum=("target", "sum"),
        ih_pctr_sum=("pctr", "sum"), ih_contact=("contact", "mean"))
    item["ih_pctr"] = item["ih_pctr_sum"] / item["ih_n"]
    item["ih_tgt"] = item["ih_sum"] / item["ih_n"]
    item["ih_tgt_sm"] = (item["ih_sum"] + prior * 20) / (item["ih_n"] + 20)
    item = item[["ih_n", "ih_pctr", "ih_tgt", "ih_tgt_sm", "ih_contact"]]

    query = h.groupby("query", sort=False).agg(
        q_freq=("target", "size"), q_sum=("target", "sum"))
    query["q_tgt"] = query["q_sum"] / query["q_freq"]
    query["q_tgt_sm"] = (query["q_sum"] + prior * 20) / (query["q_freq"] + 20)
    query = query[["q_freq", "q_tgt", "q_tgt_sm"]]

    qi = h.groupby(["query", "item_id"], sort=False).agg(
        qi_n=("target", "size"), qi_sum=("target", "sum"))
    qi["qi_tgt"] = qi["qi_sum"] / qi["qi_n"]
    qi["qi_tgt_sm"] = (qi["qi_sum"] + prior * 10) / (qi["qi_n"] + 10)
    qi = qi[["qi_n", "qi_tgt", "qi_tgt_sm"]]
    return item, query, qi


def _merge_hist(part: pd.DataFrame, item, query, qi) -> pd.DataFrame:
    out = part[["query", "item_id"]].copy()
    out = out.merge(item, left_on="item_id", right_index=True, how="left")
    out = out.merge(query, left_on="query", right_index=True, how="left")
    out = out.merge(qi, left_on=["query", "item_id"], right_index=True, how="left")
    out["ih_n"] = out["ih_n"].fillna(0.0)
    out["log_ih_n"] = np.log1p(out["ih_n"])
    out["q_freq"] = out["q_freq"].fillna(0.0)
    out["log_q_freq"] = np.log1p(out["q_freq"])
    out["qi_n"] = out["qi_n"].fillna(0.0)
    out["item_seen"] = (out["ih_n"] > 0).astype(np.float32)
    for c in ["ih_pctr", "ih_tgt", "q_tgt", "qi_tgt"]:
        out[c] = out[c].fillna(-1.0)
    for c in ["ih_tgt_sm", "q_tgt_sm", "qi_tgt_sm"]:
        out[c] = out[c].fillna(0.0)
    out["ih_contact"] = out["ih_contact"].fillna(0.0)
    return out[[c for c in HIST_FEATURES if c in out.columns]]


def _add_exposure(out: pd.DataFrame, hist_days: float) -> pd.DataFrame:
    """Нормализует счётчики истории на число доступных дней экспозиции."""
    out = out.copy()
    hd = max(float(hist_days), 1.0)
    out["hist_days"] = np.float32(hist_days)
    for src, dst in (("q_freq", "q_freq_rate"), ("ih_n", "ih_n_rate"),
                     ("qi_n", "qi_n_rate")):
        out[dst] = (out[src].astype(np.float32) / hd).astype(np.float32)
        out["log_" + dst] = np.log1p(out[dst]).astype(np.float32)
    return out


def history_features(target: pd.DataFrame, source: pd.DataFrame,
                     prior: float | None = None) -> pd.DataFrame:
    """
    target — строки, для которых нужны признаки (train или test).
    source — train с target. Для каждого дня target берутся только более ранние дни.
    """
    if prior is None:
        prior = float(source["target"].mean())
    if "target" not in target.columns:
        # test: история — весь train
        item, query, qi = _aggregates(source, prior)
        out = _merge_hist(target, item, query, qi)
        return _add_exposure(out, float(source["day"].nunique()))
    parts = []
    for day in sorted(target["day"].unique()):
        hist = source[source["day"] < day]
        item, query, qi = _aggregates(hist, prior)
        part = _merge_hist(target[target["day"] == day], item, query, qi)
        parts.append(_add_exposure(part, float(hist["day"].nunique())))
    return pd.concat(parts).reindex(target.index)


# ------------------------------------------------------------------ relative
def relative_features(df: pd.DataFrame, search_id=None) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    sid = df["search_id"] if "search_id" in df.columns else search_id
    g = df.groupby(sid, sort=False)
    x["n_items"] = g["pctr"].transform("size").astype(np.float32)
    for c in REL_FEATURES:
        v = df[c].astype(np.float64)
        x[f"{c}_pct"] = g[c].rank(pct=True, method="average").astype(np.float32)
        mean = g[c].transform("mean")
        std = g[c].transform("std").replace(0, np.nan)
        x[f"{c}_z"] = ((v - mean) / std).fillna(0).astype(np.float32)
    for c in MAXDIFF_FEATURES:
        x[f"{c}_maxdiff"] = (df[c] - g[c].transform("max")).astype(np.float32)
    x["combo_rank"] = (x["pctr_pct"] + x["ccos_pct"] + x["wqcov_pct"]).astype(np.float32)
    x["rank_prod"] = (x["pctr_pct"] * x["ccos_pct"]).astype(np.float32)
    x["pctr_x_ccos"] = (df["pctr"] * df["ccos"]).astype(np.float32)
    x["is_top_pctr"] = (x["pctr_pct"] >= 0.99).astype(np.float32)
    return x


def build_features(df: pd.DataFrame, models: dict, stats: dict | None = None,
                   source: pd.DataFrame | None = None, prior: float | None = None,
                   with_history: bool = True) -> pd.DataFrame:
    """Собирает все признаки. df должен содержать базовые колонки и day."""
    base = base_features(df, stats)
    text = text_features(df, models)
    out = pd.concat([base, text], axis=1)
    if with_history and source is not None:
        hist = history_features(df, source, prior)
        out = pd.concat([out, hist], axis=1)
    else:
        for c in HIST_FEATURES:
            out[c] = 0.0
    rel = relative_features(out, df["search_id"])
    out = pd.concat([out, rel], axis=1)
    for c in FEATURES_AB:
        if c not in out.columns:
            out[c] = 0.0
    return out
