"""
Общие функции для Colab: эмбеддинги, cosine, kNN-признаки и supervised head.

Все функции time-aware на уровне вызывающего кода:
  * для train-дня d пул истории строится по строкам day < d;
  * для test — по всему train.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

PAIR_KEY_BASE = 10_000_000

SEM_FEATURES = [
    "sem_qt_cos",
    "sem_qt_cos_pct",
    "sem_qt_cos_z",
    "sem_qt_cos_maxdiff",
    "sem_head_score",
    "sem_head_pct",
    "sem_head_z",
    "sem_has_pool",
    "knn_item_cos_max",
    "knn_item_cos_top5",
    "knn_item_tgt_w",
    "knn_item_tgt_top1",
    "knn_item_pctr_w",
    "knn_item_log_n_w",
    "knn_item_recency_w",
    "knn_pair_cos_max",
    "knn_pair_cos_top5",
    "knn_pair_gain_w",
    "knn_pair_gain_top1",
    "knn_pair_log_n_w",
    "knn_pair_recency_w",
    "knn_pair_n_near",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def encode_texts(model, texts, prefix: str = "", batch_size: int = 256,
                 max_length: int = 64, device=None, save_path: str | Path | None = None):
    """Вернуть float16-матрицу L2-нормированных эмбеддингов."""
    device = device or get_device()
    model.to(device)
    model.max_seq_length = max_length
    model.eval()
    if device.type == "cuda":
        model.half()
    with torch.inference_mode():
        emb = model.encode(
            [prefix + str(t) for t in texts],
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
            device=device,
        )
    emb = np.asarray(emb)
    if emb.dtype != np.float16:
        emb = emb.astype(np.float16)
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(save_path, emb)
        log(f"эмбеддинги сохранены: {save_path} {emb.shape}")
    return emb


def pair_cosine(Q, T, qid, tid, device=None, chunk: int = 200_000) -> np.ndarray:
    """Косинус query-title; Q/T уже L2-нормированы."""
    device = device or get_device()
    out = np.empty(len(qid), dtype=np.float32)
    for start in range(0, len(qid), chunk):
        end = min(start + chunk, len(qid))
        q = torch.from_numpy(np.asarray(Q[qid[start:end]], dtype=np.float32)).to(device)
        t = torch.from_numpy(np.asarray(T[tid[start:end]], dtype=np.float32)).to(device)
        out[start:end] = (q * t).sum(dim=1).cpu().numpy()
    return out


def group_pct(values, groups) -> np.ndarray:
    return pd.Series(np.asarray(values)).groupby(np.asarray(groups)).rank(pct=True).to_numpy(np.float32)


def group_z(values, groups) -> np.ndarray:
    s = pd.Series(np.asarray(values, dtype=np.float64))
    g = s.groupby(np.asarray(groups))
    mu = g.transform("mean")
    sd = g.transform("std").replace(0.0, np.nan)
    return ((s - mu) / sd).fillna(0.0).to_numpy(np.float32)


def group_maxdiff(values, groups) -> np.ndarray:
    s = pd.Series(np.asarray(values, dtype=np.float64))
    mx = s.groupby(np.asarray(groups)).transform("max")
    return (mx - s).fillna(0.0).to_numpy(np.float32)


@dataclass
class Pool:
    matrix: np.ndarray          # n_pool x d, float32
    keys: np.ndarray            # n_pool, int64 (item_key или пара qid*N+tid)
    stats: dict[str, np.ndarray]


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def build_item_pool(train: pd.DataFrame, T, day_limit: int) -> Pool | None:
    """Пул тёплых товаров: у item был хотя бы один target > 0 до day_limit."""
    src = train[train["day"] < day_limit]
    if src.empty:
        return None
    pos = src[src["target"] > 0]
    if pos.empty:
        return None
    g = src.groupby("item_key", sort=False)
    n_imp = g.size()
    tgt_mean = g["target"].mean()
    pctr_mean = g["pctr"].mean()
    last_day = g["day"].max()
    latest = (pos.sort_values(["item_key", "day"], kind="mergesort")
              .groupby("item_key", sort=False).tail(1))
    keys = latest["item_key"].to_numpy(np.int64)
    tids = latest["tid"].to_numpy(np.int64)
    matrix = _l2_normalize(np.asarray(T[tids], dtype=np.float32))
    stats = {
        "tgt": tgt_mean.reindex(keys).fillna(0.0).to_numpy(np.float32),
        "pctr": pctr_mean.reindex(keys).fillna(0.0).to_numpy(np.float32),
        "log_n": np.log1p(n_imp.reindex(keys).fillna(0).to_numpy(np.float32)),
        "last_day": last_day.reindex(keys).fillna(0).to_numpy(np.float32),
    }
    return Pool(matrix=matrix, keys=keys, stats=stats)


def build_pair_pool(train: pd.DataFrame, Q, T, day_limit: int) -> Pool | None:
    """Пул исторических позитивных пар (qid,tid)."""
    src = train[train["day"] < day_limit]
    pos = src[src["target"] > 0]
    if pos.empty:
        return None
    g = pos.groupby(["qid", "tid"], sort=False)
    n = g.size()
    gain_mean = g["target"].mean()
    last_day = g["day"].max()
    idx = n.index
    qids = idx.get_level_values(0).to_numpy(np.int64)
    tids = idx.get_level_values(1).to_numpy(np.int64)
    matrix = np.concatenate([np.asarray(Q[qids], dtype=np.float32),
                             np.asarray(T[tids], dtype=np.float32)], axis=1)
    matrix = _l2_normalize(matrix)
    keys = qids * PAIR_KEY_BASE + tids
    stats = {
        "gain": gain_mean.to_numpy(np.float32),
        "log_n": np.log1p(n.to_numpy(np.float32)),
        "last_day": last_day.to_numpy(np.float32),
    }
    return Pool(matrix=matrix, keys=keys, stats=stats)


@torch.no_grad()
def _knn_aggregate(X: np.ndarray, pool: Pool, row_keys: np.ndarray | None,
                   k: int, current_day: int, device, prefix: str,
                   chunk: int = 1024) -> dict[str, np.ndarray]:
    """X — эмбеддинги строк; pool.matrix — эмбеддинги пула.

    row_keys: если задан, точное совпадение с pool.keys исключается (self).
    """
    n = len(X)
    out = {
        f"{prefix}_cos_max": np.full(n, np.nan, np.float32),
        f"{prefix}_cos_top5": np.full(n, np.nan, np.float32),
        f"{prefix}_tgt_w": np.full(n, np.nan, np.float32),
        f"{prefix}_tgt_top1": np.full(n, np.nan, np.float32),
        f"{prefix}_pctr_w": np.full(n, np.nan, np.float32),
        f"{prefix}_pctr_top1": np.full(n, np.nan, np.float32),
        f"{prefix}_log_n_w": np.full(n, np.nan, np.float32),
        f"{prefix}_recency_w": np.full(n, np.nan, np.float32),
        f"{prefix}_gain_w": np.full(n, np.nan, np.float32),
        f"{prefix}_gain_top1": np.full(n, np.nan, np.float32),
        f"{prefix}_n_near": np.full(n, np.nan, np.float32),
    }
    P = torch.from_numpy(pool.matrix).to(device)
    keys_t = torch.from_numpy(np.asarray(pool.keys, dtype=np.int64)).to(device)
    stats = {name: torch.from_numpy(v).to(device) for name, v in pool.stats.items()}
    kk = min(k, len(pool.keys))
    if kk == 0:
        return out
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        xb = torch.from_numpy(np.asarray(X[start:end], dtype=np.float32)).to(device)
        sims = xb @ P.T
        if row_keys is not None:
            rk = torch.from_numpy(np.asarray(row_keys[start:end], dtype=np.int64)).to(device)
            sims = sims.masked_fill(keys_t[None, :] == rk[:, None], -1e4)
        vals, idx = torch.topk(sims, k=kk, dim=1)
        vals = vals.float()
        valid = vals > -1e3
        w = torch.softmax(torch.where(valid, vals, torch.full_like(vals, -1e4)) / 0.05, dim=1)
        w = torch.where(valid, w, torch.zeros_like(w))
        denom = w.sum(dim=1).clamp_min(1e-12)
        out[f"{prefix}_cos_max"][start:end] = vals[:, 0].cpu().numpy()
        top5 = vals[:, :min(5, kk)].mean(dim=1)
        out[f"{prefix}_cos_top5"][start:end] = top5.cpu().numpy()
        out[f"{prefix}_n_near"][start:end] = (vals > 0.80).float().sum(dim=1).cpu().numpy()
        for stat_name, col in (("tgt", f"{prefix}_tgt_w"), ("gain", f"{prefix}_gain_w"),
                               ("pctr", f"{prefix}_pctr_w")):
            if stat_name in stats:
                sv = stats[stat_name][idx]
                out[col][start:end] = ((w * sv).sum(dim=1) / denom).cpu().numpy()
                top1_col = f"{prefix}_{stat_name}_top1"
                if top1_col in out:
                    out[top1_col][start:end] = sv[:, 0].cpu().numpy()
        if "log_n" in stats:
            sv = stats["log_n"][idx]
            out[f"{prefix}_log_n_w"][start:end] = ((w * sv).sum(dim=1) / denom).cpu().numpy()
        if "last_day" in stats:
            sv = (float(current_day) - stats["last_day"][idx]).clamp_min(0.0)
            out[f"{prefix}_recency_w"][start:end] = ((w * sv).sum(dim=1) / denom).cpu().numpy()
        # строки без валидного соседа (например, единственный self) -> NaN
        bad = ~valid.any(dim=1)
        if bad.any():
            bi = np.where(bad.cpu().numpy())[0] + start
            for key in out:
                out[key][bi] = np.nan
    return out


def knn_item_features(rows: pd.DataFrame, T, pool: Pool, k: int = 20,
                      current_day: int = 5, device=None) -> dict[str, np.ndarray]:
    """Пул уже ограничен днями < current_day, поэтому self-mask не нужен:
    историческое появление того же item — легальный сигнал."""
    device = device or get_device()
    X = np.asarray(T[rows["tid"].to_numpy(np.int64)], dtype=np.float32)
    f = _knn_aggregate(X, pool, None, k, current_day, device, "knn_item")
    return {key: f[key] for key in SEM_FEATURES if key in f}


def knn_pair_features(rows: pd.DataFrame, Q, T, pool: Pool, k: int = 20,
                      current_day: int = 5, device=None) -> dict[str, np.ndarray]:
    """Пул — пары из дней < current_day; повтор пары из прошлого — валидная история."""
    device = device or get_device()
    qids = rows["qid"].to_numpy(np.int64)
    tids = rows["tid"].to_numpy(np.int64)
    X = np.concatenate([np.asarray(Q[qids], dtype=np.float32),
                        np.asarray(T[tids], dtype=np.float32)], axis=1)
    X = _l2_normalize(X)
    f = _knn_aggregate(X, pool, None, k, current_day, device, "knn_pair")
    return {key: f[key] for key in SEM_FEATURES if key in f}


class PairHead(nn.Module):
    def __init__(self, dim: int, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(4 * dim),
            nn.Linear(4 * dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def pair_features(Q, T, qid, tid, device=None):
    q = np.asarray(Q[qid], dtype=np.float32)
    t = np.asarray(T[tid], dtype=np.float32)
    x = np.concatenate([q, t, q * t, np.abs(q - t)], axis=1)
    return torch.from_numpy(x).to(device) if device is not None else x


def prepare_head_data(train: pd.DataFrame, hard_neg: pd.DataFrame, fold: int):
    """Позитивы/негативы только из дней < fold (для fold=9 — весь train)."""
    src = train if fold == 9 else train[train["day"] < fold]
    pos = src[src["target"] > 0][["qid", "tid", "target"]].copy()
    pos = pos.sort_values("target", ascending=False).drop_duplicates(["qid", "tid"])
    neg = hard_neg[hard_neg["fold"] == fold][["qid", "tid"]].drop_duplicates()
    pos["label"] = 1.0
    pos["weight"] = np.where(pos["target"].to_numpy() >= 3, 2.0, 1.0).astype(np.float32)
    neg["label"] = 0.0
    neg["weight"] = 1.0
    data = pd.concat([pos[["qid", "tid", "label", "weight"]],
                      neg[["qid", "tid", "label", "weight"]]], ignore_index=True)
    return (data["qid"].to_numpy(np.int64), data["tid"].to_numpy(np.int64),
            data["label"].to_numpy(np.float32), data["weight"].to_numpy(np.float32))


def train_pair_head(Q, T, qid, tid, y, w, dim: int, device=None,
                    epochs: int = 2, batch: int = 4096, lr: float = 1e-3,
                    seed: int = 42, verbose: bool = True) -> PairHead:
    device = device or get_device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PairHead(dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    yt = torch.from_numpy(np.asarray(y, dtype=np.float32)).to(device)
    wt = torch.from_numpy(np.asarray(w, dtype=np.float32)).to(device)
    n = len(qid)
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        perm = rng.permutation(n)
        total, seen = 0.0, 0
        for start in range(0, n, batch):
            bi = perm[start:start + batch]
            x = pair_features(Q, T, qid[bi], tid[bi], device)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, yt[bi], weight=wt[bi])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach().item() * len(bi)
            seen += len(bi)
        if verbose:
            log(f"head fold/epoch {epoch + 1}: loss={total / max(seen, 1):.4f}")
    return model


@torch.no_grad()
def predict_head(model: PairHead, Q, T, qid, tid, device=None,
                 chunk: int = 50_000) -> np.ndarray:
    device = device or get_device()
    model.eval()
    out = np.empty(len(qid), dtype=np.float32)
    for start in range(0, len(qid), chunk):
        end = min(start + chunk, len(qid))
        x = pair_features(Q, T, qid[start:end], tid[start:end], device)
        out[start:end] = torch.sigmoid(model(x)).cpu().numpy()
    return out


def build_features_for_frame(rows: pd.DataFrame, Q, T, train: pd.DataFrame,
                             day_limit: int, current_day: int, head_fold: int,
                             head_models: dict, device, k: int = 20,
                             has_pool: bool = True) -> pd.DataFrame:
    """Собрать sem-признаки для одного дня (rows)."""
    rows = rows.reset_index(drop=True).copy()
    qid = rows["qid"].to_numpy(np.int64)
    tid = rows["tid"].to_numpy(np.int64)
    cos = pair_cosine(Q, T, qid, tid, device=device)
    out = pd.DataFrame({
        "search_id": rows["search_id"].to_numpy(),
        "item_id": rows["item_id"].to_numpy(),
        "day": rows["day"].to_numpy(np.int8),
        "sem_qt_cos": cos,
    })
    if has_pool:
        pool_item = build_item_pool(train, T, day_limit)
        pool_pair = build_pair_pool(train, Q, T, day_limit)
        if pool_item is not None:
            for col, vals in knn_item_features(rows, T, pool_item, k=k,
                                               current_day=current_day, device=device).items():
                out[col] = vals
        if pool_pair is not None:
            for col, vals in knn_pair_features(rows, Q, T, pool_pair, k=k,
                                               current_day=current_day, device=device).items():
                out[col] = vals
        out["sem_has_pool"] = float(any(col.startswith(("knn_item_", "knn_pair_"))
                                        for col in out.columns))
    else:
        out["sem_has_pool"] = 0.0

    if head_fold in head_models:
        out["sem_head_score"] = predict_head(head_models[head_fold], Q, T, qid, tid, device)
    else:
        out["sem_head_score"] = cos
    out["sem_qt_cos_pct"] = group_pct(out["sem_qt_cos"], out["search_id"])
    out["sem_qt_cos_z"] = group_z(out["sem_qt_cos"], out["search_id"])
    out["sem_qt_cos_maxdiff"] = group_maxdiff(out["sem_qt_cos"], out["search_id"])
    out["sem_head_pct"] = group_pct(out["sem_head_score"], out["search_id"])
    out["sem_head_z"] = group_z(out["sem_head_score"], out["search_id"])
    for c in SEM_FEATURES:
        if c not in out.columns:
            out[c] = np.nan
    return out[["search_id", "item_id", "day"] + SEM_FEATURES]


def pilot_metrics(feats: pd.DataFrame, pairs: pd.DataFrame,
                  candidates: dict[int, pd.DataFrame]) -> dict:
    """AUC семантических признаков и корреляция с ccos (merge по ключам)."""
    from sklearn.metrics import roc_auc_score
    out = {}
    d = pairs.merge(feats, on=["search_id", "item_id", "day"], how="inner")
    y = (d["target"].to_numpy() > 0).astype(np.int8)
    for col in ("sem_qt_cos", "sem_head_score"):
        if col in d:
            s = d[col].to_numpy(dtype=np.float64)
            m = np.isfinite(s)
            if m.sum() > 10 and len(np.unique(y[m])) > 1:
                out[f"auc_all_{col}"] = float(roc_auc_score(y[m], s[m]))
    if "sem_qt_cos" in d:
        m = np.isfinite(d["sem_qt_cos"].to_numpy()) & np.isfinite(d["ccos"].to_numpy())
        if m.sum() > 1:
            out["corr_cos_ccos"] = float(np.corrcoef(d["sem_qt_cos"].to_numpy()[m],
                                                     d["ccos"].to_numpy()[m])[0, 1])
    for day, cand in candidates.items():
        if day not in (3, 4):
            continue
        f = feats[feats["day"] == day]
        m = cand.merge(f, on=["search_id", "item_id"], how="left", suffixes=("", "_f"))
        top = m[m["rank"] <= 10]
        yy = (top["target"].to_numpy() > 0).astype(np.int8)
        for col in ("sem_qt_cos", "sem_head_score"):
            s = top[col].to_numpy(dtype=np.float64) if col in top else np.zeros(len(top))
            ok = np.isfinite(s) & (s != 0)
            if ok.sum() > 10 and len(np.unique(yy[ok])) > 1:
                out[f"auc_top10_d{day}_{col}"] = float(roc_auc_score(yy[ok], s[ok]))
    return out
