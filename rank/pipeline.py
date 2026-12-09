"""Сборка признаков, валидация и сабмит."""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .features import FEATURES, build_features, fit_text_models, global_text_stats
from .metrics import ndcg_at, ndcg_per_query
from .models import ENSEMBLE, MODELS, predict, rank_avg, train_model


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _paths(art: str) -> dict:
    art = Path(art)
    art.mkdir(parents=True, exist_ok=True)
    return {
        "art": art,
        "train": art / "train_features.parquet",
        "test": art / "test_features.parquet",
        "meta": art / "meta.json",
        "results": art / "results.csv",
        "models": art / "models",
        "val_pred": art / "val_predictions.npz",
    }


def prepare_features(data_dir: str, art: str, force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = _paths(art)
    if not force and paths["train"].exists() and paths["test"].exists():
        _log(f"читаю кэш признаков: {paths['train']}")
        return pd.read_parquet(paths["train"]), pd.read_parquet(paths["test"])

    t0 = time.time()
    _log("читаю train/test")
    train = data.load_train(data_dir)
    test = data.load_test(data_dir)
    _log(f"train={len(train):,} test={len(test):,}; учу текстовые словари")
    models = fit_text_models(train, test)
    stats = global_text_stats(train, test)
    prior = float(train["target"].mean())
    _log(f"текстовые словари готовы ({time.time() - t0:.0f} c), считаю признаки train")
    tr_feat = build_features(train, models, stats, source=train, prior=prior, with_history=True)
    _log(f"train признаки готовы ({time.time() - t0:.0f} c), считаю признаки test")
    te_feat = build_features(test, models, stats, source=train, prior=prior, with_history=True)

    tr = pd.concat([train[["search_id", "item_id", "day", "target"]].reset_index(drop=True),
                    tr_feat.reset_index(drop=True)], axis=1)
    te = pd.concat([test[["search_id", "item_id", "day"]].reset_index(drop=True),
                    te_feat.reset_index(drop=True)], axis=1)
    for c in FEATURES:
        tr[c] = tr[c].astype(np.float32)
        te[c] = te[c].astype(np.float32)
    _log(f"сохраняю признаки: {paths['train']}")
    tr.to_parquet(paths["train"], index=False)
    te.to_parquet(paths["test"], index=False)
    paths["meta"].write_text(json.dumps({"prior": prior, "features": FEATURES}, ensure_ascii=False),
                             encoding="utf-8")
    _log(f"готово за {time.time() - t0:.0f} c")
    return tr, te


def _weights_grid(n: int = 3, step: float = 0.1) -> list[tuple[float, ...]]:
    out = []
    steps = int(round(1 / step))
    for i in range(steps + 1):
        for j in range(steps + 1 - i):
            k = steps - i - j
            out.append((i / steps, j / steps, k / steps))
    return out


def run_validation(data_dir: str, art: str, val_day: int = 4,
                   rounds: int = 2500, tune_weights: bool = True) -> pd.DataFrame:
    paths = _paths(art)
    tr_all, _ = prepare_features(data_dir, art)
    train = tr_all[tr_all["day"] < val_day].reset_index(drop=True)
    valid = tr_all[tr_all["day"] == val_day].reset_index(drop=True)
    _log(f"валидация: train={len(train):,} (дни < {val_day}), valid={len(valid):,} (день {val_day})")

    rows, preds, best_iter = [], {}, {}
    base = ndcg_at(valid, valid["pctr"].to_numpy())
    rows.append({"method": "pctr", "ndcg@10": base, "best_iter": 0})
    _log(f"pctr baseline NDCG@10 = {base:.4f}")

    for name in ENSEMBLE:
        _log(f"обучаю {name}")
        model = train_model(name, train, valid, rounds=rounds)
        pred = predict(model, valid)
        preds[name] = pred
        best_iter[name] = int(model.best_iteration or rounds)
        sc = ndcg_at(valid, pred)
        rows.append({"method": name, "ndcg@10": sc, "best_iter": best_iter[name]})
        _log(f"{name}: NDCG@10 = {sc:.4f}, best_iter={best_iter[name]}")
        paths["models"].mkdir(parents=True, exist_ok=True)
        with open(paths["models"] / f"val_{name}.pkl", "wb") as f:
            pickle.dump(model, f)

    score = rank_avg(valid["search_id"], [preds[n] for n in ENSEMBLE])
    equal = ndcg_at(valid, score)
    rows.append({"method": "ensemble_equal", "ndcg@10": equal, "best_iter": 0})
    _log(f"ensemble equal: NDCG@10 = {equal:.4f}")

    weights = [1.0 / len(ENSEMBLE)] * len(ENSEMBLE)
    best_score = equal
    if tune_weights:
        for w in _weights_grid(len(ENSEMBLE)):
            s = ndcg_at(valid, rank_avg(valid["search_id"], [preds[n] for n in ENSEMBLE], list(w)))
            if s > best_score + 1e-5:
                best_score, weights = s, list(w)
        rows.append({"method": "ensemble_tuned", "ndcg@10": best_score,
                     "best_iter": 0, "weights": json.dumps(weights)})
        _log(f"ensemble tuned: NDCG@10 = {best_score:.4f}, weights={weights}")

    res = pd.DataFrame(rows).sort_values("ndcg@10", ascending=False)
    res.to_csv(paths["results"], index=False)
    np.savez_compressed(paths["val_pred"], **{n: preds[n] for n in preds},
                        search_id=valid["search_id"].to_numpy(),
                        item_id=valid["item_id"].to_numpy(),
                        target=valid["target"].to_numpy())
    meta = {"val_day": val_day, "best_iter": best_iter, "weights": weights,
            "ndcg": {r["method"]: float(r["ndcg@10"]) for r in rows}}
    paths["meta"].write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n=== VALIDATION ===")
    print(res.to_string(index=False))
    print(f"\nсохранено: {paths['results']}")
    return res


def _rounds_for_final(name: str, meta: dict) -> int:
    best = meta.get("best_iter", {}).get(name)
    if best:
        return max(int(best * 1.15) + 20, 50)
    return {"xendcg": 700, "xendcg2": 700, "click": 500}[name]


def run_submit(data_dir: str, art: str, out: str = "submission.csv",
               pack: bool = True, reuse: bool = False) -> pd.DataFrame:
    paths = _paths(art)
    tr, te = prepare_features(data_dir, art)
    meta = json.loads(paths["meta"].read_text(encoding="utf-8")) if paths["meta"].exists() else {}
    weights = meta.get("weights") or [1.0 / len(ENSEMBLE)] * len(ENSEMBLE)
    paths["models"].mkdir(parents=True, exist_ok=True)
    _log(f"финальное обучение на всех {len(tr):,} строках, веса ансамбля={weights}")

    preds = {}
    for name in ENSEMBLE:
        model_path = paths["models"] / f"final_{name}.pkl"
        if reuse and model_path.exists():
            _log(f"читаю {model_path}")
            with open(model_path, "rb") as f:
                model = pickle.load(f)
        else:
            n = _rounds_for_final(name, meta)
            _log(f"обучаю {name}: {n} деревьев")
            model = train_model(name, tr, None, rounds=n)
            with open(model_path, "wb") as f:
                pickle.dump(model, f)
        preds[name] = predict(model, te)
        _log(f"{name} предсказан, диапазон [{preds[name].min():.4f}, {preds[name].max():.4f}]")

    score = rank_avg(te["search_id"], [preds[n] for n in ENSEMBLE], weights)
    if not np.isfinite(score).all():
        raise ValueError("в итоговом score есть NaN/inf")

    sub = te[["search_id", "item_id"]].copy()
    sub["score"] = score
    sample = data.load_sample(data_dir)
    data.check_keys(te, sample)
    out_df = sample[["search_id", "item_id"]].merge(
        sub, on=["search_id", "item_id"], how="left", validate="one_to_one", sort=False)
    if out_df["score"].isna().any():
        raise ValueError("не всем парам из sample_submission достался score")
    out_path = Path(out)
    # На Windows pandas по умолчанию пишет \r\n; \r может прилипнуть к последнему
    # item_id при чтении. Явно используем \n.
    out_df.to_csv(out_path, index=False, lineterminator="\n")
    _log(f"сохранено {out_path}: {len(out_df):,} строк")

    if pack:
        packed = out_path.with_name("submission-top10.txt")
        packed.unlink(missing_ok=True)  # pack_submission открывает файл в режиме "x"
        script = Path(data_dir) / "pack_submission.py"
        cmd = ["python", str(script), str(out_path),
               "--candidates", str(Path(data_dir) / "test.csv.gz"),
               "--output", str(packed)]
        _log("упаковываю: " + " ".join(cmd))
        subprocess.run(cmd, check=True)
        # pack_submission.py пишет в текстовом режиме, и на Windows строки
        # получаются \r\n. Приводим к \n, как в эталонном packed_sample_submission.csv.
        raw = packed.read_bytes().replace(b"\r\n", b"\n")
        packed.write_bytes(raw)
    return out_df
