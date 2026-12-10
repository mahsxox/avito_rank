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
from .features import (
    CATEGORICAL_FEATURES, FEATURES, FEATURES_AB, build_features, fit_text_models,
    global_text_stats,
)
from .metrics import ndcg_at, ndcg_per_query
from .models import (
    ENSEMBLE, ENSEMBLE_WEIGHTS, MODELS, XENDCG_PARAMS, XENDCG_PARAMS_2,
    predict, rank_avg, train_generic, train_model,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _paths(art: str, feature_set: str = "v1") -> dict:
    art = Path(art)
    art.mkdir(parents=True, exist_ok=True)
    suffix = "" if feature_set == "v1" else f"_{feature_set}"
    return {
        "art": art,
        "train": art / f"train_features{suffix}.parquet",
        "test": art / f"test_features{suffix}.parquet",
        "meta": art / f"meta{suffix}.json",
        "results": art / f"results{suffix}.csv",
        "models": art / "models",
        "val_pred": art / f"val_predictions{suffix}.npz",
    }


def prepare_features(data_dir: str, art: str, force: bool = False,
                     feature_set: str = "v1") -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = _paths(art, feature_set)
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
    # Категориальные колонки оставляем целыми, остальные — float32.
    for c in FEATURES_AB:
        if c not in tr.columns:
            continue
        dtype = np.int32 if c in CATEGORICAL_FEATURES else np.float32
        tr[c] = tr[c].astype(dtype)
        te[c] = te[c].astype(dtype)
    _log(f"сохраняю признаки: {paths['train']}")
    tr.to_parquet(paths["train"], index=False)
    te.to_parquet(paths["test"], index=False)
    paths["meta"].write_text(
        json.dumps({"prior": prior, "features": FEATURES_AB, "feature_set": feature_set},
                   ensure_ascii=False),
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
                   rounds: int = 2500, tune_weights: bool = False) -> pd.DataFrame:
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

    # Веса фиксированы заранее по трём дням (d4/d3/d2). Подбор весов под один
    # отложенный день переобучается: на дне 2 такие веса проигрывали равным.
    weights = [ENSEMBLE_WEIGHTS.get(n, 0.0) for n in ENSEMBLE]
    score = rank_avg(valid["search_id"], [preds[n] for n in ENSEMBLE], weights)
    fixed = ndcg_at(valid, score)
    rows.append({"method": "ensemble", "ndcg@10": fixed, "best_iter": 0,
                 "weights": json.dumps(weights)})
    _log(f"ensemble {weights}: NDCG@10 = {fixed:.4f}")

    equal = ndcg_at(valid, rank_avg(valid["search_id"], [preds[n] for n in ENSEMBLE]))
    rows.append({"method": "ensemble_equal", "ndcg@10": equal, "best_iter": 0})
    _log(f"ensemble equal: NDCG@10 = {equal:.4f}")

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
    return {"xendcg": 700, "xendcg2": 700, "click": 500}.get(name, 700)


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


def run_submit_custom(data_dir: str, art: str, feature_set: str, features: list[str],
                      out: str = "submission.csv", rounds: tuple[int, int] = (700, 700),
                      recency_tau: float | None = None,
                      categorical_features: list[str] | None = None,
                      pack: bool = True) -> pd.DataFrame:
    """Сабмит двумя seed'ами XENDCG на произвольном наборе признаков (v3)."""
    tr, te = prepare_features(data_dir, art, feature_set=feature_set)
    _log(f"кастомный сабмит: {len(tr):,} строк train, признаки={len(features)}, "
         f"rounds={rounds}, tau={recency_tau}")
    preds = []
    for i, (params, n) in enumerate(zip((XENDCG_PARAMS, XENDCG_PARAMS_2), rounds)):
        _log(f"обучаю seed {i + 1}: {n} деревьев")
        model = train_generic(tr, None, params, features=features, kind="rank",
                              rounds=n, recency_tau=recency_tau,
                              categorical_features=categorical_features)
        preds.append(predict(model, te))
    score = rank_avg(te["search_id"], preds, [0.5, 0.5])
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
    out_df.to_csv(out_path, index=False, lineterminator="\n")
    _log(f"сохранено {out_path}: {len(out_df):,} строк")

    if pack:
        packed = out_path.with_name("submission-top10.txt")
        packed.unlink(missing_ok=True)
        script = Path(data_dir) / "pack_submission.py"
        cmd = ["python", str(script), str(out_path),
               "--candidates", str(Path(data_dir) / "test.csv.gz"),
               "--output", str(packed)]
        _log("упаковываю: " + " ".join(cmd))
        subprocess.run(cmd, check=True)
        raw = packed.read_bytes().replace(b"\r\n", b"\n")
        packed.write_bytes(raw)
    return out_df
