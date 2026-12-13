"""Phase 15: сборка сабмита с семантическими признаками be_cos.

Кандидат = ансамбль percentile-рангов 6 моделей (3 набора признаков x 2 сида):
  raw  : +be_cos                      (сырой косинус)
  gpct : +be_pct                      (перцентиль внутри дня)
  rel  : +be_cos_pct/z/maxdiff        (внутри выдачи)

Локальные дельты (fold 3/4, vs two_seeds): combo6 d3 +0.00301, d4 +0.00110.

Обучаем на всех train-днях (0-4), предсказываем test, пишем
`submission-sem.csv` и `submission-sem-top10.txt`. Текущий
`submission-top10.txt` НЕ перезаписывается.

Требует artifacts/colab/be_cos_test.parquet (полное покрытие test_pairs).
"""
from __future__ import annotations

import argparse
import gc
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from rank.features import FEATURES
from rank.models import (XENDCG_PARAMS, XENDCG_PARAMS_2, predict, rank_avg,
                         train_generic)

ART = Path("artifacts")
COLAB = ART / "colab"
DATA = Path("data")
SAVE = ART / "phase15"

# наборы признаков и лучшие итерации на fold 3 (день-прокси платформы)
CONFIGS: dict[str, tuple[list[str], tuple[int, int]]] = {
    "raw": (["be_cos"], (438, 417)),
    "gpct": (["be_pct"], (582, 351)),
    "rel": (["be_cos_pct", "be_cos_z", "be_cos_maxdiff"], (450, 350)),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def add_semantic(df: pd.DataFrame, col: str = "be_cos") -> pd.DataFrame:
    df["be_pct"] = df.groupby("day", sort=False)[col].rank(pct=True).astype(np.float32)
    g = df.groupby("search_id", sort=False)[col]
    df["be_cos_pct"] = g.rank(pct=True, method="average").astype(np.float32)
    mean = g.transform("mean")
    std = g.transform("std").replace(0, np.nan)
    df["be_cos_z"] = ((df[col] - mean) / std).fillna(0).astype(np.float32)
    df["be_cos_maxdiff"] = (df[col] - g.transform("max")).astype(np.float32)
    del g, mean, std
    return df


def _be_indexed(files: list[Path]) -> pd.Series:
    """be_cos как Series по MultiIndex (search_id,item_id,day) без merge-копий."""
    parts = [pd.read_parquet(p) for p in files]
    bc = pd.concat(parts, ignore_index=True).drop_duplicates(
        subset=["search_id", "item_id", "day"], keep="last")
    mi = pd.MultiIndex.from_arrays([
        bc["search_id"].to_numpy(),
        bc["item_id"].to_numpy(),
        bc["day"].to_numpy().astype(np.int16),
    ])
    s = pd.Series(bc["be_cos"].to_numpy(dtype=np.float32), index=mi)
    del bc, mi, parts
    gc.collect()
    return s


def load_train(be_files: list[Path] | None = None) -> pd.DataFrame:
    be_files = be_files or [COLAB / "be_cos_train.parquet", COLAB / "be_cos_d4.parquet"]
    be = _be_indexed(be_files)
    tr = pd.read_parquet(ART / "train_features.parquet")
    tri = pd.MultiIndex.from_arrays([
        tr["search_id"].to_numpy(),
        tr["item_id"].to_numpy(),
        tr["day"].to_numpy().astype(np.int16),
    ])
    tr["be_cos"] = be.reindex(tri).to_numpy()
    del tri, be
    gc.collect()
    cov = float(np.isfinite(tr["be_cos"].to_numpy()).mean())
    log(f"train: {tr.shape}, be_cos coverage={cov:.4f}")
    if cov < 1.0:
        raise SystemExit(f"be_cos coverage train < 1: {cov:.4f}")

    tr = add_semantic(tr, "be_cos")
    # Для обучения item_id не нужен; строковый search_id заменяем на int-коды,
    # чтобы сэкономить ~0.7 ГБ и ускорить группировку.
    tr.drop(columns=["item_id", "day"], inplace=True)
    tr["search_id"] = pd.factorize(tr["search_id"])[0].astype(np.int32)
    gc.collect()
    log(f"train ready: {tr.shape}, RAM ~{tr.memory_usage(deep=True).sum() / 1e9:.2f} ГБ")
    return tr


def load_test(be_file: Path | None = None) -> pd.DataFrame:
    te = pd.read_parquet(ART / "test_features.parquet")
    bc = pd.read_parquet(be_file or (COLAB / "be_cos_test.parquet"))
    if "day" not in bc.columns:
        # file has no day: используем день test из test_features
        day = te[["search_id", "day"]].drop_duplicates("search_id")
        bc = bc.merge(day, on="search_id", how="left")
    te = te.merge(bc[["search_id", "item_id", "be_cos", "day"]],
                  on=["search_id", "item_id", "day"], how="left", copy=False)
    del bc
    gc.collect()
    cov = te["be_cos"].notna().mean()
    log(f"test: {te.shape}, be_cos coverage={cov:.4f}")
    if cov < 1.0:
        n = int(te["be_cos"].isna().sum())
        raise SystemExit(f"be_cos coverage test < 1: {cov:.4f} (NaN={n:,}). "
                         f"Нужен be_cos_test из test_pairs (не cand_test).")
    return add_semantic(te, "be_cos")


def _model_paths(tag: str) -> list[tuple[str, int, list[str], Path, Path]]:
    out = []
    for name, (extra, iters) in CONFIGS.items():
        feats = list(FEATURES) + extra
        for seed, n in enumerate(iters):
            out.append((name, seed, feats,
                        SAVE / f"{tag}_{name}_s{seed}.txt",
                        SAVE / f"{tag}_{name}_s{seed}.npy"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="sem")
    ap.add_argument("--out", default="submissions/submission-sem.csv")
    ap.add_argument("--be-train", action="append", default=None,
                    help="be_cos parquet для train (можно несколько; по умолчанию "
                         "be_cos_train + be_cos_d4, fold-3 энкодер)")
    ap.add_argument("--be-test", default=None,
                    help="be_cos parquet для test (по умолчанию be_cos_test, fold-3)")
    args = ap.parse_args()

    be_train = [Path(p) for p in args.be_train] if args.be_train else None
    be_test = Path(args.be_test) if args.be_test else None

    SAVE.mkdir(parents=True, exist_ok=True)
    jobs = _model_paths(args.tag)

    # --- фаза 1: обучение (train в памяти, test ещё нет) ---
    need_train = any(not mp.exists() for _, _, _, mp, _ in jobs)
    tr = load_train(be_train) if need_train else None
    if tr is not None:
        for name, seed, feats, mp, _ in jobs:
            if mp.exists():
                log(f"skip train {name} s{seed}: {mp.name} есть")
                continue
            _, iters = CONFIGS[name]
            rounds = int(iters[seed] * 1.15) + 20
            log(f"train {name} s{seed}: {rounds} деревьев, {len(feats)} признаков")
            m = train_generic(tr, None, XENDCG_PARAMS if seed == 0 else XENDCG_PARAMS_2,
                              features=feats, kind="rank", rounds=rounds)
            m.save_model(str(mp))
            log(f"  сохранён {mp.name}")
            del m
            gc.collect()
        del tr
        gc.collect()

    # --- фаза 2: предсказания на test ---
    te = load_test(be_test)
    preds: list[np.ndarray] = []
    for name, seed, feats, mp, key in jobs:
        if key.exists():
            p = np.load(key).astype(np.float32)
            log(f"skip pred {name} s{seed}: {key.name} есть")
        else:
            import lightgbm as lgb
            m = lgb.Booster(model_file=str(mp))
            p = predict(m, te, feats).astype(np.float32)
            np.save(key, p)
            log(f"  {name} s{seed}: pred range [{p.min():.4f}, {p.max():.4f}]")
            del m
        preds.append(p)

    score = rank_avg(te["search_id"], preds, [1.0 / len(preds)] * len(preds))
    if not np.isfinite(score).all():
        raise SystemExit("в score есть NaN/inf")

    sub = te[["search_id", "item_id"]].copy()
    sub["score"] = score
    sample = pd.read_csv(DATA / "sample_submission.csv",
                         usecols=["search_id", "item_id"], dtype=str)
    out = sample.merge(sub, on=["search_id", "item_id"], how="left",
                       validate="one_to_one", sort=False)
    if out["score"].isna().any():
        raise SystemExit(f"не всем парам достался score: {int(out['score'].isna().sum())}")
    if len(out) != 979_632:
        raise SystemExit(f"ожидалось 979632 строк, получено {len(out)}")

    out_path = Path(args.out)
    out.to_csv(out_path, index=False, lineterminator="\n")
    log(f"сохранено {out_path}: {len(out):,} строк")

    packed = out_path.with_name(out_path.stem + "-top10.txt")
    packed.unlink(missing_ok=True)
    cmd = [sys.executable, str(DATA / "pack_submission.py"), str(out_path),
           "--candidates", str(DATA / "test.csv.gz"), "--output", str(packed)]
    log("упаковка: " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    packed.write_bytes(packed.read_bytes().replace(b"\r\n", b"\n"))
    log(f"готово: {packed} ({packed.stat().st_size:,} байт)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
