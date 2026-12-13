"""Проверка скачанных из Colab артефактов перед локальным phase8.

  python colab/check_outputs.py --dir artifacts/colab --bundle colab_bundle
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rank.semantic import SEM_FEATURES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="artifacts/colab")
    ap.add_argument("--bundle", default="colab_bundle")
    ap.add_argument("--art", default="artifacts")
    a = ap.parse_args()
    out = Path(a.dir)
    bundle = Path(a.bundle)
    errs: list[str] = []

    def check(cond, msg):
        if not cond:
            errs.append(msg)

    tr = pd.read_parquet(Path(a.art) / "train_features.parquet",
                         columns=["search_id", "item_id", "day"])
    te = pd.read_parquet(Path(a.art) / "test_features.parquet",
                         columns=["search_id", "item_id", "day"])
    for name, base in (("sem_features_train.parquet", tr),
                       ("sem_features_test.parquet", te)):
        p = out / name
        check(p.exists(), f"нет {p}")
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        check(len(df) == len(base), f"{name}: строк {len(df)} != {len(base)}")
        missing = [c for c in SEM_FEATURES if c not in df.columns]
        check(not missing, f"{name}: нет колонок {missing}")
        keys = [c for c in ("search_id", "item_id", "day") if c in df.columns]
        check(not df.duplicated(keys).any(), f"{name}: дубли по ключам")
        if len(df) == len(base):
            same = (df["search_id"].astype(str).to_numpy() ==
                    base["search_id"].astype(str).to_numpy()).all() and \
                   (df["item_id"].astype(str).to_numpy() ==
                    base["item_id"].astype(str).to_numpy()).all()
            print(f"{name}: порядок строк {'совпадает' if same else 'НЕ совпадает (будет merge)'}")
        if "sem_qt_cos" in df.columns:
            cos = df["sem_qt_cos"].to_numpy()
            check(np.isfinite(cos).mean() > 0.99, f"{name}: слишком много NaN в sem_qt_cos")
            print(f"{name}: {len(df):,} строк, sem_qt_cos mean={np.nanmean(cos):.4f}, "
                  f"nan={np.isnan(cos).mean():.3%}")

    for name in ("d2", "d3", "d4", "test"):
        p = out / f"ce_scores_{name}.parquet"
        if not p.exists():
            print(f"нет {p} (этап B ещё не готов)")
            continue
        ce = pd.read_parquet(p)
        cand = pd.read_parquet(bundle / "candidates" / f"cand_{name}.parquet",
                               columns=["search_id", "item_id"])
        check(len(ce) == len(cand), f"ce_scores_{name}: строк {len(ce)} != кандидатов {len(cand)}")
        check(not ce.duplicated(["search_id", "item_id"]).any(),
              f"ce_scores_{name}: дубли")
        check(np.isfinite(ce["ce_score"].to_numpy()).all(),
              f"ce_scores_{name}: NaN/inf в score")
        print(f"ce_scores_{name}: {len(ce):,} строк")

    pilot = out / "metrics_pilot.json"
    if pilot.exists():
        print("pilot:", json.dumps(json.loads(pilot.read_text(encoding="utf-8")),
                                   ensure_ascii=False))

    if errs:
        print("\nОШИБКИ:")
        for e in errs:
            print(" -", e)
        raise SystemExit(1)
    print("\nOK: артефакты Colab готовы")


if __name__ == "__main__":
    main()
