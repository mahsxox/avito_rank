"""
Phase 8: семантические признаки из Colab + два seed'а XENDCG.

  python experiments/phase8.py --sem artifacts/colab/sem_features_train.parquet \
                   --test-sem artifacts/colab/sem_features_test.parquet \
                   --days 4 2 3

Гейт: d4 >= +0.002, d2 >= 0, d3 >= -0.002 (d3 — только sanity).
Сабмит: python experiments/phase8.py ... --submit --out submission_sem.csv
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank import data
from rank.features import FEATURES
from rank.metrics import ndcg_at, ndcg_per_query
from rank.models import XENDCG_PARAMS, XENDCG_PARAMS_2, predict, rank_avg, train_generic
from rank.semantic import SEM_FEATURES, merge_semantic

ART = Path("artifacts")
OUT = ART / "phase8"
BOOT = 5000
COS_COLS = ["sem_qt_cos", "sem_qt_cos_pct", "sem_qt_cos_z", "sem_qt_cos_maxdiff"]
HEAD_COLS = COS_COLS + ["sem_head_score", "sem_head_pct", "sem_head_z"]
SEM_MODES = {
    "cos": COS_COLS,
    "head": HEAD_COLS,
    "knn": SEM_FEATURES,
    "full": SEM_FEATURES,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def paired_bootstrap(cur: pd.Series, cand: pd.Series, seed: int = 42) -> dict:
    idx = cur.index.intersection(cand.index)
    a = cur.loc[idx].to_numpy(dtype=np.float64)
    b = cand.loc[idx].to_numpy(dtype=np.float64)
    d = b - a
    n = len(d)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(0, BOOT, 500):
        take = rng.integers(0, n, size=(min(500, BOOT - len(vals)), n))
        vals.append(d[take].mean(axis=1))
    vals = np.concatenate(vals)
    return {
        "delta": float(d.mean()),
        "se": float(d.std(ddof=1) / np.sqrt(n)),
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
        "p_win": float((vals > 0).mean()),
    }


def load_current(day: int, valid: pd.DataFrame) -> np.ndarray | None:
    paths = [ART / "phase5" / f"xendcg_d{day}.npy",
             ART / "phase5" / f"xendcg2_d{day}.npy"]
    if not all(p.exists() for p in paths):
        return None
    a, b = (np.load(p) for p in paths)
    if len(a) != len(valid):
        log(f"день {day}: phase5 длина {len(a)} != {len(valid)}")
        return None
    return rank_avg(valid["search_id"], [a, b], [0.5, 0.5])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--sem", default=str(ART / "colab" / "sem_features_train.parquet"))
    ap.add_argument("--test-sem", default=str(ART / "colab" / "sem_features_test.parquet"))
    ap.add_argument("--sem-mode", choices=["full", "knn", "head", "cos"],
                    default="full", help="какие sem-признаки добавлять")
    ap.add_argument("--days", type=int, nargs="+", default=[4, 2, 3])
    ap.add_argument("--rounds", type=int, default=2500)
    ap.add_argument("--early-stopping", type=int, default=150)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--out", default="submissions/submission_sem.csv")
    ap.add_argument("--no-pack", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    log("читаю базовые признаки v1")
    need = list(dict.fromkeys(["search_id", "item_id", "day", "target"] + FEATURES))
    base = pd.read_parquet(Path(a.art) / "train_features.parquet", columns=need)
    for c in FEATURES:
        base[c] = base[c].astype(np.float32)
    sem = pd.read_parquet(a.sem)
    sem = sem[["search_id", "item_id", "day"] + SEM_FEATURES]
    log(f"base={len(base):,}, sem={len(sem):,}")
    tr_all = merge_semantic(base, sem)
    del sem, base
    sem_cols = [c for c in SEM_MODES[a.sem_mode] if c in tr_all.columns]
    feats = list(dict.fromkeys(FEATURES + sem_cols))
    log(f"итого признаков: {len(feats)} (sem-режим {a.sem_mode}: {len(sem_cols)})")

    res_path = OUT / "results.csv"
    rows = pd.read_csv(res_path).to_dict("records") if res_path.exists() else []
    best_iter: dict[int, dict[str, int]] = {}

    for day in a.days:
        train = tr_all[tr_all["day"] < day].reset_index(drop=True)
        valid = tr_all[tr_all["day"] == day].reset_index(drop=True)
        if train.empty or valid.empty:
            log(f"день {day}: пустой split, пропускаю")
            continue
        current = load_current(day, valid)
        cur_pq = ndcg_per_query(valid, current) if current is not None else None
        if current is not None:
            log(f"--- день {day}: train={len(train):,}, valid={len(valid):,}, "
                f"current={ndcg_at(valid, current):.4f} ---")
        else:
            log(f"--- день {day}: train={len(train):,}, valid={len(valid):,} ---")

        preds, iters = [], {}
        for seed_name, params in (("s42", XENDCG_PARAMS), ("s7", XENDCG_PARAMS_2)):
            t0 = time.time()
            model = train_generic(train, valid, params, features=feats, kind="rank",
                                  rounds=a.rounds, early_stopping=a.early_stopping)
            preds.append(predict(model, valid))
            iters[seed_name] = int(model.best_iteration or 0)
            log(f"день {day}/{seed_name}: ndcg={ndcg_at(valid, preds[-1]):.4f} "
                f"iter={iters[seed_name]} ({time.time() - t0:.0f} c)")
        best_iter[day] = iters
        pred = rank_avg(valid["search_id"], preds, [0.5, 0.5])
        np.save(OUT / f"sem_d{day}.npy", pred.astype(np.float32))
        sc = float(ndcg_at(valid, pred))
        config = f"sem_{a.sem_mode}"
        row = {"day": day, "config": config, "ndcg@10": sc,
               "iters": json.dumps(iters), "n_features": len(feats)}
        if cur_pq is not None:
            stat = paired_bootstrap(cur_pq, ndcg_per_query(valid, pred))
            row.update(stat)
            log(f"день {day}: sem={sc:.4f}  d={stat['delta']:+.4f} "
                f"[{stat['ci_low']:+.4f},{stat['ci_high']:+.4f}] p_win={stat['p_win']:.2f}")
        rows = [r for r in rows if not (int(r["day"]) == day and r["config"] == config)]
        rows.append(row)
        pd.DataFrame(rows).to_csv(res_path, index=False)

    tab = pd.DataFrame(rows)
    if not tab.empty:
        print("\n=== PHASE 8 ===")
        print(tab[["day", "config", "ndcg@10", "delta", "ci_low", "ci_high", "p_win"]]
              .round(4).sort_values("day").to_string(index=False))
        gate = {}
        cur = tab[tab["config"] == config]
        for day in (4, 2, 3):
            g = cur[cur["day"] == day]
            if len(g):
                gate[day] = float(g["delta"].iloc[0])
        ok = (gate.get(4, -1) >= 0.002 and gate.get(2, -1) >= 0.0
              and gate.get(3, -1) >= -0.002)
        print(f"\nGATE: d4={gate.get(4, float('nan')):+.4f}, "
              f"d2={gate.get(2, float('nan')):+.4f}, "
              f"d3={gate.get(3, float('nan')):+.4f} -> {'PASS' if ok else 'FAIL'}")
        (OUT / "gate.json").write_text(json.dumps({"mode": a.sem_mode, "gate": gate,
                                                   "pass": bool(ok)},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")

    if a.submit:
        if 4 not in best_iter:
            raise SystemExit("--submit требует, чтобы день 4 был в --days")
        log("финальное обучение на всех днях train")
        test_need = list(dict.fromkeys(["search_id", "item_id"] + FEATURES))
        test_base = pd.read_parquet(Path(a.art) / "test_features.parquet",
                                    columns=test_need)
        for c in FEATURES:
            test_base[c] = test_base[c].astype(np.float32)
        test_sem = pd.read_parquet(a.test_sem)
        test_sem = test_sem[["search_id", "item_id"] + SEM_FEATURES]
        te = merge_semantic(test_base, test_sem)
        del test_sem, test_base
        rounds = {name: max(int(v * 1.15) + 20, 50) for name, v in best_iter[4].items()}
        log(f"rounds из d4: {rounds}")
        preds = []
        for seed_name, params, n in (("s42", XENDCG_PARAMS, rounds["s42"]),
                                     ("s7", XENDCG_PARAMS_2, rounds["s7"])):
            t0 = time.time()
            model = train_generic(tr_all, None, params, features=feats, kind="rank", rounds=n)
            preds.append(predict(model, te))
            log(f"финал/{seed_name}: {n} деревьев ({time.time() - t0:.0f} c)")
        score = rank_avg(te["search_id"], preds, [0.5, 0.5])
        np.save(OUT / "sem_test.npy", score.astype(np.float32))
        if not np.isfinite(score).all():
            raise ValueError("в score есть NaN/inf")
        sub = te[["search_id", "item_id"]].copy()
        sub["score"] = score
        sample = data.load_sample(a.data)
        data.check_keys(te, sample)
        out_df = sample[["search_id", "item_id"]].merge(
            sub, on=["search_id", "item_id"], how="left", validate="one_to_one", sort=False)
        if out_df["score"].isna().any():
            raise ValueError("не всем парам достался score")
        out_path = Path(a.out)
        out_df.to_csv(out_path, index=False, lineterminator="\n")
        log(f"сохранено {out_path}: {len(out_df):,} строк")
        if not a.no_pack:
            packed = out_path.with_name("submission_sem-top10.txt")
            packed.unlink(missing_ok=True)
            import subprocess
            cmd = ["python", str(Path(a.data) / "pack_submission.py"), str(out_path),
                   "--candidates", str(Path(a.data) / "test.csv.gz"),
                   "--output", str(packed)]
            log("упаковываю: " + " ".join(cmd))
            subprocess.run(cmd, check=True)
            raw = packed.read_bytes().replace(b"\r\n", b"\n")
            packed.write_bytes(raw)
            log(f"упаковано: {packed} ({len(raw):,} байт)")


if __name__ == "__main__":
    main()
