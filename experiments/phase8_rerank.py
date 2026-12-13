"""
Phase 8b: смешать текущий base-score с cross-encoder скорами top-K кандидатов.

  # проверка на d4/d2/d3
  python experiments/phase8_rerank.py --scores artifacts/colab --base submission.csv \
      --days 4 2 3 --alphas 0.1 0.2 0.3 0.4 0.5

  # финальный сабмит (alpha выбирается по d4+d2, d3 — sanity)
  python experiments/phase8_rerank.py --scores artifacts/colab --base submission.csv \
      --days 4 2 3 --make-submission --out submission_rerank.csv

Смешиваются внутривыдачные перцентили:
    final = (1 - alpha) * pct(base) + alpha * pct(ce)
Для пар вне top-K кандидатов ce_pct = 0; они не могут попасть в top-10,
если base_pct кандидатов выше (а это так по построению кандидатов).
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rank import data
from rank.metrics import ndcg_at, ndcg_per_query
from rank.models import rank_avg

ART = Path("artifacts")
OUT = ART / "phase8_rerank"
BOOT = 5000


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


def pct_within(search_id, values) -> np.ndarray:
    return pd.Series(np.asarray(values, dtype=np.float64)).groupby(
        np.asarray(search_id)).rank(pct=True).to_numpy(np.float64)


def blend(base_pct: np.ndarray, ce_pct: np.ndarray, alpha: float) -> np.ndarray:
    return (1.0 - alpha) * base_pct + alpha * ce_pct


def load_base_day(day: int, df: pd.DataFrame, sem: bool) -> np.ndarray:
    if sem:
        p = ART / "phase8" / f"sem_d{day}.npy"
        if not p.exists():
            raise FileNotFoundError(f"нет {p}; запусти phase8.py --days {day}")
        sc = np.load(p)
        if len(sc) != len(df):
            raise ValueError(f"sem_d{day} длина {len(sc)} != {len(df)}")
        return sc.astype(np.float64)
    paths = [ART / "phase5" / f"xendcg_d{day}.npy",
             ART / "phase5" / f"xendcg2_d{day}.npy"]
    a, b = (np.load(p) for p in paths)
    if len(a) != len(df):
        raise ValueError(f"phase5_d{day} длина {len(a)} != {len(df)}")
    return rank_avg(df["search_id"], [a, b], [0.5, 0.5])


def evaluate_day(day: int, base_df: pd.DataFrame, base_score: np.ndarray,
                 ce: pd.DataFrame, alphas: list[float],
                 sem: bool) -> tuple[list[dict], dict[float, np.ndarray]]:
    df = base_df[["search_id", "item_id", "target"]].copy()
    df["base_score"] = base_score
    df["base_pct"] = pct_within(df["search_id"], df["base_score"])
    df = df.merge(ce[["search_id", "item_id", "ce_score"]],
                  on=["search_id", "item_id"], how="left", validate="one_to_one")
    df["ce_pct"] = np.where(df["ce_score"].notna(),
                            pct_within(df["search_id"], df["ce_score"].fillna(-1e9)),
                            0.0)
    rows, preds = [], {}
    base_pq = ndcg_per_query(df, df["base_pct"].to_numpy())
    for alpha in alphas:
        sc = blend(df["base_pct"].to_numpy(), df["ce_pct"].to_numpy(), alpha)
        preds[alpha] = sc
        pq = ndcg_per_query(df, sc)
        stat = paired_bootstrap(base_pq, pq)
        rows.append({"day": day, "alpha": alpha, "ndcg@10": float(ndcg_at(df, sc)),
                     "base_ndcg": float(ndcg_at(df, df["base_pct"].to_numpy())),
                     "sem_base": bool(sem), **stat})
    return rows, preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(ART / "colab"))
    ap.add_argument("--base", default=None,
                    help="CSV с base-score; по умолчанию submission.csv, "
                         "а при --sem-base - submissions/submission_sem.csv")
    ap.add_argument("--days", type=int, nargs="+", default=[4, 2, 3])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--sem-base", action="store_true", help="base = phase8/sem_d*.npy")
    ap.add_argument("--make-submission", action="store_true")
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--out", default="submissions/submission_rerank.csv")
    ap.add_argument("--no-pack", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    scores_dir = Path(a.scores)

    all_rows = []
    preds_by_day: dict[int, dict[float, np.ndarray]] = {}
    for day in a.days:
        ce_path = scores_dir / f"ce_scores_d{day}.parquet"
        if not ce_path.exists():
            log(f"день {day}: нет {ce_path}, пропускаю")
            continue
        base_df = pd.read_parquet(ART / "train_features.parquet",
                                  columns=["search_id", "item_id", "day", "target"])
        base_df = base_df[base_df["day"] == day].reset_index(drop=True)
        ce = pd.read_parquet(ce_path)
        if not set(ce["item_id"]).issubset(set(base_df["item_id"])):
            log(f"день {day}: в ce есть item_id не из base")
        base_score = load_base_day(day, base_df, a.sem_base)
        rows, preds = evaluate_day(day, base_df, base_score, ce, a.alphas, a.sem_base)
        all_rows.extend(rows)
        preds_by_day[day] = preds
        for r in rows:
            log(f"день {day} alpha={r['alpha']:.2f}: ndcg={r['ndcg@10']:.4f} "
                f"d={r['delta']:+.4f} [{r['ci_low']:+.4f},{r['ci_high']:+.4f}] "
                f"p_win={r['p_win']:.2f}")

    if not all_rows:
        raise SystemExit("нет результатов")
    tab = pd.DataFrame(all_rows)
    tab.to_csv(OUT / "results.csv", index=False)
    print("\n=== PHASE 8 RERANK ===")
    piv = tab.pivot_table(index="alpha", columns="day", values="delta")
    piv["min_d42"] = piv[[c for c in (4, 2) if c in piv.columns]].min(axis=1)
    piv["mean"] = piv[[c for c in (4, 2, 3) if c in piv.columns]].mean(axis=1)
    print(piv.round(4).to_string())

    # выбор alpha: максимум min(d4,d2), при равенстве — среднее по d4/d2/d3
    if 4 in preds_by_day and 2 in preds_by_day:
        cand = tab[tab["day"].isin([4, 2])].pivot_table(index="alpha", columns="day", values="delta")
        cand["min_d42"] = cand.min(axis=1)
        best_alpha = float(cand["min_d42"].idxmax())
    else:
        best_alpha = float(a.alpha if a.alpha is not None else 0.25)
    chosen = float(a.alpha) if a.alpha is not None else best_alpha
    log(f"выбран alpha={chosen:.2f} (best by min(d4,d2)={best_alpha:.2f})")

    def get_delta(day, alpha):
        g = tab[(tab["day"] == day) & np.isclose(tab["alpha"], alpha)]
        return float(g["delta"].iloc[0]) if len(g) else float("nan")

    gate = {d: get_delta(d, chosen) for d in (4, 2, 3)}
    ok = (gate.get(4, -1) >= 0.002 and gate.get(2, -1) >= 0.0
          and gate.get(3, -1) >= -0.002)
    (OUT / "gate.json").write_text(json.dumps({"alpha": chosen, "gate": gate, "pass": bool(ok)},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nGATE alpha={chosen:.2f}: d4={gate.get(4, float('nan')):+.4f}, "
          f"d2={gate.get(2, float('nan')):+.4f}, d3={gate.get(3, float('nan')):+.4f} "
          f"-> {'PASS' if ok else 'FAIL'}")

    if not a.make_submission:
        return
    if not ok:
        log("гейт не пройден: сабмит не собираю")
        return

    log("собираю финальный сабмит")
    base_path = Path(a.base) if a.base else Path(
        "submissions/submission_sem.csv" if a.sem_base else "submission.csv")
    log(f"base для test: {base_path}")
    if not base_path.exists():
        raise SystemExit(f"нет {base_path}")
    test = pd.read_parquet(ART / "test_features.parquet",
                           columns=["search_id", "item_id", "day"])
    sub = pd.read_csv(base_path, dtype={"search_id": "string", "item_id": "string"})
    if not (sub["search_id"].astype(str).to_numpy() == test["search_id"].astype(str).to_numpy()).all():
        raise ValueError("base не совпадает с test по порядку search_id")
    if not (sub["item_id"].astype(str).to_numpy() == test["item_id"].astype(str).to_numpy()).all():
        raise ValueError("base не совпадает с test по порядку item_id")
    ce = pd.read_parquet(scores_dir / "ce_scores_test.parquet")
    test = test.copy()
    test["base_score"] = sub["score"].to_numpy()
    test["base_pct"] = pct_within(test["search_id"], test["base_score"])
    test = test.merge(ce[["search_id", "item_id", "ce_score"]],
                      on=["search_id", "item_id"], how="left", validate="one_to_one")
    test["ce_pct"] = np.where(test["ce_score"].notna(),
                              pct_within(test["search_id"], test["ce_score"].fillna(-1e9)),
                              0.0)
    test["score"] = blend(test["base_pct"].to_numpy(), test["ce_pct"].to_numpy(), chosen)
    if not np.isfinite(test["score"]).all():
        raise ValueError("в score есть NaN/inf")
    out_df = test[["search_id", "item_id", "score"]].copy()
    sample = data.load_sample("data")
    data.check_keys(out_df, sample)
    out_df = sample[["search_id", "item_id"]].merge(
        out_df, on=["search_id", "item_id"], how="left", validate="one_to_one", sort=False)
    if out_df["score"].isna().any():
        raise ValueError("не всем парам достался score")
    out_path = Path(a.out)
    out_df.to_csv(out_path, index=False, lineterminator="\n")
    log(f"сохранено {out_path}: {len(out_df):,} строк")
    if not a.no_pack:
        packed = out_path.with_name("submission_rerank-top10.txt")
        packed.unlink(missing_ok=True)
        cmd = ["python", str(Path("data") / "pack_submission.py"), str(out_path),
               "--candidates", str(Path("data") / "test.csv.gz"), "--output", str(packed)]
        log("упаковываю: " + " ".join(cmd))
        subprocess.run(cmd, check=True)
        raw = packed.read_bytes().replace(b"\r\n", b"\n")
        packed.write_bytes(raw)
        log(f"упаковано: {packed} ({len(raw):,} байт)")


if __name__ == "__main__":
    main()
