"""
Phase 3: перцентильный ансамбль. Жадно добавляет компоненты по среднему
NDCG@10 за день 3 + день 4, чтобы не подбирать веса под один день.

Берёт все сохранённые предсказания из artifacts/phase0, phase1, phase2.
Запуск: python experiments/phase3.py [--days 4 3] [--steps 8]
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rank.metrics import ndcg_at

ART = Path("artifacts")
DIRS = [ART / "phase0", ART / "phase1", ART / "phase2"]
OUT = ART / "phase3"


def log(msg: str) -> None:
    print(msg, flush=True)


def discover(days: list[int]) -> dict[str, dict[int, np.ndarray]]:
    cand: dict[str, dict[int, np.ndarray]] = {}
    for d in DIRS:
        if not d.exists():
            continue
        for days_file in d.glob("*_d*.npy"):
            stem = days_file.stem
            name, day = stem.rsplit("_d", 1)
            try:
                day = int(day)
            except ValueError:
                continue
            if day not in days:
                continue
            cand.setdefault(name, {})[day] = np.load(days_file)
    return {k: v for k, v in cand.items() if set(v) == set(days)}


def pct(score, sid) -> np.ndarray:
    return pd.Series(score).groupby(np.asarray(sid)).rank(pct=True).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[4, 3])
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--max-weight", type=int, default=20)
    ap.add_argument("--scale", type=int, default=20,
                    help="вес стартового компонента в единицах; шаг = 1/scale")
    ap.add_argument("--allow", default="", help="имена кандидатов через запятую")
    ap.add_argument("--tag", default="", help="суффикс для файлов результата")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"_{a.tag}" if a.tag else ""

    feats = pd.read_parquet(ART / "train_features.parquet",
                            columns=["search_id", "item_id", "day", "target"])
    frames = {d: feats[feats["day"] == d].reset_index(drop=True) for d in a.days}
    cand = discover(a.days)
    if a.allow:
        allow = {x.strip() for x in a.allow.split(",") if x.strip()}
        cand = {k: v for k, v in cand.items() if k in allow}
    log(f"кандидатов: {len(cand)}: {sorted(cand)}")

    ranks = {name: {d: pct(cand[name][d], frames[d]["search_id"]) for d in a.days}
             for name in cand}

    def mean_ndcg(weights: dict[str, float]) -> tuple[float, dict[int, float]]:
        per = {}
        for d in a.days:
            s = np.zeros(len(frames[d]))
            for n, w in weights.items():
                s += w * ranks[n][d]
            per[d] = ndcg_at(frames[d], s)
        return float(np.mean(list(per.values()))), per

    # лучший одиночный компонент по среднему
    singles = sorted(((mean_ndcg({n: 1.0})[0], n) for n in cand), reverse=True)
    best_score, best_name = singles[0]
    weights = {best_name: float(a.scale)}
    log(f"старт: {best_name} mean={best_score:.4f}")

    history = []
    for step in range(a.steps):
        cur_total = sum(weights.values())
        trials = []
        for n in cand:
            if n in weights:
                continue
            for w in range(1, a.max_weight + 1):
                cand_w = dict(weights)
                cand_w[n] = cand_w.get(n, 0.0) + w
                sc, per = mean_ndcg(cand_w)
                trials.append((sc, n, w, per))
        if not trials:
            break
        sc, n, w, per = max(trials, key=lambda t: t[0])
        if sc <= best_score + 1e-5:
            log(f"шаг {step + 1}: прироста нет (лучший {n}+{w} -> {sc:.4f})")
            break
        weights[n] = weights.get(n, 0.0) + w
        best_score = sc
        history.append({"step": step + 1, "added": n, "weight": w, "mean": sc,
                        "per_day": per, "weights": dict(weights)})
        log(f"шаг {step + 1}: +{n}x{w} -> mean={sc:.4f} "
            f"(d4={per.get(4, float('nan')):.4f}, d3={per.get(3, float('nan')):.4f})")

    total = sum(weights.values())
    norm = {k: round(v / total, 4) for k, v in weights.items()}
    log(f"\nИТОГ: mean={best_score:.4f}; веса={norm}")
    (OUT / f"weights{tag}.json").write_text(
        json.dumps({"mean": best_score, "weights": norm,
                    "history": history}, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = [{"method": "single_best", "mean": singles[0][0], "name": singles[0][1]}]
    for h in history:
        rows.append({"method": f"step{h['step']}", "mean": h["mean"],
                     "name": h["added"], "weight": h["weight"],
                     "d4": h["per_day"].get(4), "d3": h["per_day"].get(3)})
    pd.DataFrame(rows).to_csv(OUT / f"results{tag}.csv", index=False)
    log("\nодиночные компоненты (mean d3+d4):")
    for sc, n in singles:
        per = mean_ndcg({n: 1.0})[1]
        log(f"  {n:>16}: {sc:.4f}  d4={per.get(4, float('nan')):.4f} "
            f"d3={per.get(3, float('nan')):.4f}")


if __name__ == "__main__":
    main()
