"""Phase 13: локальный гейт для bi-encoder e5-small (MNR) из Colab.

Читает `artifacts/colab/be_cos_d{2,3,4}.parquet` (скачаны с Drive после
работы notebook 03), блендит с two_seeds (xendcg + xendcg2) и проверяет
строгий гейт на d2/d3/d4:

  * d3 >= +0.0015 и d4 >= +0.0015 (одинаковый знак, рост)
  * d2 >= 0

Если гейт пройден — можно собирать кандидата на submission (не
перезаписывая submission-top10.txt) и тратить платформенную попытку.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from rank.metrics import ndcg_at
from rank.models import rank_avg
from sklearn.metrics import roc_auc_score

ART = Path("artifacts")
COLAB = ART / "colab"
BUNDLE = Path("colab_bundle")
CAND_DIR = BUNDLE / "candidates"
DAYS = (2, 3, 4)
WEIGHTS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7)
GATE = 0.0015


def load_two_seeds(day: int, sid: pd.Series) -> np.ndarray:
    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    return rank_avg(sid, [x, x2], [0.5, 0.5])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--colab-dir", default=str(COLAB))
    ap.add_argument("--gate", type=float, default=GATE)
    args = ap.parse_args()

    colab = Path(args.colab_dir)
    missing = [f"be_cos_d{d}.parquet" for d in DAYS if not (colab / f"be_cos_d{d}.parquet").exists()]
    if missing:
        print("Нет файлов bi-encoder скоров (сначала закончите notebook 03 и скачайте из Drive):")
        for m in missing:
            print("  ", colab / m)
        sys.exit(1)

    rows = []
    for day in DAYS:
        cand = pd.read_parquet(CAND_DIR / f"cand_d{day}.parquet")
        be = pd.read_parquet(colab / f"be_cos_d{day}.parquet")
        d = cand.merge(be, on=["search_id", "item_id"], how="left", validate="one_to_one")
        assert len(d) == len(cand), (day, len(d), len(cand))
        sid = d["search_id"]
        base = load_two_seeds(day, sid)
        y = (d["target"].to_numpy() > 0).astype(int)
        nd0 = float(ndcg_at(d[["search_id", "item_id", "target"]], base))
        be_cos = d["be_cos"].to_numpy(dtype=np.float64)

        best = (-1.0, float("nan"))
        for w in WEIGHTS:
            sc = rank_avg(sid, [base, be_cos], [1.0 - w, w])
            nd = float(ndcg_at(d[["search_id", "item_id", "target"]], sc))
            if nd > best[0]:
                best = (nd, w)
        row = {
            "day": day,
            "n_rows": len(d),
            "n_pos": int(y.sum()),
            "base_ndcg": nd0,
            "be_auc": float(
                roc_auc_score(y, np.where(np.isfinite(be_cos), be_cos, -1.0))
            ),
            "best_ndcg": best[0],
            "best_w": best[1],
            "best_delta": best[0] - nd0,
        }
        for w in WEIGHTS:
            sc = rank_avg(sid, [base, be_cos], [1.0 - w, w])
            row[f"delta_w{w}"] = float(
                ndcg_at(d[["search_id", "item_id", "target"]], sc) - nd0
            )
        rows.append(row)
        print(
            f"day {day}: base={nd0:.5f} be_auc={row['be_auc']:.4f} "
            f"best_delta={best[0]-nd0:+.5f} @ w={best[1]}"
        )

    tab = pd.DataFrame(rows)
    d3 = tab[tab.day == 3].iloc[0]
    d4 = tab[tab.day == 4].iloc[0]
    d2 = tab[tab.day == 2].iloc[0]

    gate_ok = (
        d3["best_delta"] >= args.gate
        and d4["best_delta"] >= args.gate
        and d2["best_delta"] >= 0.0
    )
    print("\n=== гейт bi-encoder ===")
    print(tab.round(5).to_string(index=False))
    print(
        f"\nd3 delta={d3['best_delta']:+.5f} (need >=+{args.gate})\n"
        f"d4 delta={d4['best_delta']:+.5f} (need >=+{args.gate})\n"
        f"d2 delta={d2['best_delta']:+.5f} (need >=0)\n"
    )
    if gate_ok:
        print("ГЕЙТ ПРОЙДЕН: можно собирать кандидата на попытку.")
    else:
        print("ГЕЙТ НЕ ПРОЙДЕН: попытку не тратим, направление закрываем.")
    tab.to_csv(ART / "phase13_biencoder_gate.csv", index=False)
    return int(not gate_ok)


if __name__ == "__main__":
    raise SystemExit(main())
