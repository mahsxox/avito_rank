"""Phase 16: строгий гейт deploy-рецепта (combo6) на произвольном be_cos.

Рецепт = тот же, что в phase15_semantic_submit.py: 6 моделей
raw/gpct/rel x 2 сида, фиксированные итерации, среднее percentile-рангов.

Зачем: d4 проверялся fold-3 энкодером, который не видел день 3, хотя XENDCG
на нём учится. Fold-4 энкодер (обучен на днях 0-3) даёт честную структуру:
дни 0-3 in-sample, день 4 out-of-sample — как train/test в заявке.

Использование:
  python experiments/phase16_fold4_gate.py                       # контроль: fold-3 файлы, d4
  python experiments/phase16_fold4_gate.py --day 3               # контроль: fold-3 файлы, d3
  python experiments/phase16_fold4_gate.py --day 4 \
      --be-file artifacts/colab/be_cos_f4_train.parquet   # честный d4
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from phase15_semantic_submit import (CONFIGS, _be_indexed, add_semantic, log)
from rank.features import FEATURES
from rank.metrics import ndcg_per_query
from rank.models import (XENDCG_PARAMS, XENDCG_PARAMS_2, predict, rank_avg,
                         train_generic)

ART = Path("artifacts")
COLAB = ART / "colab"
P16 = ART / "phase16"
GATE = 0.0015
N_BOOT = 2000


def load(day: int, files: list[Path]) -> pd.DataFrame:
    for p in files:
        if not p.exists():
            raise SystemExit(f"нет файла {p}")
    be = _be_indexed(files)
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
    log(f"be_cos coverage={cov:.4f} (files={[p.name for p in files]})")
    if cov < 1.0:
        raise SystemExit(f"покрытие be_cos < 1: {cov:.4f}")
    tr = add_semantic(tr, "be_cos")
    tr["search_id"] = pd.factorize(tr["search_id"])[0].astype(np.int32)
    gc.collect()
    log(f"train ready: {tr.shape}, RAM ~{tr.memory_usage(deep=True).sum() / 1e9:.2f} ГБ")
    return tr


def train_variant(tr: pd.DataFrame, va: pd.DataFrame, day: int, name: str,
                  extra: list[str], seed: int, n: int, tag: str) -> np.ndarray:
    key = P16 / f"{tag}_d{day}_{name}_s{seed}.npy"
    if key.exists():
        return np.load(key).astype(np.float32)
    feats = list(FEATURES) + extra
    rounds = int(n * 1.15) + 20
    log(f"  train {name} s{seed}: {rounds} деревьев")
    m = train_generic(tr[tr["day"] < day], None,
                      XENDCG_PARAMS if seed == 0 else XENDCG_PARAMS_2,
                      features=feats, kind="rank", rounds=rounds)
    p = predict(m, va, feats).astype(np.float32)
    np.save(key, p)
    del m
    gc.collect()
    return p


def paired_ci(cand_pq: pd.Series, base_pq: pd.Series, seed: int = 0):
    idx = cand_pq.index.intersection(base_pq.index)
    d = cand_pq.loc[idx].to_numpy() - base_pq.loc[idx].to_numpy()
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, choices=(2, 3, 4), default=4)
    ap.add_argument("--be-file", action="append", default=None)
    ap.add_argument("--tag", default="gate")
    args = ap.parse_args()

    P16.mkdir(parents=True, exist_ok=True)
    files = [Path(p) for p in (args.be_file or [])]
    if not files:
        files = ([COLAB / "be_cos_train.parquet"] if args.day == 3
                 else [COLAB / "be_cos_train.parquet", COLAB / "be_cos_d4.parquet"])

    day = args.day
    tr = load(day, files)
    va = tr[tr["day"] == day].reset_index(drop=True)
    # item_id нужен только метрике — убираем из большого train-фрейма
    tr.drop(columns=["item_id"], inplace=True)
    gc.collect()
    sid = va["search_id"]
    log(f"val d{day}: {len(va):,} строк, {sid.nunique():,} запросов")

    x = np.load(ART / "phase5" / f"xendcg_d{day}.npy")
    x2 = np.load(ART / "phase5" / f"xendcg2_d{day}.npy")
    assert len(x) == len(va) and len(x2) == len(va), (len(x), len(x2), len(va))
    base = rank_avg(sid, [x, x2], [0.5, 0.5])
    base_pq = ndcg_per_query(va, base)
    nd_base = float(np.mean(base_pq))
    log(f"two_seeds d{day} ndcg = {nd_base:.5f}")

    preds: dict[str, list[np.ndarray]] = {}
    for name, (extra, iters) in CONFIGS.items():
        preds[name] = [train_variant(tr, va, day, name, extra, seed, n, args.tag)
                       for seed, n in enumerate(iters)]

    cands = {
        "raw2": rank_avg(sid, preds["raw"]),
        "gpct2": rank_avg(sid, preds["gpct"]),
        "rel2": rank_avg(sid, preds["rel"]),
        "combo6": rank_avg(sid, [p for name in CONFIGS for p in preds[name]]),
    }
    rows = []
    for name, p in cands.items():
        pq = ndcg_per_query(va, p)
        nd = float(np.mean(pq))
        m, lo, hi = paired_ci(pq, base_pq, seed=day)
        ok = (nd - nd_base) >= GATE and lo > 0
        rows.append({"cand": name, "ndcg": nd, "delta": nd - nd_base,
                     "ci_lo": lo, "ci_hi": hi, "gate": ok})
        log(f"  {name:<7}: ndcg={nd:.5f} delta={nd - nd_base:+.5f} "
            f"CI=[{lo:+.5f},{hi:+.5f}] {'ПРОЙДЕН' if ok else 'нет'}")

    print("\n=== итог ===")
    print(pd.DataFrame(rows).to_string(index=False,
                                       float_format=lambda v: f"{v:+.5f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
