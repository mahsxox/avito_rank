"""Phase 12: fine-tuned cross-encoder (listwise) на hard negatives.

Отличие от CE v2:
  * негативы выбираются детерминированно по pctr внутри запроса, а не случайно
    из top-50 прошлых дней;
  * лосс listwise (softmax по группе запрос: все позитивы + негативы), а не
    pointwise BCE;
  * target=3 получает больший вес, как в метрике (linear gain);
  * негативы добавляются из всех дней < fold, поэтому покрытие запросов ~99%.

Запуск (пример):
  python experiments/phase12_ce.py --fold 3 --epochs 1 --eval-sample 1500
  python experiments/phase12_ce.py --fold 3 --epochs 2 --score-full
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from rank.metrics import ndcg_at

BUNDLE = Path("colab_bundle")
OUT = Path("artifacts/phase12")
OUT.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_texts() -> tuple[dict[int, str], dict[int, str]]:
    q = pd.read_parquet(BUNDLE / "queries.parquet")
    t = pd.read_parquet(BUNDLE / "titles.parquet")
    return (dict(zip(q["qid"].to_numpy(), q["query"].to_numpy())),
            dict(zip(t["tid"].to_numpy(), t["title"].to_numpy())))


def build_groups(train: pd.DataFrame, fold: int, neg_k: int, n_random: int,
                 max_pos: int, seed: int) -> list[dict]:
    src = train if fold == 9 else train[train["day"] < fold]
    pos = (src[src["target"] > 0][["qid", "tid", "target"]]
           .groupby(["qid", "tid"], as_index=False)["target"].max())
    neg = (src[src["target"] == 0][["qid", "tid", "pctr"]]
           .groupby(["qid", "tid"], as_index=False)["pctr"].max())
    pos_keys = set(zip(pos["qid"].to_numpy(), pos["tid"].to_numpy()))
    keep = np.fromiter(((q, t) not in pos_keys for q, t in
                        zip(neg["qid"].to_numpy(), neg["tid"].to_numpy())),
                       dtype=bool, count=len(neg))
    neg = neg[keep].reset_index(drop=True)

    # hardest negatives by pctr
    neg = neg.sort_values(["qid", "pctr"], ascending=[True, False], kind="mergesort")
    neg["_rk"] = neg.groupby("qid", sort=False).cumcount()
    hard = neg[neg["_rk"] < neg_k][["qid", "tid"]]
    # random negatives from the rest
    rest = neg[neg["_rk"] >= neg_k].copy()
    rest = rest.sample(frac=1.0, random_state=seed)
    rest["_rr"] = rest.groupby("qid", sort=False).cumcount()
    rnd = rest[rest["_rr"] < n_random][["qid", "tid"]]
    negsel = pd.concat([hard, rnd], ignore_index=True).drop_duplicates(["qid", "tid"])

    neg_by_q = {int(q): g["tid"].to_numpy(np.int64)
                for q, g in negsel.groupby("qid", sort=False)}
    groups = []
    for qid, p in pos.groupby("qid", sort=False):
        p = p.sort_values("target", ascending=False).head(max_pos)
        n = neg_by_q.get(int(qid))
        if n is None or len(n) == 0:
            continue
        groups.append({
            "qid": int(qid),
            "pos": p["tid"].to_numpy(np.int64),
            "pos_w": p["target"].to_numpy(np.float64),
            "neg": n,
        })
    return groups


def make_model(model_name: str, device: torch.device):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=1).to(device)
    return tok, model


@torch.inference_mode()
def score_pairs(model, tok, qs: list[str], ts: list[str], device,
                batch: int = 256, max_len: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(qs), batch):
        enc = tok(qs[i:i + batch], ts[i:i + batch], padding=True,
                  truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        out.append(model(**enc).logits.view(-1).float().cpu().numpy())
    return np.concatenate(out) if out else np.empty(0, np.float32)


def eval_frame(model, tok, df: pd.DataFrame, qtexts, ttexts, device,
               batch: int = 256, max_len: int = 64) -> pd.DataFrame:
    pairs = df[["qid", "tid"]].drop_duplicates().reset_index(drop=True)
    qs = [qtexts[int(q)] for q in pairs["qid"]]
    ts = [ttexts[int(t)] for t in pairs["tid"]]
    pairs["ce_score"] = score_pairs(model, tok, qs, ts, device, batch, max_len)
    out = df.merge(pairs, on=["qid", "tid"], how="left")
    out["base_pct"] = out.groupby("search_id", sort=False)["base_score"].rank(pct=True)
    out["ce_pct"] = out.groupby("search_id", sort=False)["ce_score"].rank(pct=True)
    return out


def report(df: pd.DataFrame, alphas=(0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5)) -> dict:
    y = (df["target"].to_numpy() > 0).astype(int)
    ok = np.isfinite(df["ce_score"].to_numpy())
    auc = float(roc_auc_score(y[ok], df["ce_score"].to_numpy()[ok]))
    base = df["base_pct"].to_numpy()
    ce = df["ce_pct"].to_numpy()
    base_nd = float(ndcg_at(df, base))
    ce_nd = float(ndcg_at(df, ce))
    best = (-1.0, None)
    rows = []
    for a in alphas:
        nd = float(ndcg_at(df, (1 - a) * base + a * ce))
        rows.append({"alpha": a, "ndcg": nd, "delta": nd - base_nd})
        if nd > best[0]:
            best = (nd, a)
    return {"auc": auc, "base_ndcg": base_nd, "ce_ndcg": ce_nd,
            "best_delta": float(best[0] - base_nd), "best_alpha": best[1],
            "blends": rows}


def train(args, groups, qtexts, ttexts, device):
    tok, model = make_model(args.model, device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(groups) / args.batch_groups)
    total = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(
        opt, num_warmup_steps=max(20, int(0.1 * total)),
        num_training_steps=total)
    rng = random.Random(args.seed)
    step = 0
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(groups)
        run = 0.0
        t0 = time.time()
        for bi in range(0, len(groups), args.batch_groups):
            batch = groups[bi:bi + args.batch_groups]
            qs, ts, lens, probs = [], [], [], []
            for g in batch:
                qt = qtexts[g["qid"]]
                for tid in g["pos"]:
                    qs.append(qt)
                    ts.append(ttexts[int(tid)])
                for tid in g["neg"]:
                    qs.append(qt)
                    ts.append(ttexts[int(tid)])
                w = g["pos_w"]
                p = np.zeros(len(g["pos"]) + len(g["neg"]), dtype=np.float64)
                p[:len(g["pos"])] = w / w.sum()
                probs.append(p)
                lens.append(len(g["pos"]) + len(g["neg"]))
            enc = tok(qs, ts, padding=True, truncation=True,
                      max_length=args.max_len, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.view(-1)
            loss = 0.0
            off = 0
            for p, ln in zip(probs, lens):
                s = logits[off:off + ln]
                pt = torch.as_tensor(p, dtype=torch.float32, device=device)
                loss = loss - (pt * F.log_softmax(s, dim=0)).sum()
                off += ln
            loss = loss / len(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            run += float(loss.detach())
            step += 1
            if step % 50 == 0:
                log(f"  epoch {epoch} step {step}/{total} "
                    f"loss={run / 50:.4f} ({time.time() - t0:.0f}s)")
                run = 0.0
        ckpt = OUT / f"ce_{args.tag}_fold{args.fold}.pt"
        torch.save({"model": model.state_dict(), "model_name": args.model,
                    "args": vars(args)}, ckpt)
        log(f"fold {args.fold}: epoch {epoch} done, saved {ckpt}")

        if args.eval_sample:
            day = 9 if args.fold == 9 else args.fold
            cand = pd.read_parquet(BUNDLE / "candidates" / f"cand_d{day}.parquet")
            pos_q = cand.loc[cand["target"] > 0, "search_id"].unique()
            rs = np.random.default_rng(args.seed + epoch)
            pick = rs.choice(pos_q, size=min(args.eval_sample, len(pos_q)),
                             replace=False)
            cand = cand[cand["search_id"].isin(pick)].reset_index(drop=True)
            ev = eval_frame(model, tok, cand, qtexts, ttexts, device,
                            max_len=args.max_len)
            rep = report(ev)
            log(f"  sample d{day}: n_q={len(pick)} auc={rep['auc']:.4f} "
                f"base={rep['base_ndcg']:.4f} ce={rep['ce_ndcg']:.4f} "
                f"best={rep['best_delta']:+.4f} @a={rep['best_alpha']}")
            for r in rep["blends"]:
                log(f"    a={r['alpha']:.2f} ndcg={r['ndcg']:.4f} "
                    f"delta={r['delta']:+.4f}")
            (OUT / f"sample_fold{args.fold}_e{epoch}.json").write_text(
                json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
            model.train()
    return tok, model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[2, 3, 4, 9])
    ap.add_argument("--model", default="cointegrated/rubert-tiny2")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-groups", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--neg-k", type=int, default=8)
    ap.add_argument("--n-random", type=int, default=2)
    ap.add_argument("--max-pos", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-sample", type=int, default=0)
    ap.add_argument("--score-full", action="store_true")
    ap.add_argument("--limit-groups", type=int, default=0)
    ap.add_argument("--tag", default="v3")
    args = ap.parse_args()

    device = torch.device("cpu")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    log(f"device={device} threads={torch.get_num_threads()} args={vars(args)}")

    train_df = pd.read_parquet(BUNDLE / "train_pairs.parquet")
    qtexts, ttexts = load_texts()
    groups = build_groups(train_df, args.fold, args.neg_k, args.n_random,
                          args.max_pos, args.seed)
    if args.limit_groups:
        groups = groups[:args.limit_groups]
    n_pos = int(sum(len(g["pos"]) for g in groups))
    n_neg = int(sum(len(g["neg"]) for g in groups))
    log(f"fold {args.fold}: groups={len(groups):,} pairs={n_pos + n_neg:,} "
        f"pos={n_pos:,} neg={n_neg:,} avg_group={(n_pos + n_neg) / len(groups):.1f}")
    (OUT / f"groups_fold{args.fold}.json").write_text(json.dumps({
        "fold": args.fold, "groups": len(groups), "pos": n_pos, "neg": n_neg,
        "neg_k": args.neg_k, "n_random": args.n_random,
        "max_pos": args.max_pos}, indent=1), encoding="utf-8")

    tok, model = train(args, groups, qtexts, ttexts, device)

    if args.score_full:
        day = 9 if args.fold == 9 else args.fold
        name = "test" if args.fold == 9 else f"d{day}"
        cand = pd.read_parquet(BUNDLE / "candidates" / f"cand_{name}.parquet")
        log(f"scoring full {name}: {len(cand):,} rows")
        ev = eval_frame(model, tok, cand, qtexts, ttexts, device,
                        max_len=args.max_len)
        ev[["search_id", "item_id", "qid", "tid", "ce_score",
            "base_pct", "ce_pct"]].to_parquet(
            OUT / f"ce_scores_{name}.parquet", index=False)
        rep = report(ev)
        log(f"{name}: auc={rep['auc']:.4f} base={rep['base_ndcg']:.4f} "
            f"ce={rep['ce_ndcg']:.4f} best={rep['best_delta']:+.4f} "
            f"@a={rep['best_alpha']}")
        for r in rep["blends"]:
            log(f"  a={r['alpha']:.2f} ndcg={r['ndcg']:.4f} "
                f"delta={r['delta']:+.4f}")
        (OUT / f"full_{name}.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
