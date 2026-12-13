"""Phase 10e (fast): покрытие истории запросов — raw vs нормализованный ключ."""
from __future__ import annotations

import _bootstrap  # noqa: F401

import time

import pandas as pd

from rank.text import normalize


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load(path):
    t0 = time.time()
    df = pd.read_csv(path, usecols=["day", "query"])
    df["query"] = df["query"].fillna("").astype(str)
    log(f"{path}: {len(df):,} rows за {time.time() - t0:.0f} c")
    return df


tr = load("data/train.csv.gz")
te = load("data/test.csv.gz")

t0 = time.time()
tr["qn"] = tr["query"].map(normalize)
te["qn"] = te["query"].map(normalize)
log(f"normalize за {time.time() - t0:.0f} c")

# уникальные тексты по дням
print("\n=== доля УНИКАЛЬНЫХ текстов дня, встречавшихся в истории ===")
for d in range(1, 5):
    h = set(tr.loc[tr["day"] < d, "query"]) | set()
    hn = set(tr.loc[tr["day"] < d, "qn"])
    cur = tr.loc[tr["day"] == d, "query"].unique()
    curn = tr.loc[tr["day"] == d, "qn"].unique()
    raw = sum(q in h for q in cur) / len(cur)
    nrm = sum(q in hn for q in curn) / len(curn)
    print(f"day {d}: raw-seen {raw:.3%}  norm-seen {nrm:.3%}")

h = set(tr["query"])
hn = set(tr["qn"])
cur = te["query"].unique()
curn = te["qn"].unique()
print(f"test  : raw-seen {sum(q in h for q in cur) / len(cur):.3%}  "
      f"norm-seen {sum(q in hn for q in curn) / len(curn):.3%}")

# примеры, где raw не совпал, а norm совпал
tr_raw = set(tr["query"])
tr_norm_map = tr.drop_duplicates("qn").set_index("qn")["query"]
only_norm = [x for x in curn if x in hn and x not in tr_raw]
print(f"\ntest norm-ключей, отсутствующих как raw в train: {len(only_norm)}")
for x in only_norm[:10]:
    print(repr(tr_norm_map.get(x)), "<->", repr(x))
