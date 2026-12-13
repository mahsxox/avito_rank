"""Проверка упакованного сабмита: заголовок, fingerprint, индексы."""
from __future__ import annotations

import _bootstrap  # noqa: F401

import base64
import hashlib
import zlib
from pathlib import Path

import numpy as np
import pandas as pd


def unpack(path):
    lines = Path(path).read_text(encoding="ascii").splitlines()
    assert lines[0] == "BOOTCAMP-TOP10-1", lines[0]
    test_id = lines[1]
    raw = zlib.decompress(base64.b64decode(lines[2]))
    return test_id, raw


cand = pd.read_csv("data/test.csv.gz", usecols=["search_id", "item_id"],
                   dtype={"search_id": "string", "item_id": "string"},
                   keep_default_na=False).sort_values(["search_id", "item_id"])
n = len(cand)
max_group = int(cand.groupby("search_id").size().max())
dtype = "u1" if max_group <= 256 else ("<u2" if max_group <= 65536 else "<u4")
print(f"max_group={max_group} -> dtype={dtype}")
for f in ("submissions/submission-top10.txt", "submissions/submission_boost-top10.txt"):
    test_id, raw = unpack(f)
    idx = np.frombuffer(raw, dtype=dtype)
    print(f"{f}: test_id={test_id[:16]}… bytes={Path(f).stat().st_size:,} "
          f"n_idx={len(idx):,} per_query={len(idx) / cand.search_id.nunique():.1f} "
          f"min={idx.min()} max={idx.max()} ok={idx.max() < n}")
    # ожидаемое число: 10 на запрос (или меньше, если кандидатов < 10)
    sizes = cand.groupby("search_id", sort=False).size()
    expect = int(np.minimum(sizes, 10).sum())
    print(f"    expected indices={expect:,} match={expect == len(idx)}")

# fingerprint из файлов совпадает?
a = unpack("submissions/submission-top10.txt")[0]
b = unpack("submissions/submission_boost-top10.txt")[0]
print("\nsame candidate fingerprint:", a == b)
print("sha256 boost:", hashlib.sha256(Path("submissions/submission_boost-top10.txt").read_bytes()).hexdigest())
