"""Проверка собранного сабмита: CSV + упакованный top-10 + отличие от текущего.

  python tools/verify_submission.py submissions/submission-sem.csv submissions/submission-sem-top10.txt
"""
from __future__ import annotations

import base64
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
CANDIDATE_KEY = ["search_id", "item_id"]
CUTOFF = 10


def unpack(path: Path, group_sizes: np.ndarray):
    lines = path.read_text(encoding="ascii").splitlines()
    assert lines[0] == "BOOTCAMP-TOP10-1", lines[0]
    test_id = lines[1]
    raw = zlib.decompress(base64.b64decode(lines[2]))
    idx = np.frombuffer(raw, dtype="u1").astype(np.int64)  # max группа < 256
    counts = np.minimum(group_sizes, CUTOFF)
    expected = int(counts.sum())
    assert idx.size == expected, (idx.size, expected)
    assert idx.max() < group_sizes.max()
    per_query = [idx[o:o + c] for o, c in zip(np.cumsum(counts) - counts, counts)]
    return test_id, per_query


def main() -> int:
    csv_path, packed_path = Path(sys.argv[1]), Path(sys.argv[2])

    sub = pd.read_csv(csv_path, dtype={"search_id": str, "item_id": str})
    print("csv:", sub.shape, "cols:", sub.columns.tolist())
    assert sub.columns.tolist() == ["search_id", "item_id", "score"], "неверные колонки"
    assert len(sub) == 979_632, len(sub)
    assert sub[["search_id", "item_id"]].duplicated().sum() == 0
    assert np.isfinite(sub["score"]).all()
    print("score: min=%.5f max=%.5f, NaN=%d" % (sub.score.min(), sub.score.max(), sub.score.isna().sum()))

    keys = pd.read_csv(DATA / "test.csv.gz", usecols=CANDIDATE_KEY, dtype=str)
    m = keys.merge(sub, on=CANDIDATE_KEY, how="left", validate="one_to_one", sort=False)
    assert m.score.notna().all(), int(m.score.isna().sum())
    print("пары test: все покрыты")

    keys = keys.sort_values(CANDIDATE_KEY)
    group_sizes = keys.groupby("search_id", sort=False).size().to_numpy()
    print("запросов:", len(group_sizes), "макс. кандидатов:", group_sizes.max())

    new_id, new_idx = unpack(packed_path, group_sizes)
    print("packed:", packed_path.stat().st_size, "байт, test_fingerprint:", new_id[:16], "...")

    old_path = Path("submissions/submission-top10.txt")
    if old_path.exists():
        old_id, old_idx = unpack(old_path, group_sizes)
        assert old_id == new_id, "fingerprint теста отличается!"
        same = np.array([len(set(a) & set(b)) for a, b in zip(new_idx, old_idx)])
        sizes = np.minimum(group_sizes, CUTOFF)
        print("совпадение top-10 с текущим лучшим: %.3f в среднем (мин %d, макс %d)"
              % (float((same / sizes).mean()), same.min(), same.max()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
