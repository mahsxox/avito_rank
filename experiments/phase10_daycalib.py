"""Phase 10g: дневная калибровка pctr/price/item_age: train vs test."""
from __future__ import annotations

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

tr = pd.read_csv("data/train.csv.gz", usecols=["day", "pctr", "price", "item_age_days"])
te = pd.read_csv("data/test.csv.gz", usecols=["day", "pctr", "price", "item_age_days"])
q = [.01, .05, .25, .5, .75, .95, .99]
print("=== pctr по дням ===")
print(f"{'day':>4} {'mean':>7} {'std':>7} " + " ".join(f"q{int(x*100):>2}" for x in q))
for d, g in tr.groupby("day"):
    print(f"{d:>4} {g.pctr.mean():7.4f} {g.pctr.std():7.4f} " +
          " ".join(f"{v:6.3f}" for v in g.pctr.quantile(q).values))
for d, g in te.groupby("day"):
    print(f"t{d:<3} {g.pctr.mean():7.4f} {g.pctr.std():7.4f} " +
          " ".join(f"{v:6.3f}" for v in g.pctr.quantile(q).values))

print("\n=== price по дням (медиана/p95) ===")
for d, g in tr.groupby("day"):
    print(f"train {d}: med={g.price.median():.0f} p95={g.price.quantile(.95):.0f} "
          f"zero={(g.price == 0).mean():.2%}")
for d, g in te.groupby("day"):
    print(f"test  {d}: med={g.price.median():.0f} p95={g.price.quantile(.95):.0f} "
          f"zero={(g.price == 0).mean():.2%}")

print("\n=== item_age_days (медиана) ===")
for d, g in tr.groupby("day"):
    print(f"train {d}: med={g.item_age_days.median():.1f} p95={g.item_age_days.quantile(.95):.1f}")
for d, g in te.groupby("day"):
    print(f"test  {d}: med={g.item_age_days.median():.1f} p95={g.item_age_days.quantile(.95):.1f}")

print("\n=== нормированный pctr внутри дня: сравнимость ===")
for name, df in (("train", tr), ("test", te)):
    for d, g in df.groupby("day"):
        z = (g.pctr - g.pctr.mean()) / g.pctr.std()
        print(f"{name} {d}: z_mean={z.mean():+.4f} z_std={z.std():.3f}")
