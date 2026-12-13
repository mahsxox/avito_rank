"""Быстрый обзор данных: не грузим всё в память без необходимости."""
import os

import numpy as np
import pandas as pd


def main(data_dir: str = "data", sample_rows: int = 300_000) -> None:
    path = os.path.join(data_dir, "train.csv.gz")
    df = pd.read_csv(path, nrows=sample_rows)
    print(f"train sample: {len(df):,} строк, {df.shape[1]} колонок")
    print("\nколонки и пропуски:")
    miss = df.isna().mean().sort_values(ascending=False)
    print(pd.DataFrame({"missing": miss.round(4), "dtype": df.dtypes.astype(str)}).to_string())

    print("\ntarget:")
    print(df["target"].value_counts().sort_index().to_string())
    print(f"доля выдач с действием: "
          f"{(df.groupby('search_id')['target'].max() > 0).mean():.3f}")

    gs = df.groupby("search_id").size()
    print(f"\nразмер выдачи: median={gs.median():.0f}, mean={gs.mean():.1f}, "
          f"p95={gs.quantile(.95):.0f}, max={gs.max()}")

    print("\nдни (в выборке):")
    print(df.groupby("day").agg(rows=("target", "size"),
                                searches=("search_id", "nunique")).to_string())

    print("\nуникальность текста:")
    print(f"  query: {df['query'].nunique():,} уникальных на {len(df):,} строк")
    print(f"  title: {df['title'].nunique():,} уникальных на {len(df):,} строк")
    print(f"  пустой query: {(df['query'].fillna('') == '').mean():.4f}, "
          f"пустой title: {(df['title'].fillna('') == '').mean():.4f}")

    print("\nпример выдачи (id и числа, без кириллицы — терминал может её искажать):")
    sid = df["search_id"].iloc[0]
    cols = ["item_id", "pctr", "price", "item_age_days", "target"]
    print(df[df["search_id"] == sid][cols].to_string(index=False))
    print(f"  query_len={len(str(df['query'].iloc[0]))}, "
          f"title_len={len(str(df['title'].iloc[0]))}")

    # Проверка: порядок строк и id не должны нести сигнал.
    if "item_id" in df:
        print("\nitem_id как число (directional AUC — должен быть ~0.5):")
        y = (df["target"] > 0).to_numpy()
        x = pd.to_numeric(df["item_id"], errors="coerce").fillna(0).to_numpy()
        if y.any():
            auc = _auc(x, y)
            print(f"  AUC={auc:.4f}")


def _auc(x: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(x, kind="mergesort")
    y = y[order]
    pos = y.sum()
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = pd.Series(y).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


if __name__ == "__main__":
    main()
