"""Точная метрика задачи (копия rank/metrics.py для Colab)."""
import numpy as np
import pandas as pd


def ndcg_at(df: pd.DataFrame, score, k: int = 10) -> float:
    d = df[["search_id", "item_id", "target"]].copy()
    d["_score"] = np.asarray(score, dtype=np.float64)
    if len(d) != len(d["_score"]):
        raise ValueError("score и df разной длины")
    if not np.isfinite(d["_score"]).all():
        raise ValueError("score содержит NaN/inf")
    d = d[d.groupby("search_id", sort=False)["target"].transform("max") > 0]
    if d.empty:
        return float("nan")
    d.sort_values(["search_id", "_score", "item_id"],
                  ascending=[True, False, True], kind="mergesort", inplace=True)
    rank = d.groupby("search_id", sort=False).cumcount() + 1
    gain = d["target"].to_numpy(dtype=np.float64) / np.log2(rank.to_numpy() + 1)
    got = pd.Series(gain[rank <= k]).groupby(d["search_id"].to_numpy()[rank <= k]).sum()
    ideal_rank = d.groupby("search_id", sort=False)["target"].rank(
        method="first", ascending=False)
    ideal_gain = d["target"].to_numpy(dtype=np.float64) / np.log2(ideal_rank.to_numpy() + 1)
    ideal = pd.Series(ideal_gain[ideal_rank <= k]).groupby(
        d["search_id"].to_numpy()[ideal_rank <= k]).sum()
    per_query = (got / ideal).replace([np.inf, -np.inf], np.nan).dropna()
    return float(per_query.mean())


def ndcg_per_query(df: pd.DataFrame, score, k: int = 10) -> pd.Series:
    d = df[["search_id", "item_id", "target"]].copy()
    d["_score"] = np.asarray(score, dtype=np.float64)
    d = d[d.groupby("search_id", sort=False)["target"].transform("max") > 0]
    d.sort_values(["search_id", "_score", "item_id"],
                  ascending=[True, False, True], kind="mergesort", inplace=True)
    rank = d.groupby("search_id", sort=False).cumcount() + 1
    gain = d["target"].to_numpy(dtype=np.float64) / np.log2(rank.to_numpy() + 1)
    got = pd.Series(gain[rank <= k]).groupby(d["search_id"].to_numpy()[rank <= k]).sum()
    ideal_rank = d.groupby("search_id", sort=False)["target"].rank(
        method="first", ascending=False)
    ideal_gain = d["target"].to_numpy(dtype=np.float64) / np.log2(ideal_rank.to_numpy() + 1)
    ideal = pd.Series(ideal_gain[ideal_rank <= k]).groupby(
        d["search_id"].to_numpy()[ideal_rank <= k]).sum()
    return (got / ideal).dropna()
