"""Загрузка данных и разбиение по дням."""
import os

import numpy as np
import pandas as pd

ID_COLS = ["search_id", "item_id"]
TEXT_COLS = ["query", "title"]

NUM_COLS = [
    "day", "pctr", "price", "item_age_days", "category", "location_id",
    "user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view",
    "user_logcat_view_share_7d", "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
]

DTYPES = {**{c: "string" for c in ID_COLS + TEXT_COLS}}


def _read(path: str, usecols=None) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=usecols, dtype=DTYPES, keep_default_na=True,
                     na_values=[""], compression="infer")
    for c in ID_COLS:
        if c in df.columns:
            # Идентификаторы — строго строки: ведущие нули и лексикографический
            # tie-break в метрике зависят от строкового представления.
            df[c] = df[c].astype(str)
    for c in TEXT_COLS:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)
    for c in NUM_COLS:
        if c in df.columns and c != "day":
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    if "day" in df.columns:
        df["day"] = df["day"].astype("int16")
    if "target" in df.columns:
        df["target"] = df["target"].astype("int8")
    return df


def load_train(data_dir: str) -> pd.DataFrame:
    return _read(os.path.join(data_dir, "train.csv.gz"))


def load_test(data_dir: str) -> pd.DataFrame:
    return _read(os.path.join(data_dir, "test.csv.gz"))


def load_sample(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "sample_submission.csv")
    return pd.read_csv(path, dtype={"search_id": "string", "item_id": "string"})


def split_by_day(df: pd.DataFrame, val_day: int):
    """Валидация «вперёд по времени»: всё до val_day — обучение, сам день — замер."""
    train = df[df["day"] < val_day].reset_index(drop=True)
    valid = df[df["day"] == val_day].reset_index(drop=True)
    if train.empty or valid.empty:
        raise ValueError(f"пустой сплит для дня {val_day}: train={len(train)}, val={len(valid)}")
    return train, valid


def check_keys(test: pd.DataFrame, sample: pd.DataFrame) -> None:
    """Проверяет, что test и sample_submission содержат одни и те же пары."""
    if len(test) != len(sample):
        raise ValueError(f"test ({len(test)}) и sample ({len(sample)}) разной длины")
    if set(test["search_id"]) != set(sample["search_id"]):
        raise ValueError("наборы search_id в test и sample не совпадают")
    a = test[ID_COLS].copy()
    b = sample[ID_COLS].copy()
    for c in ID_COLS:
        a[c] = a[c].astype(str).astype(object)
        b[c] = b[c].astype(str).astype(object)
    a = a.sort_values(ID_COLS).reset_index(drop=True)
    b = b.sort_values(ID_COLS).reset_index(drop=True)
    if not a.equals(b):
        raise ValueError("наборы пар search_id,item_id в test и sample не совпадают")


def value_counts(df: pd.DataFrame, by: str) -> pd.Series:
    return df[by].value_counts().sort_index()
