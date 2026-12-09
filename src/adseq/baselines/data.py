from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROCESSED = Path("data/processed/SCADA-FINAL.csv")
TEST_FRAC = 0.2
VAL_FRAC = 0.2
TARGET = "Forecast"
PERSISTENCE = "Biogas_prev_hour_avg"
HORIZON = 1440
DROPPED_COLUMNS = ["day_sin", "day_cos", "D2_TEMPERATURE", "Q-influent_MGD"]
# the window models need 96 h of history; drop those rows here too so every
# folder scores the same rows
WARMUP = 60 * (96 - 1)


def load_processed() -> pd.DataFrame:
    if not PROCESSED.exists():
        raise FileNotFoundError(f"{PROCESSED} missing: run `uv run prepare_data.py`")
    return pd.read_csv(PROCESSED, index_col=0, parse_dates=True).drop(columns=DROPPED_COLUMNS)


def time_split(dates: pd.DatetimeIndex) -> np.ndarray:
    rows = np.arange(len(dates))
    train_rows, test_rows = train_test_split(rows, test_size=TEST_FRAC, shuffle=False)
    train_rows, val_rows = train_test_split(train_rows, test_size=VAL_FRAC, shuffle=False)
    split = np.full(len(rows), "train", dtype="<U5")
    split[val_rows], split[test_rows] = "val", "test"
    gap = pd.Timedelta(minutes=HORIZON)
    test0, val0 = dates[test_rows[0]], dates[val_rows[0]]
    split[(split == "val") & (dates >= test0 - gap)] = "gap"
    split[(split == "train") & (dates >= val0 - gap)] = "gap"
    return split


@dataclass
class Rows:
    dates: pd.DatetimeIndex
    split: np.ndarray
    y_true: np.ndarray
    y_prev: np.ndarray

    def part(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.split == name)


@dataclass
class Flat:
    rows: Rows
    X: np.ndarray


def load() -> Flat:
    print("[data] loading the S&J features")
    df = load_processed()
    dates = pd.DatetimeIndex(df.index)
    split = time_split(dates)
    pos = (dates - dates[0]) // pd.Timedelta(minutes=1)
    keep = (split != "gap") & (pos >= WARMUP)
    if not keep[split == "test"].all():
        raise ValueError("a test row lacks the 96 h warm-up")
    rows = Rows(
        dates=dates[keep],
        split=split[keep],
        y_true=df[TARGET].to_numpy(float)[keep],
        y_prev=df[PERSISTENCE].to_numpy(float)[keep],
    )
    return Flat(rows=rows, X=df.loc[keep, df.columns.drop(TARGET)].to_numpy(float))
