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
STEP = 60
WINDOWS = (12, 24, 48, 72, 96)
WARMUP = STEP * (max(WINDOWS) - 1)
CLOCK = ["hour_sin", "hour_cos"]
CHUNK = 4096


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
    pos: np.ndarray
    y_true: np.ndarray
    y_prev: np.ndarray
    y_offset: float
    y_scale: float
    stride: int = 1

    def part(self, name: str) -> np.ndarray:
        rows = self.split == name
        if name != "test":
            rows &= self.pos % self.stride == 0
        return np.flatnonzero(rows)

    def base_level(self, residual: bool) -> np.ndarray:
        return self.scale(self.y_prev) if residual else np.zeros_like(self.y_true)

    def target(self, residual: bool) -> np.ndarray:
        return (self.scale(self.y_true) - self.base_level(residual)).astype(np.float32)

    def scale(self, y: np.ndarray) -> np.ndarray:
        return (y - self.y_offset) / self.y_scale

    def unscale(self, y_scaled: np.ndarray) -> np.ndarray:
        return y_scaled * self.y_scale + self.y_offset


def build_rows(df: pd.DataFrame, split: np.ndarray, stride: int) -> tuple[Rows, np.ndarray]:
    dates = pd.DatetimeIndex(df.index)
    pos = ((dates - dates[0]) // pd.Timedelta(minutes=1)).to_numpy()
    keep = (split != "gap") & (pos >= WARMUP)
    if not keep[split == "test"].all():
        raise ValueError("a test row lacks a full window; lower the warm-up")

    y_all = df[TARGET].to_numpy(float)
    y_train = y_all[split == "train"]
    rows = Rows(
        dates=dates[keep],
        split=split[keep],
        pos=pos[keep],
        y_true=y_all[keep],
        y_prev=df[PERSISTENCE].to_numpy(float)[keep],
        y_offset=float(y_train.min()),
        y_scale=float(y_train.max() - y_train.min()),
        stride=stride,
    )
    return rows, keep


def chunks(idx: np.ndarray) -> list[np.ndarray]:
    return np.array_split(idx, max(1, len(idx) // CHUNK))


def sensors(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns.drop(TARGET) if "prev" not in c and c not in CLOCK]


@dataclass
class Hourly:
    rows: Rows
    hourly: np.ndarray
    clock: np.ndarray
    n_features: int  # S&J's input count, the k of adjusted R2 for every model

    def windows(self, idx: np.ndarray, window: int) -> np.ndarray:
        if not 1 <= window <= max(WINDOWS):
            raise ValueError(f"window {window} h outside 1..{max(WINDOWS)}")
        lags = STEP * np.arange(window - 1, -1, -1)
        return self.hourly[self.rows.pos[idx, None] - lags]


def load(stride: int) -> Hourly:
    print(f"[data] loading the data, a window every {stride} minute(s)")
    df = load_processed()
    split = time_split(pd.DatetimeIndex(df.index))
    rows, keep = build_rows(df, split, stride)
    cols = sensors(df)
    train = df.loc[split == "train", cols]
    lo, hi = train.min(), train.max()
    grid = ((df[cols] - lo) / (hi - lo).replace(0, 1)).asfreq("min").ffill()
    hourly = grid.rolling(STEP, min_periods=1).mean()
    return Hourly(
        rows=rows,
        hourly=hourly.to_numpy(np.float32),
        clock=df.loc[keep, CLOCK].to_numpy(np.float32),
        n_features=df.shape[1] - 1,
    )


def tree_input(data: Hourly, idx: np.ndarray, window: int) -> np.ndarray:
    n_seq = window * data.hourly.shape[1]
    out = np.empty((len(idx), n_seq + data.clock.shape[1]), np.float32)
    for c in chunks(np.arange(len(idx))):
        out[c, :n_seq] = data.windows(idx[c], window).reshape(len(c), -1)
        out[c, n_seq:] = data.clock[idx[c]]
    return out
