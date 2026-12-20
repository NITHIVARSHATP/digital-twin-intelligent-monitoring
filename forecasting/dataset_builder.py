"""
Recording-grouped, leakage-free lag sequence builder for Phase 12 forecasting.

Strict guarantees:
  - Sequences are built strictly INSIDE each recording (zero cross-recording bridges).
  - Contiguous window_index ordering is verified inside every recording.
  - Chronological recording split separates train (earliest 80% of FAIR_chrono_train),
    validation (latest 20% of FAIR_chrono_train), and untouched final holdout
    (FAIR_chrono_test).
  - Zero recording overlap is asserted across all three splits.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_CSV = PROJECT_ROOT / "data_engineering" / "04_final_dataset" / "FAIR_chrono_train.csv"
DEFAULT_TEST_CSV = PROJECT_ROOT / "data_engineering" / "04_final_dataset" / "FAIR_chrono_test.csv"

TARGET_FEATURES: tuple[str, ...] = ("vibration_rms", "vibration_peak_abs")
DEFAULT_LOOKBACK = 10  # 10 x 100 ms = 1.0 s context
DEFAULT_HORIZON = 5    #  5 x 100 ms = 0.5 s forecast ahead


@dataclass(frozen=True)
class LagDataset:
    X: np.ndarray              # shape (N, lookback)
    y: np.ndarray              # shape (N, horizon)
    recordings: list[str]      # recording id for each sequence
    anchor_indices: np.ndarray # last input window_index for each sequence
    n_recordings: int
    n_sequences: int


@dataclass(frozen=True)
class RecordingForecastSplit:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_recordings: list[str]
    val_recordings: list[str]
    test_recordings: list[str]
    overlap_train_val: int
    overlap_train_test: int
    overlap_val_test: int


def _ordered_unique_recordings(df: pd.DataFrame) -> list[str]:
    """Return recording identifiers ordered chronologically by _recording_datetime."""
    rec_meta = (
        df.groupby("recording", as_index=False)["_recording_datetime"]
        .min()
        .sort_values(by=["_recording_datetime", "recording"], kind="mergesort")
    )
    return rec_meta["recording"].astype(str).tolist()


def build_chronological_forecast_splits(
    train_csv_path: Path | str = DEFAULT_TRAIN_CSV,
    test_csv_path: Path | str = DEFAULT_TEST_CSV,
    val_fraction: float = 0.20,
) -> RecordingForecastSplit:
    """Split FAIR_chrono_train chronologically into train/val and keep FAIR_chrono_test untouched."""
    if not (0.05 <= val_fraction <= 0.45):
        raise ValueError(f"val_fraction must be between 0.05 and 0.45, got {val_fraction}")

    train_full = pd.read_csv(train_csv_path)
    test_df = pd.read_csv(test_csv_path)

    train_full["_recording_datetime"] = pd.to_datetime(train_full["_recording_datetime"], errors="raise")
    test_df["_recording_datetime"] = pd.to_datetime(test_df["_recording_datetime"], errors="raise")

    ordered_train_recs = _ordered_unique_recordings(train_full)
    ordered_test_recs = _ordered_unique_recordings(test_df)

    n_val = max(1, int(round(len(ordered_train_recs) * val_fraction)))
    n_train = len(ordered_train_recs) - n_val
    if n_train < 1:
        raise ValueError("Not enough training recordings to create a validation split.")

    train_recs = ordered_train_recs[:n_train]
    val_recs = ordered_train_recs[n_train:]

    train_set, val_set, test_set = set(train_recs), set(val_recs), set(ordered_test_recs)
    ov_tv = len(train_set & val_set)
    ov_tt = len(train_set & test_set)
    ov_vt = len(val_set & test_set)
    if ov_tv or ov_tt or ov_vt:
        raise ValueError(
            f"Recording overlap detected! train∩val={ov_tv}, train∩test={ov_tt}, val∩test={ov_vt}"
        )

    train_df = train_full[train_full["recording"].isin(train_set)].copy()
    val_df = train_full[train_full["recording"].isin(val_set)].copy()
    test_df = test_df[test_df["recording"].isin(test_set)].copy()

    return RecordingForecastSplit(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        train_recordings=train_recs,
        val_recordings=val_recs,
        test_recordings=ordered_test_recs,
        overlap_train_val=ov_tv,
        overlap_train_test=ov_tt,
        overlap_val_test=ov_vt,
    )


def build_lag_sequences(
    df: pd.DataFrame,
    feature: str,
    lookback: int = DEFAULT_LOOKBACK,
    horizon: int = DEFAULT_HORIZON,
) -> LagDataset:
    """
    Construct univariate supervised lag-target sequences strictly inside each recording.

    For a recording with T contiguous windows [w_0, ..., w_{T-1}]:
      X[i] = values[i : i + lookback]
      y[i] = values[i + lookback : i + lookback + horizon]
    Total sequences per recording = max(0, T - lookback - horizon + 1).
    """
    if feature not in df.columns:
        raise ValueError(f"Feature '{feature}' not found in dataframe.")
    if lookback < 1 or horizon < 1:
        raise ValueError("lookback and horizon must be >= 1.")

    X_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    rec_ids: list[str] = []
    anchors: list[int] = []
    used_recs: set[str] = set()

    for rec_id, grp in df.groupby("recording", sort=False):
        ordered = grp.sort_values("window_index", kind="mergesort")
        win_idx = ordered["window_index"].to_numpy(dtype=np.int64)
        vals = ordered[feature].to_numpy(dtype=np.float64)

        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Non-finite values detected in '{feature}' for recording '{rec_id}'.")

        if len(win_idx) > 1 and not np.all(np.diff(win_idx) == 1):
            raise ValueError(
                f"Non-contiguous window_index in recording '{rec_id}': {win_idx.tolist()}"
            )

        n_windows = len(vals)
        n_seq = n_windows - lookback - horizon + 1
        if n_seq <= 0:
            continue

        used_recs.add(str(rec_id))
        for start in range(n_seq):
            end_in = start + lookback
            end_out = end_in + horizon
            X_rows.append(vals[start:end_in])
            y_rows.append(vals[end_in:end_out])
            rec_ids.append(str(rec_id))
            anchors.append(int(win_idx[end_in - 1]))

    if not X_rows:
        return LagDataset(
            X=np.empty((0, lookback), dtype=np.float64),
            y=np.empty((0, horizon), dtype=np.float64),
            recordings=[],
            anchor_indices=np.empty((0,), dtype=np.int64),
            n_recordings=0,
            n_sequences=0,
        )

    return LagDataset(
        X=np.vstack(X_rows),
        y=np.vstack(y_rows),
        recordings=rec_ids,
        anchor_indices=np.asarray(anchors, dtype=np.int64),
        n_recordings=len(used_recs),
        n_sequences=len(X_rows),
    )
