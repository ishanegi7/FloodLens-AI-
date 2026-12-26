"""Chronological event-based temporal splitting utilities (multi-event ready)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    """Strict chronological split where train events precede val which precede test."""

    train_events: tuple[str, ...]
    val_events: tuple[str, ...]
    test_events: tuple[str, ...]
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def make_chronological_event_split(
    df: pd.DataFrame,
    train_events: tuple[str, ...],
    val_events: tuple[str, ...],
    test_events: tuple[str, ...],
    event_col: str = "event_id",
    time_col: str = "observation_timestamp",
) -> TemporalSplit:
    """Create a leakage-free chronological split across multiple flood events.

    Raises ``ValueError`` if any validation/test event overlaps or precedes a
    training event timestamp.
    """
    overlap = (
        (set(train_events) & set(val_events))
        | (set(train_events) & set(test_events))
        | (set(val_events) & set(test_events))
    )
    if overlap:
        raise ValueError(f"Event overlap across temporal splits: {sorted(overlap)}")

    train_idx = np.flatnonzero(df[event_col].isin(train_events).to_numpy())
    val_idx = np.flatnonzero(df[event_col].isin(val_events).to_numpy())
    test_idx = np.flatnonzero(df[event_col].isin(test_events).to_numpy())

    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Chronological split produced an empty partition.")

    t_train_max = pd.to_datetime(df.iloc[train_idx][time_col], utc=True).max()
    t_val_min = pd.to_datetime(df.iloc[val_idx][time_col], utc=True).min()
    t_val_max = pd.to_datetime(df.iloc[val_idx][time_col], utc=True).max()
    t_test_min = pd.to_datetime(df.iloc[test_idx][time_col], utc=True).min()

    if t_val_min <= t_train_max:
        raise ValueError(f"Temporal leakage: val ({t_val_min}) does not follow train ({t_train_max}).")
    if t_test_min <= t_val_max:
        raise ValueError(f"Temporal leakage: test ({t_test_min}) does not follow val ({t_val_max}).")

    return TemporalSplit(
        train_events=train_events,
        val_events=val_events,
        test_events=test_events,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )
