"""Leakage-free spatial-block splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


@dataclass(frozen=True)
class SpatialSplit:
    """Explicit train / validation / test split partitioned by macro spatial blocks."""

    train_blocks: tuple[str, ...]
    val_blocks: tuple[str, ...]
    test_blocks: tuple[str, ...]
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray

    def verify_no_overlap(self) -> None:
        """Assert zero block overlap and zero sample-index overlap."""
        s_tr, s_va, s_te = set(self.train_blocks), set(self.val_blocks), set(self.test_blocks)
        if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
            raise ValueError("Spatial block leakage detected across train/val/test splits!")
        i_tr, i_va, i_te = set(self.train_idx.tolist()), set(self.val_idx.tolist()), set(self.test_idx.tolist())
        if (i_tr & i_va) or (i_tr & i_te) or (i_va & i_te):
            raise ValueError("Row index leakage detected across train/val/test splits!")


def make_default_assam_east_west_split(df: pd.DataFrame, group_col: str = "spatial_block_id") -> SpatialSplit:
    """Partition the 8 Assam pilot blocks into an East-West geographic holdout.

    - Train (West + Central): ``b0_0, b0_1, b0_2, b1_0, b1_1``
    - Validation / Calibration (Central-East): ``b1_2``
    - Test (Strictly held-out Far East): ``b0_3, b1_3``
    """
    train_blocks = (
        "assam_guwahati_pilot_b0_0",
        "assam_guwahati_pilot_b0_1",
        "assam_guwahati_pilot_b0_2",
        "assam_guwahati_pilot_b1_0",
        "assam_guwahati_pilot_b1_1",
    )
    val_blocks = ("assam_guwahati_pilot_b1_2",)
    test_blocks = ("assam_guwahati_pilot_b0_3", "assam_guwahati_pilot_b1_3")
    return make_spatial_block_split(df, train_blocks, val_blocks, test_blocks, group_col=group_col)


def make_spatial_block_split(
    df: pd.DataFrame,
    train_blocks: tuple[str, ...],
    val_blocks: tuple[str, ...],
    test_blocks: tuple[str, ...],
    group_col: str = "spatial_block_id",
) -> SpatialSplit:
    """Create a ``SpatialSplit`` from explicit block-ID tuples."""
    if group_col not in df.columns:
        raise KeyError(f"Column '{group_col}' not found in dataframe.")
    train_idx = np.flatnonzero(df[group_col].isin(train_blocks).to_numpy())
    val_idx = np.flatnonzero(df[group_col].isin(val_blocks).to_numpy())
    test_idx = np.flatnonzero(df[group_col].isin(test_blocks).to_numpy())

    split = SpatialSplit(
        train_blocks=train_blocks,
        val_blocks=val_blocks,
        test_blocks=test_blocks,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )
    split.verify_no_overlap()
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError("One or more spatial splits are empty.")
    return split


def iter_spatial_group_kfold(
    df: pd.DataFrame,
    n_splits: int = 5,
    group_col: str = "spatial_block_id",
):
    """Yield ``(train_idx, val_idx)`` folds grouped by macro spatial block."""
    groups = df[group_col].to_numpy()
    unique_groups = np.unique(groups)
    actual_splits = min(n_splits, len(unique_groups))
    if actual_splits < 2:
        raise ValueError("Need at least 2 spatial groups for GroupKFold.")
    gkf = GroupKFold(n_splits=actual_splits)
    dummy_x = np.zeros(len(df))
    yield from gkf.split(dummy_x, groups=groups)
