"""
Split the snapshot table by time into train, validation and test.

The gap between sets is on purpose. A label looks 180 days ahead, so without a
gap the training labels would overlap the period used for evaluation.

Usage:
    python -m src.features.snapshot_split
"""

from datetime import date, timedelta
from pathlib import Path

import polars as pl

from src.features.build_snapshots import HORIZON_DAYS

SPLITS = {
    "train": (date(2020, 12, 31), date(2023, 6, 30)),
    "valid": (date(2024, 3, 31), date(2024, 6, 30)),
    "test": (date(2025, 3, 31), date(2026, 3, 31)),
}


def split_snapshots(table: pl.DataFrame, splits: dict = SPLITS) -> dict[str, pl.DataFrame]:
    ordered = list(splits.values())
    for (_, earlier_end), (later_start, _) in zip(ordered, ordered[1:]):
        if earlier_end + timedelta(days=HORIZON_DAYS) >= later_start:
            raise ValueError(f"Labels from {earlier_end} overlap the set starting {later_start}")
    parts = {name: table.filter(pl.col("snapshot").is_between(*span)) for name, span in splits.items()}
    empty = [name for name, part in parts.items() if part.is_empty()]
    if empty:
        raise ValueError(f"No snapshots for: {', '.join(empty)}")
    return parts


def main() -> None:
    folder = Path("data/processed")
    for name, part in split_snapshots(pl.read_parquet(folder / "snapshots.parquet")).items():
        part.write_parquet(folder / f"snapshots_{name}.parquet")
        print(
            f"{name:5}  {part['snapshot'].min()} to {part['snapshot'].max()}  "
            f"{part.height:>7,} rows  positive rate {part['label'].mean():.1%}"
        )


if __name__ == "__main__":
    main()
