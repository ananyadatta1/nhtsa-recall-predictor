### Time Split Feature Engineering
# accept a cutoff date
# filter the grouped vehicle data by first_seen or complaint date
# split train/test by time
# prevent leakage from future recalls
# return train and test group ids or filtered dataframes


from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path

import polars as pl


def _to_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pl.Series([value]).str.strptime(pl.Date, format="%Y-%m-%d", strict=False)[0]


def split_by_window(
    df: pl.DataFrame,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
    date_col: str = "last_seen",
):
    train_df = df.filter(
        (pl.col(date_col) >= train_start) &
        (pl.col(date_col) <= train_end)
    )
    test_df = df.filter(
        (pl.col(date_col) >= test_start) &
        (pl.col(date_col) <= test_end)
    )

    train_df = train_df.with_columns(pl.lit("train").alias("split"))
    test_df = test_df.with_columns(pl.lit("test").alias("split"))

    return train_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Split grouped vehicle data by time.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/vehicle_group_labels.parquet"))
    parser.add_argument("--cutoff", type=str, default=None, help="Single-date cutoff for old split logic.")
    parser.add_argument("--train-start", type=str, default=None)
    parser.add_argument("--train-end", type=str, default=None)
    parser.add_argument("--test-start", type=str, default=None)
    parser.add_argument("--test-end", type=str, default=None)
    parser.add_argument("--date-col", type=str, default="last_seen")
    parser.add_argument("--out-train", type=Path, default=Path("data/processed/train_groups.parquet"))
    parser.add_argument("--out-test", type=Path, default=Path("data/processed/test_groups.parquet"))
    args = parser.parse_args()

    df = pl.read_parquet(args.input).with_columns(pl.col(args.date_col).cast(pl.Date).alias(args.date_col))

    if args.cutoff is not None:
        cutoff_date = _to_date(args.cutoff)
        train_df = df.filter(pl.col(args.date_col) <= cutoff_date)
        test_df = df.filter(pl.col(args.date_col) > cutoff_date)
    else:
        if not all([args.train_start, args.train_end, args.test_start, args.test_end]):
            raise ValueError(
                "Provide either --cutoff OR all of --train-start, --train-end, --test-start, --test-end."
            )

        train_df = df.filter(
            (pl.col(args.date_col) >= pl.lit(_to_date(args.train_start))) &
            (pl.col(args.date_col) <= pl.lit(_to_date(args.train_end)))
        )
        test_df = df.filter(
            (pl.col(args.date_col) >= pl.lit(_to_date(args.test_start))) &
            (pl.col(args.date_col) <= pl.lit(_to_date(args.test_end)))
        )

    train_df = train_df.with_columns(pl.lit("train").alias("split"))
    test_df = test_df.with_columns(pl.lit("test").alias("split"))

    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    train_df.write_parquet(args.out_train)
    test_df.write_parquet(args.out_test)

    print(f"Train groups: {train_df.height}")
    print(f"Test groups: {test_df.height}")
    print(f"Train positive rate: {float(train_df['risk_label'].mean())}")
    print(f"Test positive rate: {float(test_df['risk_label'].mean())}")

if __name__ == "__main__":
    main()


#  The train set is smaller because:

# your complaint data is concentrated in the later part of the timeline
# the cutoff is 2022-01-01
# the split is by last complaint activity, not by group count balance
# This is expected behavior, not a sign of failure.

   