"""
Build the modeling table: one row per vehicle (make, model, year) per quarter.

Question each row answers: using only complaints and recalls NHTSA had received
by the snapshot date, will this vehicle get a NEW recall in the next 180 days?

    features:  complaints with  snapshot - 365 days <  LDATE  <= snapshot
               recalls with                            RCDATE <= snapshot
    label:     recalls with     snapshot < RCDATE <= snapshot + 180 days

Usage:
    python -m src.features.build_snapshots
"""

import argparse
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from src.features.build_group_labels import clean_vehicle_text

KEYS = ["make", "model", "year"]
LOOKBACK_DAYS = 365
RECENT_DAYS = 90
HORIZON_DAYS = 180
MIN_COMPLAINTS = 3


def _yyyymmdd(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d", strict=False)


def _vehicle_keys() -> list[pl.Expr]:
    return [
        clean_vehicle_text(pl.col("MAKETXT")).alias("make"),
        clean_vehicle_text(pl.col("MODELTXT")).alias("model"),
        pl.col("YEARTXT").cast(pl.Int64, strict=False).alias("year"),
    ]


def _valid_vehicle(received: str) -> pl.Expr:
    """Real vehicles only. 9999 means unknown year, and cars go on sale up to 2 years early."""
    return (
        pl.col(received).is_not_null()
        & (pl.col("make") != "")
        & (pl.col("model") != "")
        & pl.col("year").is_between(1950, pl.col(received).dt.year() + 2)
    )


def clean_complaints(raw: pl.DataFrame) -> pl.DataFrame:
    """
    One row per complaint and vehicle.

    NHTSA repeats a complaint (same ODINO) once per component, so counting rows
    counts one driver several times.
    """
    return (
        raw.filter(pl.col("PROD_TYPE") == "V")
        .with_columns(
            *_vehicle_keys(),
            _yyyymmdd("LDATE").alias("received"),
            (pl.col("CRASH") == "Y").fill_null(False).alias("crash"),
            (pl.col("FIRE") == "Y").fill_null(False).alias("fire"),
            (pl.col("INJURED").cast(pl.Int64).fill_null(0) > 0).alias("injury"),
            (pl.col("DEATHS").cast(pl.Int64).fill_null(0) > 0).alias("death"),
            # "SERVICE BRAKES, HYDRAULIC:PEDALS" -> "SERVICE BRAKES, HYDRAULIC"
            pl.col("COMPDESC").fill_null("UNKNOWN OR OTHER").str.split(":").list.first().alias("component"),
        )
        .filter(_valid_vehicle("received"))
        .group_by(["ODINO", *KEYS])
        .agg(
            pl.col("received").min(),
            pl.col("crash", "fire", "injury", "death").any(),
            pl.col("component").unique().sort().alias("components"),
        )
    )


def clean_recalls(raw: pl.DataFrame) -> pl.DataFrame:
    """One row per recall campaign and vehicle, dated by when NHTSA received the report."""
    return (
        raw.filter(pl.col("RCLTYPECD") == "V")
        .with_columns(*_vehicle_keys(), _yyyymmdd("RCDATE").alias("recall_date"))
        .filter(_valid_vehicle("recall_date"))
        .group_by(["CAMPNO", *KEYS])
        .agg(pl.col("recall_date").min())
    )


def snapshot_features(complaints: pl.DataFrame, recalls: pl.DataFrame, snapshot: date) -> pl.DataFrame:
    """Everything known about each vehicle on the snapshot date, and nothing later."""
    window = complaints.filter(
        (pl.col("received") > snapshot - timedelta(days=LOOKBACK_DAYS)) & (pl.col("received") <= snapshot)
    )
    recent = pl.col("received") > snapshot - timedelta(days=RECENT_DAYS)
    groups = (
        window.group_by(KEYS)
        .agg(
            pl.len().cast(pl.Int64).alias("complaints_12m"),
            recent.sum().cast(pl.Int64).alias("complaints_3m"),
            pl.col("crash").mean().alias("crash_rate"),
            pl.col("fire").mean().alias("fire_rate"),
            pl.col("injury").mean().alias("injury_rate"),
            pl.col("death").mean().alias("death_rate"),
        )
        .filter(pl.col("complaints_12m") >= MIN_COMPLAINTS)
    )
    top_component = (
        window.explode("components", empty_as_null=True)
        .group_by([*KEYS, "components"])
        .agg(pl.len().alias("n"))
        .sort([*KEYS, "n", "components"], descending=[False, False, False, True, False])
        .group_by(KEYS, maintain_order=True)
        .agg(pl.col("components").first().alias("top_component"), pl.col("n").first().alias("top_n"))
    )
    past = (
        recalls.filter(pl.col("recall_date") <= snapshot)
        .group_by(KEYS)
        .agg(pl.len().cast(pl.Int64).alias("past_recalls"), pl.col("recall_date").max().alias("last_recall"))
    )
    earlier_90d = (pl.col("complaints_12m") - pl.col("complaints_3m")) * RECENT_DAYS / (LOOKBACK_DAYS - RECENT_DAYS)
    return (
        groups.join(top_component, on=KEYS, how="left")
        .join(past, on=KEYS, how="left")
        .with_columns(
            pl.lit(snapshot).alias("snapshot"),
            # Above 1 means complaints are arriving faster than earlier in the year.
            ((pl.col("complaints_3m") + 1) / (earlier_90d + 1)).alias("growth"),
            (pl.col("top_n") / pl.col("complaints_12m")).alias("top_component_share"),
            (snapshot.year - pl.col("year")).alias("vehicle_age"),
            pl.col("past_recalls").fill_null(0),
            # Stays null for a vehicle with no recall yet.
            (pl.lit(snapshot) - pl.col("last_recall")).dt.total_days().alias("days_since_recall"),
        )
        .drop("top_n", "last_recall")
    )


def add_label(features: pl.DataFrame, recalls: pl.DataFrame, snapshot: date) -> pl.DataFrame:
    """label = 1 if NHTSA receives a new recall for the vehicle within the horizon."""
    upcoming = (
        recalls.filter(
            (pl.col("recall_date") > snapshot)
            & (pl.col("recall_date") <= snapshot + timedelta(days=HORIZON_DAYS))
        )
        .group_by(KEYS)
        .agg(pl.col("recall_date").min().alias("next_recall"), pl.col("CAMPNO").sort().alias("next_campaigns"))
    )
    return features.join(upcoming, on=KEYS, how="left").with_columns(
        pl.col("next_recall").is_not_null().cast(pl.Int8).alias("label")
    )


def quarter_ends(start: date, end: date) -> list[date]:
    return pl.date_range(start.replace(day=1), end, "1mo", eager=True).dt.month_end().to_frame("d").filter(
        pl.col("d").dt.month().is_in([3, 6, 9, 12]) & pl.col("d").is_between(start, end)
    )["d"].to_list()


def build_snapshots(complaints: pl.DataFrame, recalls: pl.DataFrame) -> pl.DataFrame:
    """Use only quarters with a full year of history behind and a full horizon ahead."""
    first = complaints["received"].min() + timedelta(days=LOOKBACK_DAYS - 1)
    last = min(complaints["received"].max(), recalls["recall_date"].max() - timedelta(days=HORIZON_DAYS))
    dates = quarter_ends(first, last)
    if not dates:
        raise ValueError(f"No complete quarter between {first} and {last}")
    return pl.concat(
        [add_label(snapshot_features(complaints, recalls, d), recalls, d) for d in dates]
    ).sort(["snapshot", *KEYS])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--complaints", type=Path, default=Path("data/processed/complaints_filtered.parquet"))
    parser.add_argument("--recalls", type=Path, default=Path("data/processed/recalls.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/snapshots.parquet"))
    args = parser.parse_args()

    complaints = clean_complaints(pl.read_parquet(args.complaints))
    recalls = clean_recalls(pl.read_parquet(args.recalls))
    table = build_snapshots(complaints, recalls)
    table.write_parquet(args.out)

    print(f"{complaints.height:,} complaints, {recalls['CAMPNO'].n_unique():,} vehicle recall campaigns")
    print(f"Saved {table.height:,} rows to {args.out}, positive rate {table['label'].mean():.1%}")


if __name__ == "__main__":
    main()
