from pathlib import Path

import polars as pl


def parse_date_column(s: pl.Series) -> pl.Series:
    """The raw NHTSA complaint file stores dates as YYYYMMDD integers, not as strings."""
    return s.cast(pl.Utf8).str.strptime(pl.Date, format="%Y%m%d", strict=False)


def clean_vehicle_text(s: pl.Series) -> pl.Series:
    """Normalize make/model strings to consistent uppercase text for grouping."""
    return (
        s.fill_null("")
        .cast(pl.Utf8)
        .str.to_uppercase()
        .str.replace_all(r"[^A-Z0-9 ]+", " ")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


def build_group_labels(
    input_path: Path = Path("data/processed/complaints_filtered.parquet"),
    output_path: Path = Path("data/processed/vehicle_group_labels.parquet"),
) -> pl.DataFrame:
    """
    Aggregate the complaint feed to vehicle groups and create a risk label.

    Why this is the right next step:
    - The raw data is complaint-level, but recall prediction is usually done at the
      vehicle-group level: make + model + year.
    - We want the model to learn patterns such as: 'This exact vehicle group has
      many complaints, repeated safety issues, and severe outcomes.'
    - A complaint-level model would leak repeated records and would not map well to
      a vehicle-level prediction problem.
    """
    df = pl.read_parquet(input_path)

    # Keep only columns relevant to grouping and safety severity.
    df = df.select(
        [
            "MAKETXT",
            "MODELTXT",
            "YEARTXT",
            "COMPDESC",
            "CDESCR",
            "FAILDATE",
            "CRASH",
            "FIRE",
            "INJURED",
            "DEATHS",
            "OCCURENCES",
        ]
    )

    df = df.with_columns(
        pl.col("YEARTXT").cast(pl.Int64, strict=False).alias("year"),
        clean_vehicle_text(pl.col("MAKETXT")).alias("make"),
        clean_vehicle_text(pl.col("MODELTXT")).alias("model"),
        parse_date_column(pl.col("FAILDATE")).alias("fail_date"),
    )

    # Convert status-like strings into numeric indicators.
    df = df.with_columns(
        pl.col("CRASH").fill_null("N").cast(pl.Utf8).str.to_uppercase().eq("Y").cast(pl.Int8).alias("crash_flag"),
        pl.col("FIRE").fill_null("N").cast(pl.Utf8).str.to_uppercase().eq("Y").cast(pl.Int8).alias("fire_flag"),
        pl.col("INJURED").fill_null("N").cast(pl.Utf8).str.to_uppercase().eq("Y").cast(pl.Int8).alias("injury_flag"),
        pl.col("DEATHS").fill_null("N").cast(pl.Utf8).str.to_uppercase().eq("Y").cast(pl.Int8).alias("death_flag"),
    )

    df = df.with_columns(
        pl.col("OCCURENCES").cast(pl.Int64, strict=False).fill_null(1).alias("occurrences"),
    )

    # Add a compact text feature for defect pattern detection.
    defect_text = (
        pl.col("COMPDESC").fill_null("")
        .cast(pl.Utf8)
        .str.to_lowercase()
        .str.replace_all(r"[^a-z0-9 ]+", " ")
        .str.replace_all(r"\s+", " ")
        + " "
        + pl.col("CDESCR").fill_null("").cast(pl.Utf8).str.to_lowercase()
    )
    df = df.with_columns(defect_text.alias("defect_text"))

    # Flag the truly severe complaint outcomes.
    df = df.with_columns(
        (pl.col("crash_flag") + pl.col("fire_flag") + pl.col("injury_flag") + pl.col("death_flag")).alias("severity_score")
    )

    # Aggregate into vehicle groups. We are predicting risk by vehicle family, not by complaint row.
    grouped = (
        df.group_by(["make", "model", "year"])
        .agg(
            complaints_count=pl.len(),
            serious_count=pl.sum("severity_score"),
            crash_count=pl.sum("crash_flag"),
            fire_count=pl.sum("fire_flag"),
            injury_count=pl.sum("injury_flag"),
            death_count=pl.sum("death_flag"),
            first_seen=pl.min("fail_date"),
            last_seen=pl.max("fail_date"),
        )
        .sort(["make", "model", "year"])
    )

    # Decision rule for a risk label: unusually high complaint volume OR severe outcomes.
    # This gives a binary target to train on while avoiding the common mistake of using
    # raw complaint counts alone without severity weighting.
    q90_complaints = grouped["complaints_count"].quantile(0.90)
    q90_serious = grouped["serious_count"].quantile(0.90)
    q90_injury = grouped["injury_count"].quantile(0.90)

    grouped = grouped.with_columns(
        (
            (pl.col("complaints_count") >= q90_complaints)
            | (pl.col("serious_count") >= q90_serious)
            | (pl.col("injury_count") >= q90_injury)
            | (pl.col("death_count") > 0)
        )
        .cast(pl.Int8)
        .alias("risk_label")
    )

    # Add a few trainable numeric features for the next modeling stage.
    grouped = grouped.with_columns(
        (pl.col("complaints_count") / (pl.col("complaints_count") + 1)).alias("complaint_density"),
        (pl.col("serious_count") / pl.col("complaints_count").clip(lower_bound=1)).alias("severity_rate"),
        (pl.col("death_count") / pl.col("complaints_count").clip(lower_bound=1)).alias("death_rate"),
        (pl.col("injury_count") / pl.col("complaints_count").clip(lower_bound=1)).alias("injury_rate"),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    grouped.write_parquet(output_path)
    print(f"Saved {grouped.height:,} vehicle groups to {output_path}")
    print(grouped.head())
    return grouped


if __name__ == "__main__":
    build_group_labels()
