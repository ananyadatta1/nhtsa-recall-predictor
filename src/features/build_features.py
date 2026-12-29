from pathlib import Path

import polars as pl


TRAIN_PATH = Path("data/processed/train_groups.parquet")
TEST_PATH = Path("data/processed/test_groups.parquet")
OUT_DIR = Path("data/processed")


def _add_frequency_features(df: pl.DataFrame, make_freq: pl.DataFrame, model_freq: pl.DataFrame) -> pl.DataFrame:
    df = df.join(make_freq, on="make", how="left").join(model_freq, on="model", how="left")

    df = df.with_columns(
        pl.col("make_freq").fill_null(0.0).alias("make_freq"),
        pl.col("model_freq").fill_null(0.0).alias("model_freq"),
    )
    return df


def _add_time_and_behavior_features(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        ((pl.col("last_seen") - pl.col("first_seen")).dt.total_days().cast(pl.Float64).fill_null(0.0)).alias("span_days"),
        ((pl.col("last_seen").dt.year() - pl.col("year").cast(pl.Int32)).cast(pl.Float64)).alias("vehicle_age_years"),
        pl.when(pl.col("death_count") > 0).then(1.0).otherwise(0.0).alias("has_death"),
        pl.when(pl.col("injury_count") > 0).then(1.0).otherwise(0.0).alias("has_injury"),
        pl.when(pl.col("crash_count") > 0).then(1.0).otherwise(0.0).alias("has_crash"),
        pl.when(pl.col("fire_count") > 0).then(1.0).otherwise(0.0).alias("has_fire"),
        pl.col("complaints_count").cast(pl.Float64).alias("complaints_count_f"),
        pl.col("serious_count").cast(pl.Float64).alias("serious_count_f"),
        pl.col("crash_count").cast(pl.Float64).alias("crash_count_f"),
        pl.col("fire_count").cast(pl.Float64).alias("fire_count_f"),
        pl.col("injury_count").cast(pl.Float64).alias("injury_count_f"),
        pl.col("death_count").cast(pl.Float64).alias("death_count_f"),
    )


def prepare_model_data(train_df: pl.DataFrame, test_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    make_freq = (
        train_df.group_by("make")
        .len()
        .with_columns((pl.col("len") / pl.lit(train_df.height)).alias("make_freq"))
        .select(["make", "make_freq"])
    )
    model_freq = (
        train_df.group_by("model")
        .len()
        .with_columns((pl.col("len") / pl.lit(train_df.height)).alias("model_freq"))
        .select(["model", "model_freq"])
    )

    def _finalize(df: pl.DataFrame) -> pl.DataFrame:
        df = _add_frequency_features(df, make_freq, model_freq)
        df = _add_time_and_behavior_features(df)

        return df.select(
            [
                "year",
                "make_freq",
                "model_freq",
                "complaints_count_f",
                "serious_count_f",
                "crash_count_f",
                "fire_count_f",
                "injury_count_f",
                "death_count_f",
                "complaint_density",
                "severity_rate",
                "death_rate",
                "injury_rate",
                "span_days",
                "vehicle_age_years",
                "has_death",
                "has_injury",
                "has_crash",
                "has_fire",
                "risk_label",
            ]
        )

    return _finalize(train_df), _finalize(test_df)


def main() -> None:
    train_df = pl.read_parquet(TRAIN_PATH)
    test_df = pl.read_parquet(TEST_PATH)

    train_ready, test_ready = prepare_model_data(train_df, test_df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_ready.write_parquet(OUT_DIR / "train_features.parquet")
    test_ready.write_parquet(OUT_DIR / "test_features.parquet")

    print(f"Train feature rows: {train_ready.height}")
    print(f"Test feature rows: {test_ready.height}")
    print(f"Train positive rate: {float(train_ready['risk_label'].mean())}")
    print(f"Test positive rate: {float(test_ready['risk_label'].mean())}")
    print(train_ready.head())


if __name__ == "__main__":
    main()
