"""
Load a locally downloaded NHTSA complaints file (e.g. one of the
COMPLAINTS_RECEIVED_YYYY-YYYY.zip 5-year chunks, or an already-extracted
.txt) — same tab-delimited, no-header layout as the full FLAT_CMPL file.

Usage:
    python -m src.data.local_load_complaints \
        --input data/raw/COMPLAINTS_RECEIVED_2020-2024.txt data/raw/COMPLAINTS_RECEIVED_2025-2026.zip

Output defaults to data/processed/complaints_filtered.parquet, which is where
the notebooks and feature scripts read from.
"""

import argparse
import zipfile
from pathlib import Path

import polars as pl

# Same 51-field schema as CMPL.txt (https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt)
CMPL_COLUMNS = [
    "CMPLID", "ODINO", "MFR_NAME", "MAKETXT", "MODELTXT", "YEARTXT",
    "CRASH", "FAILDATE", "FIRE", "INJURED", "DEATHS", "COMPDESC",
    "CITY", "STATE", "VIN", "DATEA", "LDATE", "MILES", "OCCURENCES",
    "CDESCR", "CMPL_TYPE", "POLICE_RPT_YN", "PURCH_DT", "ORIG_OWNER_YN",
    "ANTI_BRAKES_YN", "CRUISE_CONT_YN", "NUM_CYLS", "DRIVE_TRAIN",
    "FUEL_SYS", "FUEL_TYPE", "TRANS_TYPE", "VEH_SPEED", "DOT",
    "TIRE_SIZE", "LOC_OF_TIRE", "TIRE_FAIL_TYPE", "ORIG_EQUIP_YN",
    "MANUF_DT", "SEAT_TYPE", "RESTRAINT_TYPE", "DEALER_NAME",
    "DEALER_TEL", "DEALER_CITY", "DEALER_STATE", "DEALER_ZIP",
    "PROD_TYPE", "REPAIRED_YN", "MEDICAL_ATTN", "VEHICLES_TOWED_YN",
    "STATE_OF_INCIDENT", "VEHICLE_OPERATOR",
]

# Fixed types, so files from different years always stack. Everything else stays text.
INT_COLUMNS = {
    "CMPLID", "ODINO", "YEARTXT", "FAILDATE", "INJURED", "DEATHS",
    "DATEA", "LDATE", "MILES", "OCCURENCES",
}
CMPL_SCHEMA = {c: pl.Int64 if c in INT_COLUMNS else pl.Utf8 for c in CMPL_COLUMNS}


def read_any(input_path: Path) -> pl.DataFrame:
    """Handle either a .zip (extract the inner .txt) or a plain .txt/.tsv file."""
    if input_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(input_path) as zf:
            inner_name = [n for n in zf.namelist() if n.upper().endswith(".TXT")][0]
            with zf.open(inner_name) as f:
                return pl.read_csv(
                    f,
                    has_header=False,
                    separator="\t",
                    schema=CMPL_SCHEMA,
                    quote_char=None,
                    encoding="utf8-lossy",
                    ignore_errors=True,
                )
    return pl.read_csv(
        input_path,
        has_header=False,
        separator="\t",
        schema=CMPL_SCHEMA,
        quote_char=None,
        encoding="utf8-lossy",
        ignore_errors=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--makes", nargs="*", default=None, help="Optional make filter, e.g. TOYOTA HONDA")
    parser.add_argument("--out", type=Path, default=Path("data/processed/complaints_filtered.parquet"))
    args = parser.parse_args()

    df = pl.concat([read_any(p) for p in args.input]).unique("CMPLID", keep="last", maintain_order=True)
    print(f"Loaded {df.height:,} rows, {df.width} columns.")
    print("Column check — first row:")
    print(df.head(1))

    if args.makes:
        makes_upper = {m.upper() for m in args.makes}
        before = df.height
        df = df.filter(pl.col("MAKETXT").str.to_uppercase().is_in(list(makes_upper)))
        print(f"Filtered by make: {before:,} -> {df.height:,} rows")

    print(f"Year range in file: {df['YEARTXT'].min()} - {df['YEARTXT'].max()}")
    print(f"Distinct makes: {df['MAKETXT'].n_unique()}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(args.out)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()