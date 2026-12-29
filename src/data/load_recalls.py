"""
Load the NHTSA recalls file into one row per recall campaign and vehicle.

Usage:
    python -m src.data.load_recalls --input data/raw/FLAT_RCL_POST_2010.zip

Field list: https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt
"""

import argparse
import zipfile
from pathlib import Path

import polars as pl

RCL_COLUMNS = [
    "RECORD_ID", "CAMPNO", "MAKETXT", "MODELTXT", "YEARTXT", "MFGCAMPNO",
    "COMPNAME", "MFGNAME", "BGMAN", "ENDMAN", "RCLTYPECD", "POTAFF",
    "ODATE", "INFLUENCED_BY", "MFGTXT", "RCDATE", "DATEA", "RPNO", "FMVSS",
    "DESC_DEFECT", "CONEQUENCE_DEFECT", "CORRECTIVE_ACTION", "NOTES",
    "RCL_CMPT_ID", "MFR_COMP_NAME", "MFR_COMP_DESC", "MFR_COMP_PTNO",
    "DO_NOT_DRIVE", "PARK_OUTSIDE",
]


def read_recalls(input_path: Path) -> pl.DataFrame:
    """Read the tab-delimited file, zipped or not. Everything stays text here."""
    options = dict(
        has_header=False,
        separator="\t",
        schema={c: pl.Utf8 for c in RCL_COLUMNS},
        quote_char=None,
        encoding="utf8-lossy",
    )
    if input_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(input_path) as zf:
            inner = next(n for n in zf.namelist() if n.upper().endswith(".TXT"))
            return pl.read_csv(zf.read(inner), **options)
    return pl.read_csv(input_path, **options)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/processed/recalls.parquet"))
    args = parser.parse_args()

    df = read_recalls(args.input)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(args.out)
    print(f"Saved {df.height:,} rows, {df['CAMPNO'].n_unique():,} campaigns to {args.out}")
    print(f"Report dates: {df['RCDATE'].min()} to {df['RCDATE'].max()}")


if __name__ == "__main__":
    main()
