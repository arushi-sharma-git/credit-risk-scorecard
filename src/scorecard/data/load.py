"""Chunked CSV loading and Parquet caching for Lending Club data."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scorecard.config import Settings

logger = logging.getLogger(__name__)

# Columns needed for modeling, split, target, deduplication, and ablations
MODELING_RAW_COLUMNS: list[str] = [
    "id",
    "loan_amnt",
    "term",
    "installment",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "loan_status",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
    "application_type",
    # Optional ablation columns (excluded by default in cleaning/selection)
    "grade",
    "sub_grade",
    "int_rate",
    "fico_range_low",
    "fico_range_high",
]

RAW_DTYPES: dict[str, str] = {
    "id": "string",
    "loan_amnt": "float64",
    "term": "string",
    "installment": "float64",
    "emp_length": "string",
    "home_ownership": "string",
    "annual_inc": "float64",
    "verification_status": "string",
    "issue_d": "string",
    "loan_status": "string",
    "purpose": "string",
    "addr_state": "string",
    "dti": "float64",
    "delinq_2yrs": "float64",
    "earliest_cr_line": "string",
    "inq_last_6mths": "float64",
    "mths_since_last_delinq": "float64",
    "mths_since_last_record": "float64",
    "open_acc": "float64",
    "pub_rec": "float64",
    "revol_bal": "float64",
    "revol_util": "string",
    "total_acc": "float64",
    "mort_acc": "float64",
    "pub_rec_bankruptcies": "float64",
    "application_type": "string",
    "grade": "string",
    "sub_grade": "string",
    "int_rate": "string",
    "fico_range_low": "float64",
    "fico_range_high": "float64",
}


def get_csv_columns(raw_path: Path) -> list[str]:
    """Read only the header row of the raw CSV file."""
    return list(pd.read_csv(raw_path, nrows=0).columns)


def load_raw_subset(
    cfg: Settings,
    force_refresh: bool = False,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    """Load the required columns from raw CSV with Parquet caching.

    Reads only `MODELING_RAW_COLUMNS` present in the CSV via chunked reading,
    writes a compressed Parquet cache under `data/processed/`, and returns the
    DataFrame. Subsequent calls read directly from Parquet unless `force_refresh=True`.
    """
    raw_path = cfg.resolve_path(cfg.paths.raw_data)
    processed_dir = cfg.resolve_path(cfg.paths.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_path = processed_dir / "lending_club_subset.parquet"

    if cache_path.exists() and not force_refresh:
        logger.info("Loading cached parquet subset from %s", cache_path)
        return pd.read_parquet(cache_path)

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. "
            "Place accepted_2007_to_2018Q4.csv in data/raw/ and re-run."
        )

    available_cols = set(get_csv_columns(raw_path))
    usecols = [c for c in MODELING_RAW_COLUMNS if c in available_cols]
    dtype_map = {c: RAW_DTYPES[c] for c in usecols if c in RAW_DTYPES}

    logger.info("Reading %d columns from %s in chunks of %d", len(usecols), raw_path, chunksize)
    compression = "gzip" if str(raw_path).endswith(".gz") else "infer"

    writer: pq.ParquetWriter | None = None
    total_rows = 0
    try:
        for chunk in pd.read_csv(
            raw_path,
            usecols=usecols,
            dtype=dtype_map,
            chunksize=chunksize,
            low_memory=False,
            compression=compression,
        ):
            # Convert pandas nullable string columns to standard object/str for consistent arrow schema
            for col in chunk.columns:
                if pd.api.types.is_string_dtype(chunk[col].dtype):
                    chunk[col] = chunk[col].astype("object")
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(cache_path, table.schema, compression="snappy")
            else:
                table = table.cast(writer.schema)
            writer.write_table(table)
            total_rows += len(chunk)
    finally:
        if writer is not None:
            writer.close()

    logger.info("Cached %d rows to %s", total_rows, cache_path)
    return pd.read_parquet(cache_path)
