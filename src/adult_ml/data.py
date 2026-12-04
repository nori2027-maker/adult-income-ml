"""Download, verify, load, and validate the UCI Adult dataset.

Hard problems (missing file, checksum mismatch, wrong columns, unknown labels)
raise DataValidationError so a run never silently trains on bad data.
Soft problems (missing values, duplicates) are counted and reported.
"""
import hashlib
import io
import urllib.request
import zipfile

import pandas as pd

from . import config


class DataValidationError(Exception):
    """Raised when raw data does not match the expected schema or checksum."""


# --- Download ----------------------------------------------------------------
def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw(force: bool = False, timeout: int = 60) -> dict:
    """Download the UCI zip and extract the needed files into data/raw/.

    Returns {filename: sha256}. Skips the download if all files already exist,
    unless force=True.
    """
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    targets = {name: config.DATA_RAW / name for name in config.DATA_FILES}

    if force or not all(p.exists() for p in targets.values()):
        try:
            with urllib.request.urlopen(config.DATA_URL, timeout=timeout) as resp:
                payload = resp.read()
        except OSError as exc:
            raise DataValidationError(
                f"Could not download {config.DATA_URL}: {exc}. "
                "Check your network connection, or place the files "
                f"{list(config.DATA_FILES)} in {config.DATA_RAW} manually."
            ) from exc

        try:
            archive = zipfile.ZipFile(io.BytesIO(payload))
        except zipfile.BadZipFile as exc:
            raise DataValidationError("Downloaded file is not a valid zip.") from exc

        with archive:
            members = set(archive.namelist())
            for name, path in targets.items():
                # Extract by exact member name only (no path traversal possible).
                if name not in members:
                    raise DataValidationError(f"{name} not found in the zip.")
                path.write_bytes(archive.read(name))

    return verify_checksums()


def verify_checksums() -> dict:
    """Compare each raw file with its pinned SHA-256 (if one is pinned)."""
    hashes = {}
    for name in config.DATA_FILES:
        path = config.DATA_RAW / name
        if not path.exists():
            raise DataValidationError(
                f"{path} is missing. Run: python scripts/00_download_data.py"
            )
        digest = sha256_of(path)
        expected = config.EXPECTED_SHA256.get(name)
        if expected is not None and digest != expected:
            raise DataValidationError(
                f"Checksum mismatch for {name}: expected {expected}, got {digest}. "
                "The upstream file has changed; results may not reproduce."
            )
        hashes[name] = digest
    return hashes


# --- Load --------------------------------------------------------------------
def load_split(split: str) -> pd.DataFrame:
    """Load 'train' (adult.data) or 'test' (adult.test) as a clean DataFrame.

    Cleaning steps:
      * strip the spaces that follow every comma in the raw files;
      * treat '?' as missing (NaN);
      * skip the non-data first line of adult.test;
      * remove the trailing '.' on adult.test labels ('>50K.' -> '>50K');
      * add a binary `target` column (1 = income > 50K).
    """
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    path = config.DATA_RAW / ("adult.data" if split == "train" else "adult.test")
    if not path.exists():
        raise DataValidationError(
            f"{path} is missing. Run: python scripts/00_download_data.py"
        )

    df = pd.read_csv(
        path,
        header=None,
        names=config.COLUMNS,
        skipinitialspace=True,
        na_values="?",
        skiprows=1 if split == "test" else 0,
        comment=None,
        skip_blank_lines=True,
    )
    df[config.TARGET_RAW] = df[config.TARGET_RAW].astype("string").str.rstrip(".")
    validate(df, split)
    df[config.TARGET] = (df[config.TARGET_RAW] == config.POSITIVE_LABEL).astype(int)
    return df


# --- Validate ----------------------------------------------------------------
def validate(df: pd.DataFrame, split: str) -> None:
    """Raise DataValidationError on any hard schema problem."""
    problems = []

    if list(df.columns[: len(config.COLUMNS)]) != config.COLUMNS:
        problems.append(f"unexpected columns: {list(df.columns)}")

    expected_rows = config.EXPECTED_ROWS[split]
    if len(df) != expected_rows:
        problems.append(f"expected {expected_rows} rows, found {len(df)}")

    labels = set(df[config.TARGET_RAW].dropna().unique())
    unknown = labels - {config.POSITIVE_LABEL, config.NEGATIVE_LABEL}
    if unknown:
        problems.append(f"unknown income labels: {sorted(unknown)}")
    if df[config.TARGET_RAW].isna().any():
        problems.append("missing income labels")

    for col in config.NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"column {col} is not numeric")
            continue
        lo, hi = config.NUMERIC_RANGES[col]
        if lo is not None and (df[col] < lo).any():
            problems.append(f"{col} has values below {lo}")
        if hi is not None and (df[col] > hi).any():
            problems.append(f"{col} has values above {hi}")
        if df[col].isna().any():
            problems.append(f"{col} has missing values")

    if problems:
        raise DataValidationError(f"{split} split failed validation: " + "; ".join(problems))


def summarize(df: pd.DataFrame) -> dict:
    """Soft-quality report: size, class balance, missing values, duplicates."""
    missing = df[config.COLUMNS].isna().sum()
    return {
        "n_rows": int(len(df)),
        "n_positive": int(df[config.TARGET].sum()),
        "positive_rate": round(float(df[config.TARGET].mean()), 4),
        "missing_values_by_column": {k: int(v) for k, v in missing.items() if v > 0},
        "rows_with_any_missing": int(df[config.COLUMNS].isna().any(axis=1).sum()),
        "duplicate_rows": int(df.duplicated(subset=config.COLUMNS).sum()),
    }
