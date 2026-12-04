"""Phase 0: download the UCI Adult data, verify checksums, validate, summarize.

Usage:
    python scripts/00_download_data.py [--force]

Writes the "phase0_data" section of results/metrics.json.
"""
import argparse
import sys

import _bootstrap  # noqa: F401  (adds src/ to sys.path)

from adult_ml import config, data, results_io


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = parser.parse_args()

    try:
        hashes = data.download_raw(force=args.force)
        train = data.load_split("train")
        test = data.load_split("test")
    except data.DataValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    pinned = all(name in config.EXPECTED_SHA256 for name in config.DATA_FILES)
    summary = {
        "source_url": config.DATA_URL,
        "sha256": hashes,
        "checksums_pinned": pinned,
        "train": data.summarize(train),
        "test": data.summarize(test),
        "model_features": config.MODEL_FEATURES,
        "model_features_no_capital": config.MODEL_FEATURES_NO_CAPITAL,
        "dropped_columns": config.DROPPED_COLUMNS,
        "fairness_only_columns": config.FAIRNESS_ONLY_COLUMNS,
    }
    results_io.update_metrics("phase0_data", summary)

    for split in ("train", "test"):
        s = summary[split]
        print(f"{split}: {s['n_rows']} rows, positive rate {s['positive_rate']:.4f}, "
              f"rows with missing values {s['rows_with_any_missing']}, "
              f"duplicates {s['duplicate_rows']}")
    if not pinned:
        print("WARNING: checksums are not pinned in config.EXPECTED_SHA256:")
        for name, digest in hashes.items():
            print(f"  {name!r}: {digest!r},")
    print(f"Wrote {config.METRICS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
