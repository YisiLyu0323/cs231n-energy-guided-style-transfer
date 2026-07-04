"""Summarize Method 2 metrics for a Milestone 3 slide table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_csv", required=True)
    parser.add_argument("--output_csv", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.metrics_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    metric_cols = [c for c in rows[0] if c not in {"pair_id", "variant"}]
    variants = sorted({row["variant"] for row in rows})
    summary_rows = []
    for variant in variants:
        variant_rows = [row for row in rows if row["variant"] == variant]
        summary = {"variant": variant}
        for col in metric_cols:
            values = [float(row[col]) for row in variant_rows if row[col] and row[col].lower() != "nan"]
            summary[f"{col}_mean"] = round(mean(values), 4) if values else float("nan")
            summary[f"{col}_std"] = round(stdev(values), 4) if len(values) > 1 else 0.0
        summary_rows.append(summary)

    output_csv = args.output_csv or str(Path(args.metrics_csv).with_name("method2_summary.csv"))
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    for row in summary_rows:
        print(row)
    print(f"Saved summary to {output_csv}")


if __name__ == "__main__":
    main()
