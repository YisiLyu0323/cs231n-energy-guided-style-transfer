from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path


def test_summarize_metrics_writes_variant_means(tmp_path: Path) -> None:
    metrics_csv = tmp_path / "method2_metrics.csv"
    output_csv = tmp_path / "summary.csv"
    rows = [
        {
            "pair_id": 0,
            "variant": "baseline",
            "lpips_content_distance": 0.45,
            "clip_style_similarity": 0.70,
        },
        {
            "pair_id": 1,
            "variant": "baseline",
            "lpips_content_distance": 0.35,
            "clip_style_similarity": 0.80,
        },
        {
            "pair_id": 0,
            "variant": "combined",
            "lpips_content_distance": 0.25,
            "clip_style_similarity": 0.84,
        },
    ]

    with metrics_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    script = Path(__file__).resolve().parents[1] / "src" / "summarize_metrics.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--metrics_csv",
            str(metrics_csv),
            "--output_csv",
            str(output_csv),
        ],
        check=True,
    )

    with output_csv.open(newline="") as f:
        summary = {row["variant"]: row for row in csv.DictReader(f)}

    assert summary["baseline"]["lpips_content_distance_mean"] == "0.4"
    assert summary["baseline"]["clip_style_similarity_mean"] == "0.75"
    assert summary["combined"]["lpips_content_distance_mean"] == "0.25"
