"""Descriptive seed scores and paired intervals; individual trajectories stay in the archive."""

import argparse
import gzip
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from .encounter import save_json


def interval(values):
    # Fixed panels only; two-sided 95% Student critical values (3 or 19 df).
    critical = {4: 3.182446, 20: 2.093024}[len(values)]
    center = mean(values)
    half = critical * stdev(values) / sqrt(len(values))
    return {
        "mean": center,
        "ci": [center - half, center + half],
        "positive": sum(v > 0 for v in values),
        "values": values,
    }


def comparison(trained, reference):
    return {
        "absolute": interval([b - a for a, b in zip(trained, reference, strict=True)]),
        "fraction": interval(
            [(b - a) / b for a, b in zip(trained, reference, strict=True)]
        ),
    }


def summarize(rows):
    scores = {
        arm: [mean(row["a_exam_mse_by_trajectory"][arm]) for row in rows]
        for arm in rows[0]["a_exam_mse_by_trajectory"]
    }
    return {
        "seeds": [row["seed"] for row in rows],
        "mean_mse": {arm: mean(v) for arm, v in scores.items()},
        "trained_vs": {
            arm: comparison(scores["trained"], v)
            for arm, v in scores.items()
            if arm != "trained"
        },
        "b_mean_mse": {
            arm: mean(row["b_exam"][arm] for row in rows)
            for arm in ("before", "after", "ordinary", "persistence")
        },
        "weakest_b_singular_sd": min(
            row["b_exam"]["after_spectrum"][-1] for row in rows
        ),
        "weakest_a_singular_sd": min(
            s[-1] for row in rows for s in row["a_representation_spectra"].values()
        ),
        "seconds": sum(row["seconds"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel_dir", type=Path)
    parser.add_argument("evidence_dir", type=Path)
    args = parser.parse_args()
    args.evidence_dir.mkdir(parents=True, exist_ok=False)
    rows = [
        json.loads(gzip.decompress(path.read_bytes()))
        for path in sorted(args.panel_dir.glob("*/scores.json.gz"))
    ]
    save_json(args.evidence_dir / "paired.json.gz", rows)
    save_json(args.evidence_dir / "summary.json", summarize(rows))
    (args.evidence_dir / "environment.json").write_bytes(
        (args.panel_dir / "environment.json").read_bytes()
    )


if __name__ == "__main__":
    main()
