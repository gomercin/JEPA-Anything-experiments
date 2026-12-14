"""Audit the archived rows and regenerate one complete life from each fresh panel."""

import gzip
import json
import math
import tempfile
from pathlib import Path
from statistics import mean, stdev

from .encounter import run_seed, save_json, setup
from .forecast_lesson import continue_solo
from .second_piece import solo_pieces

EVIDENCE = Path(__file__).parent / "evidence"


def read(path):
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_text())


def audit_pair(rows, reference, treated, expected):
    differences = []
    for row in rows:
        a, b = reference(row), treated(row)
        assert len(a) == len(b) and all(math.isfinite(x) and x >= 0 for x in (*a, *b))
        differences.append(1 - mean(b) / mean(a))
    assert len(differences) == 20
    center = mean(differences)
    half = 2.093024 * stdev(differences) / math.sqrt(20)
    for value, saved in zip(
        [center, center - half, center + half],
        [expected["mean"], *expected["ci"]],
        strict=True,
    ):
        assert math.isclose(value, saved, abs_tol=1e-12)


def check_archives():
    first = read(EVIDENCE / "first/paired.json.gz")
    report = read(EVIDENCE / "first/summary.json")
    audit_pair(
        first,
        lambda r: r["a_exam_mse_by_trajectory"]["untrained"],
        lambda r: r["a_exam_mse_by_trajectory"]["trained"],
        report["trained_vs"]["untrained"]["fraction"],
    )
    second = read(EVIDENCE / "second/paired.json.gz")
    curves = read(EVIDENCE / "second/summary.json")
    for task, result in curves.items():
        for n in ("12", "24", "48", "96"):
            samples = [r["tasks"][task]["per_exam_trajectory"] for r in second]
            for sample in samples:
                assert all(
                    arm["0"] == sample["trained"]["0"] for arm in sample.values()
                )
            by_arm = [
                {arm: curve[n] for arm, curve in sample.items()} for sample in samples
            ]
            audit_pair(
                by_arm,
                lambda r: r["untrained"],
                lambda r: r["trained"],
                result["trained_vs"]["untrained"][n]["fraction"],
            )
    final = read(EVIDENCE / "lesson/paired.json.gz")
    summary = read(EVIDENCE / "lesson/summary.json")
    for amount, tasks in summary.items():
        for task, result in tasks.items():
            samples = [
                {
                    arm: scores[task]
                    for arm, scores in r["by_solo_steps"][amount].items()
                }
                for r in final
            ]
            audit_pair(
                samples,
                lambda r: r["untrained"],
                lambda r: r["trained"],
                result["trained_vs_untrained"]["fraction"],
            )
            audit_pair(
                samples,
                lambda r: r["ordinary"],
                lambda r: r["decoded"],
                result["decoded_vs_ordinary"]["fraction"],
            )
    ids = [[r["seed"] for r in group] for group in (first, second, final)]
    assert ids == [list(range(start, start + 20)) for start in (801, 1601, 2401)]


def replay():
    setup()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for folder, seed, sequel in (
            ("first", 801, None),
            ("second", 1601, solo_pieces),
            ("lesson", 2401, continue_solo),
        ):
            archive = "parents.json.gz" if sequel else "paired.json.gz"
            expected = read(EVIDENCE / folder / archive)[0]
            current = run_seed(seed, out)
            directory = out / str(seed)
            save_json(directory / "scores.json.gz", current)
            expected.pop("seconds")
            current.pop("seconds")
            assert current == expected, f"Original encounter changed on seed {seed}"
            if sequel:
                assert (
                    sequel(seed, directory)
                    == read(EVIDENCE / folder / "paired.json.gz")[0]
                )
            print(
                f"Seed {seed}: checkpoint hashes and all recorded forecasts reproduced."
            )


if __name__ == "__main__":
    check_archives()
    replay()
