"""What can A learn to hear in the changing motion with the drummer absent?"""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

import torch

from .encounter import ARMS, DEV, run_seed, save_json, setup
from .musicians import HISTORY, Musician, digest, generator, record, ridge
from .summary import comparison

NEW = tuple(range(1601, 1621))
COUNTS = (0, 12, 24, 48, 96)


def changes(track):
    # At t, score the displacement q[t+12] - q[t+4], centered on the old B horizon.
    return (
        track.observed[:, 4:-4],
        track.future[:, 8:] - track.future[:, :-8],
        track.truth[:, 8:] - track.truth[:, :-8],
    )


def episodes(seed, role, count, coupling):
    positions, _ = record(seed, role, count, coupling)
    x, noisy, clean = changes(positions)
    # One independently drawn forecast origin per trajectory; coupled worlds share it.
    key = 10000 * seed + {"later": 960, "later_test": 961}[role]
    ix = torch.randint(x.shape[1], (count,), generator=generator(key))
    rows = torch.arange(count)
    return x[rows, ix], noisy[rows, ix], clean[rows, ix], (ix + 11).tolist()


def level_and_trend(x):
    weight = torch.arange(HISTORY, dtype=x.dtype) - (HISTORY - 1) / 2
    return torch.cat(
        (x.mean(-2), (x * weight[:, None]).sum(-2) / weight.square().sum()), -1
    )


def fit_readout(code, labels, exam):
    # Full-column least squares with intercept. For full rank this is invariant to
    # every invertible affine reparameterization of the frozen six-dimensional code.
    center, offset = code.mean(0), labels.mean(0)
    solution = torch.linalg.lstsq(code - center, labels - offset, driver="gelsd")
    if int(solution.rank) != code.shape[1]:
        raise ValueError("Support design lost rank")
    return (exam - center) @ solution.solution + offset


def classical_reference(seed):
    # Ordinary old-relationship calibration shared by all soloists in the adaptation test.
    banks = [changes(record(seed, role, 16)[0]) for role in ("a", "practice")]
    x = torch.cat([h.flatten(0, 1) for h, _, _ in banks])
    y = torch.cat([y.flatten(0, 1) for _, y, _ in banks])
    return ridge(x, y)


def load_encoders(parent, scores):
    codes = {"level_trend": level_and_trend}
    dummy = torch.zeros(2, HISTORY, 3, dtype=torch.float64)
    for arm in ARMS:
        model = Musician(dummy, 6, 0).requires_grad_(False)
        model.load_state_dict(torch.load(parent / f"{arm}.pt", weights_only=True))
        assert digest(model) == scores["state_sha256"][arm]
        codes[arm] = model.encode
    return codes


@torch.no_grad()
def solo_pieces(seed, parent):
    owned = json.loads(gzip.decompress((parent / "scores.json.gz").read_bytes()))
    encoders = load_encoders(parent, owned)
    old_rule = classical_reference(seed)
    result = {}
    for task, coupling, warm_start in (
        ("changing_motion", 0.2, False),
        ("changed_coupling", 0.8, True),
        ("old_coupling_warm", 0.2, True),
        ("new_coupling_cold", 0.8, False),
    ):
        sx, sy, _, support_times = episodes(seed, "later", 96, coupling)
        ex, _, truth, exam_times = episodes(seed, "later_test", 128, coupling)
        if warm_start:
            base, initial_prediction = old_rule(sx), old_rule(ex)
        else:
            base, initial_prediction = torch.zeros_like(sy), torch.zeros_like(truth)
        scores = {}
        for arm, encode in encoders.items():
            support, exam = encode(sx), encode(ex)
            scores[arm] = {}
            for n in COUNTS:
                prediction = initial_prediction
                if n:
                    correction = fit_readout(support[:n], sy[:n] - base[:n], exam)
                    prediction = prediction + correction
                scores[arm][str(n)] = (prediction - truth).square().mean(-1).tolist()
        result[task] = {
            "per_exam_trajectory": scores,
            "support_origins": support_times,
            "exam_origins": exam_times,
        }
    return {"seed": seed, "tasks": result}


def summarize_curves(rows):
    results = {}
    for task in rows[0]["tasks"]:
        samples = [row["tasks"][task]["per_exam_trajectory"] for row in rows]

        curves = {
            arm: {
                str(n): [mean(sample[arm][str(n)]) for sample in samples]
                for n in COUNTS
            }
            for arm in samples[0]
        }
        results[task] = {
            "mean_mse": {
                arm: {k: mean(v) for k, v in curve.items()}
                for arm, curve in curves.items()
            },
            "trained_vs": {
                arm: {
                    str(n): comparison(curves["trained"][str(n)], curve[str(n)])
                    for n in COUNTS
                    if n
                }
                for arm, curve in curves.items()
                if arm != "trained"
            },
            "gain_over_start": {
                arm: {
                    str(n): comparison(curve[str(n)], curve["0"]) for n in COUNTS if n
                }
                for arm, curve in curves.items()
            },
        }
    return results


def archive_parents(parents, seeds, output):
    rows = [
        json.loads(
            gzip.decompress((parents / str(seed) / "scores.json.gz").read_bytes())
        )
        for seed in seeds
    ]
    save_json(output / "parents.json.gz", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("development", "fresh"))
    parser.add_argument("parents", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    setup()
    seeds = DEV if args.panel == "development" else NEW
    if args.panel == "fresh":
        args.parents.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in seeds:
        directory = args.parents / str(seed)
        if args.panel == "fresh":
            parent = run_seed(seed, args.parents)
            save_json(directory / "scores.json.gz", parent)
        rows.append(solo_pieces(seed, directory))
    save_json(args.output / "paired.json.gz", rows)
    save_json(args.output / "summary.json", summarize_curves(rows))
    if args.panel == "fresh":
        archive_parents(args.parents, seeds, args.output)


if __name__ == "__main__":
    main()
