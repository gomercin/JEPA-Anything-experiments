"""Run a new, whole-trajectory development or confirmation panel from the repo root."""

import argparse
import copy
import gzip
import json
import platform
import sys
import time
from pathlib import Path

import torch

from .musicians import (
    PRE_STEPS,
    REHEARSAL_STEPS,
    Musician,
    audition,
    batches,
    digest,
    examples,
    record,
    ridge,
    spectrum,
    teach,
    whiten,
)

DEV = (101, 102, 103, 104)
FRESH = tuple(range(801, 821))
ARMS = ("solo", "raw", "ordinary", "untrained", "trained", "shuffled", "extra_solo")


def save_json(path, data):
    raw = (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode()
    if path.suffix == ".gz":
        raw = gzip.compress(raw, mtime=0)
    path.write_bytes(raw)


def checkpoint(directory, name, model):
    torch.save(model.state_dict(), directory / f"{name}.pt")
    return digest(model)


def mse(pred, truth):
    return float((pred - truth).square().mean())


def run_seed(seed, output):
    start = time.monotonic()
    directory = output / str(seed)
    directory.mkdir()
    key = 10000 * seed
    a, _ = record(seed, "a", 16)
    _, b = record(seed, "b", 32)
    rehearsal, partner = record(seed, "practice", 16)
    extra, _ = record(seed, "extra", 32)
    _, b_exam = record(seed, "qualification", 32)
    x_a, y_a = examples(a)
    x_b, y_b = examples(b)
    x, y = examples(rehearsal)
    v, _ = examples(partner)
    drummer = Musician(x_b, 3, key + 902)
    untrained = copy.deepcopy(drummer).requires_grad_(False)
    hashes = {"b_before": checkpoint(directory, "b_before", untrained)}
    teach(drummer, x_b, y_b, batches(len(y_b), PRE_STEPS, key + 912))
    drummer.requires_grad_(False)
    hashes["b_after"] = checkpoint(directory, "b_after", drummer)
    linear_teacher = ridge(x_b, y_b)
    with torch.no_grad():
        b_scores = {
            "before": mse(untrained(b_exam.observed), b_exam.truth),
            "after": mse(drummer(b_exam.observed), b_exam.truth),
            "persistence": mse(b_exam.observed[..., -1, :], b_exam.truth),
            "ordinary": mse(linear_teacher(b_exam.observed), b_exam.truth),
            "before_spectrum": spectrum(untrained.encode(b_exam.observed)),
            "after_spectrum": spectrum(drummer.encode(b_exam.observed)),
        }
        code = drummer.encode(partner.observed)
        # One nonzero cyclic shift of whole trajectories, identical time origin.
        shift = 1 + seed % (len(code) - 1)
        targets = {
            "raw": whiten(v[:, -1]),
            "ordinary": whiten(linear_teacher(v)),
            "untrained": whiten(untrained.encode(v)),
            "trained": whiten(code),
            "shuffled": whiten(code.roll(shift, 0)),
        }
    clarinet = Musician(x_a, 6, key + 901)
    teach(clarinet, x_a, y_a, batches(len(x_a), PRE_STEPS, key + 911))
    hashes["a_before"] = checkpoint(directory, "a_before", clarinet)
    model_count = sum(p.numel() for p in clarinet.parameters())
    teacher_count = sum(p.numel() for p in drummer.parameters())
    indices = batches(len(y), REHEARSAL_STEPS, key + 913)
    # Only A's native models survive rehearsal. There is no state across windows.
    models = {}
    for arm in ARMS:
        learner = copy.deepcopy(clarinet)
        if arm == "extra_solo":
            xe, ye = examples(extra)
            teach(learner, xe, ye, batches(len(xe), PRE_STEPS, key + 914))
        teach(learner, x, y, indices, targets.get(arm))
        hashes[arm] = checkpoint(directory, arm, learner)
        models[arm] = learner
    assert (
        digest(drummer) == hashes["b_after"] and digest(untrained) == hashes["b_before"]
    )
    del drummer, untrained, targets, code, partner, v, b, b_exam, linear_teacher
    # Construct the audition only after all musicians leave the rehearsal room.
    exam, _ = record(seed, "audition", 48)
    delay = ridge(torch.cat([x_a, x]), torch.cat([y_a, y]))
    predictions = {arm: audition(model, exam.observed) for arm, model in models.items()}
    predictions.update(
        before=audition(clarinet, exam.observed),
        delay=delay(exam.observed),
        persistence=exam.observed[..., -1, :],
    )
    per_track = {
        arm: (pred - exam.truth).square().mean((1, 2)).tolist()
        for arm, pred in predictions.items()
    }
    delta = (predictions["untrained"] - predictions["trained"]).square().mean(-1).sqrt()
    cases = {}
    for label, flat in (("closest", delta.argmin()), ("furthest", delta.argmax())):
        i, j = divmod(int(flat), delta.shape[1])
        cases[label] = {
            "trajectory": i,
            "origin": j + 7,
            "target_time": j + 15,
            "rms_prediction_difference": float(delta[i, j]),
            "position_history": exam.observed[i, j].tolist(),
            "target": exam.truth[i, j].tolist(),
            "predictions": {
                arm: pred[i, j].tolist() for arm, pred in predictions.items()
            },
        }
    return {
        "seed": seed,
        "b_exam": b_scores,
        "a_exam_mse_by_trajectory": per_track,
        "a_representation_spectra": {
            arm: spectrum(model.encode(exam.observed)) for arm, model in models.items()
        },
        "shuffled_trajectory_shift": shift,
        "cases": cases,
        "state_sha256": hashes,
        "seconds": time.monotonic() - start,
        "a_parameters": model_count,
        "b_parameters": teacher_count,
    }


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("development", "fresh"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    setup()
    seeds = DEV if args.panel == "development" else FRESH
    metadata = {
        "panel": args.panel,
        "seeds": seeds,
        "torch": str(torch.__version__),
        "python": sys.version,
        "platform": platform.platform(),
    }
    save_json(args.output / "environment.json", metadata)
    for seed in seeds:
        result = run_seed(seed, args.output)
        save_json(args.output / str(seed) / "scores.json.gz", result)
        print(
            seed,
            {
                k: round(sum(v) / len(v), 5)
                for k, v in result["a_exam_mse_by_trajectory"].items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
