"""Recover the rehearsal lesson from B's forecast and let A practice alone again."""

import argparse
import copy
import gzip
import json
from pathlib import Path
from statistics import mean

import torch

from .encounter import DEV, run_seed, save_json, setup
from .musicians import (
    HISTORY,
    PRE_STEPS,
    REHEARSAL_STEPS,
    Musician,
    audition,
    batches,
    digest,
    examples,
    record,
    teach,
    whiten,
)
from .second_piece import archive_parents, episodes, fit_readout
from .summary import comparison

RESERVE = tuple(range(2401, 2421))
ARMS = (
    "trained",
    "untrained",
    "ordinary",
    "solo",
    "shuffled",
    "decoded",
    "reconstructed",
)


def restore(directory, arm, width, hashes):
    model = Musician(torch.zeros(2, HISTORY, 3, dtype=torch.float64), width, 0)
    model.load_state_dict(torch.load(directory / f"{arm}.pt", weights_only=True))
    assert digest(model) == hashes[arm]
    return model


@torch.no_grad()
def forecast_lesson(drummer, velocities):
    # Procrustes registration on rehearsal only. No A outputs or audition data.
    hidden = whiten(drummer.encode(velocities))
    physical = whiten(drummer(velocities))
    u, _, vh = torch.linalg.svd(physical.T @ hidden)
    recovered = physical @ (u @ vh)
    return (
        physical,
        recovered,
        {
            "decoder_singular_values": torch.linalg.svdvals(
                drummer.readout.weight
            ).tolist(),
            "max_target_error": float((recovered - hidden).abs().max()),
            "rotation": (u @ vh).tolist(),
        },
    )


@torch.no_grad()
def score(model, native, support, exam):
    sx, sy = support
    ex, truth = exam
    displacement = fit_readout(model.encode(sx), sy, model.encode(ex))
    position = audition(model, native.observed)
    return {
        "displacement": (displacement - truth).square().mean(-1).tolist(),
        "position": (position - native.truth).square().mean((1, 2)).tolist(),
    }, position


def continue_solo(seed, directory):
    parent = json.loads(gzip.decompress((directory / "scores.json.gz").read_bytes()))
    hashes = parent["state_sha256"]
    q, v = record(seed, "practice", 16)
    x, y = examples(q)
    velocities, _ = examples(v)
    drummer = restore(directory, "b_after", 3, hashes).requires_grad_(False)
    decoded, reconstructed, geometry = forecast_lesson(drummer, velocities)
    start = restore(directory, "a_before", 6, hashes)
    key = 10000 * seed
    practice = batches(len(y), REHEARSAL_STEPS, key + 913)
    models = {}
    for arm, lesson in (("decoded", decoded), ("reconstructed", reconstructed)):
        models[arm] = copy.deepcopy(start)
        teach(models[arm], x, y, practice, lesson)
    for arm in ARMS[:-2]:
        models[arm] = restore(directory, arm, 6, hashes)
    del drummer, decoded, reconstructed, velocities, q, v, lesson
    native, _ = record(seed, "audition", 48)
    sx, sy, _, _ = episodes(seed, "later", 24, 0.2)
    ex, _, truth, _ = episodes(seed, "later_test", 128, 0.2)
    further, _ = record(seed + 4000, "a", 32)
    xp, yp = examples(further)
    new_practice = batches(len(yp), PRE_STEPS, key + 970)
    result = {}
    for amount in (0, PRE_STEPS):
        scores, predictions = {}, {}
        for arm, model in models.items():
            if amount:
                teach(model, xp, yp, new_practice)
            scores[arm], predictions[arm] = score(model, native, (sx, sy), (ex, truth))
        result[str(amount)] = scores
        geometry[f"max_native_replay_error_{amount}"] = float(
            (predictions["trained"] - predictions["reconstructed"]).abs().max()
        )
    return {"seed": seed, "geometry": geometry, "by_solo_steps": result}


def summarize(rows):
    result = {}
    for amount in ("0", str(PRE_STEPS)):
        result[amount] = {}
        for task in ("position", "displacement"):
            values = {
                arm: [mean(row["by_solo_steps"][amount][arm][task]) for row in rows]
                for arm in ARMS
            }
            result[amount][task] = {
                "mean_mse": {arm: mean(v) for arm, v in values.items()},
                "trained_vs_untrained": comparison(
                    values["trained"], values["untrained"]
                ),
                "decoded_vs_ordinary": comparison(
                    values["decoded"], values["ordinary"]
                ),
                "trained_vs_decoded": comparison(values["trained"], values["decoded"]),
                "trained_vs_solo": comparison(values["trained"], values["solo"]),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("development", "fresh"))
    parser.add_argument("parents", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    setup()
    seeds = DEV if args.panel == "development" else RESERVE
    if args.panel == "fresh":
        args.parents.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in seeds:
        directory = args.parents / str(seed)
        if args.panel == "fresh":
            parent = run_seed(seed, args.parents)
            save_json(directory / "scores.json.gz", parent)
        rows.append(continue_solo(seed, directory))
    save_json(args.output / "paired.json.gz", rows)
    save_json(args.output / "summary.json", summarize(rows))
    if args.panel == "fresh":
        archive_parents(args.parents, seeds, args.output)


if __name__ == "__main__":
    main()
