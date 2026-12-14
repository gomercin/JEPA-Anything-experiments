"""Cross the identities of the first teacher and the returning velocity learner."""

import argparse
import copy
import time
from pathlib import Path
from statistics import mean

import torch

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import restore
from experiments.developing_perspectives.musicians import (
    Musician,
    batches,
    digest,
    examples,
    record,
    teach,
    whiten,
)
from experiments.developing_perspectives.second_piece import (
    NEW,
    fit_readout,
    level_and_trend,
)
from experiments.developing_perspectives.summary import comparison

from .reunion import ReturnedB, bank, errors, linear, parent_hashes, rehearse


def other(seed):
    stranger = seed + 20000
    _, tracks = record(stranger, "b", 32)
    x, y = examples(tracks)
    key = 10000 * stranger
    model = Musician(x, 3, key + 902)
    initial = copy.deepcopy(model).requires_grad_(False)
    teach(model, x, y, batches(len(y), 160, key + 912))
    return {"trained": model.requires_grad_(False), "untrained": initial}


def new_piece(sx, ex, support, test):
    predictions = {"0": torch.zeros_like(test.turn_truth)}
    for n in (12, 24, 96):
        predictions[str(n)] = linear(sx[:n], support.turn[:n], ex, 0.01)
    return {k: errors(p, test.turn_truth) for k, p in predictions.items()}


def family(seed, cache):
    directory = cache / str(seed)
    old = "development/paired.json.gz" if seed in DEV else "second/parents.json.gz"
    hashes = parent_hashes(seed, cache, old)
    drummers = {
        "original": {
            name: restore(directory, ck, 3, hashes).requires_grad_(False)
            for name, ck in (("trained", "b_after"), ("untrained", "b_before"))
        },
        "other": other(seed),
    }
    start = restore(directory, "a_before", 6, hashes)
    first, partner = record(seed, "practice", 16)
    q, y = examples(first)
    v, _ = examples(partner)
    xsolo, ysolo = examples(record(seed + 4000, "a", 32)[0])
    key = 10000 * seed
    a = bank(seed + 30000, "a_lessons", 24, 12, True)
    meet = bank(seed + 30000, "reunion", 16, 12, False)
    solo = bank(seed + 30000, "b_solo", 32, 12, False)
    support = bank(seed + 30000, "b_lessons", 96, 12, True)
    test = bank(seed + 30000, "exam", 128, 12, True)
    targets = {}
    result = {
        "seed": seed,
        "parent_hashes": hashes,
        "donors": {},
        "teachers": {},
        "receivers": {},
    }
    for mentor, states in drummers.items():
        result["donors"][mentor] = {state: digest(m) for state, m in states.items()}
        for state, m in states.items():
            learner = copy.deepcopy(start)
            teach(learner, q, y, batches(len(q), 80, key + 913), whiten(m.encode(v)))
            first_hash = digest(learner)
            if mentor == "original":
                assert first_hash == hashes[state]
            teach(learner, xsolo, ysolo, batches(len(xsolo), 160, key + 970))
            with torch.no_grad():
                target = fit_readout(
                    learner.encode(a.q),
                    a.displacement,
                    learner.encode(torch.cat([meet.q, test.q])),
                )
                name = mentor + "_" + state
                targets[name] = target[: len(meet.t)]
                result["teachers"][name] = {
                    "first_hash": first_hash,
                    "later_hash": digest(learner),
                    "offered": errors(target[len(meet.t) :], test.truth),
                }
    # Preserve the original solo/ordinary A counterfactuals for the new piece, too.
    for arm in ("solo", "ordinary"):
        model = restore(directory, arm, 6, hashes)
        teach(model, xsolo, ysolo, batches(len(xsolo), 160, key + 970))
        with torch.no_grad():
            targets[arm] = fit_readout(
                model.encode(a.q), a.displacement, model.encode(meet.q)
            )
    targets["echo_only"] = None  # The target depends on which B returns.
    for identity, states in drummers.items():
        b = states["trained"]
        result["receivers"][identity] = {}
        for arm, target in targets.items():
            student = ReturnedB(b)
            if arm == "echo_only":
                target = b(meet.v)
            rehearse(student, meet, batches(len(meet.t), 80, key + 980), target)
            rehearse(student, solo, batches(len(solo.t), 160, key + 981), None)
            with torch.no_grad():
                native, direct = student(test.v)
                sx = torch.cat(student(support.v), -1)
                result["receivers"][identity][arm] = {
                    "direct": errors(direct, test.truth),
                    "native": errors(native, test.native_truth),
                    "turn": new_piece(
                        sx, torch.cat([native, direct], -1), support, test
                    ),
                    "hash": digest(student),
                }
    scale = torch.tensor([1, 1, 1, 10, 10, 10])
    result["velocity_trend"] = new_piece(
        level_and_trend(support.v) * scale,
        level_and_trend(test.v) * scale,
        support,
        test,
    )
    return result


def score_arm(row, receiver, teacher, task):
    arm = row["receivers"][receiver][teacher]
    return mean(arm["direct"] if task == "direct" else arm["turn"]["24"])


def summarize(rows):
    out = {}
    for task in ("direct", "turn"):
        values = {
            k: []
            for k in (
                "own_trained",
                "other_trained",
                "own_untrained",
                "other_untrained",
                "ordinary",
                "solo",
                "echo_only",
            )
        }
        for r in rows:
            for state in ("trained", "untrained"):
                for assignment in ("own", "other"):
                    pair = []
                    for pupil, stranger in (
                        ("original", "other"),
                        ("other", "original"),
                    ):
                        mentor = pupil if assignment == "own" else stranger
                        pair.append(score_arm(r, pupil, mentor + "_" + state, task))
                    values[assignment + "_" + state].append(mean(pair))
            for common in ("ordinary", "solo", "echo_only"):
                values[common].append(
                    mean(score_arm(r, p, common, task) for p in r["receivers"])
                )
        if task == "turn":
            values["velocity_trend"] = [mean(r["velocity_trend"]["24"]) for r in rows]
        out[task] = {
            "mean_mse": {k: mean(v) for k, v in values.items()},
            "own_trained_vs": {
                k: comparison(values["own_trained"], v)
                for k, v in values.items()
                if k != "own_trained"
            },
            "other_trained_vs_other_untrained": comparison(
                values["other_trained"], values["other_untrained"]
            ),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("development", "crossed"))
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=False)
    setup()
    started = time.monotonic()
    rows = []
    for seed in DEV if args.panel == "development" else NEW:
        rows.append(family(seed, args.cache))
        print(seed, flush=True)
    save_json(args.output / "paired.json.gz", rows)
    save_json(args.output / "summary.json", summarize(rows))
    save_json(
        args.output / "run.json",
        {"seconds": time.monotonic() - started, "seeds": [r["seed"] for r in rows]},
    )


if __name__ == "__main__":
    main()
