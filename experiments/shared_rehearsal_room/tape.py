"""Overhear one unaddressed fragment of a colleague's actual independent optimization."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from experiments.coupled_oscillators.noise_data import add_noise
from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.musicians import (
    batches,
    digest,
    examples,
    record,
    teach,
)
from experiments.developing_perspectives.summary import interval
from experiments.returning_perspectives.reunion import bank
from experiments.seeking_perspectives.peer import choose
from experiments.seeking_perspectives.workshop import (
    CACHE,
    ORACLE,
    PRIVATE,
    WEIGHTS,
    models,
    music,
    perform,
    schedule,
)

from .room import (
    attention_check,
    hear,
    independent,
    note,
    ordinary,
    practice,
)

SPLIT = 100002
FUTURES = 12
HORIZON = 8
RULES = (
    "previous",
    "scheduled",
    "conventional",
    "private",
    "paid_stale",
    "fixed_voice",
    "rotate",
    "forget",
    "selective",
    "scheduled_private",
)
WORLDS = ("unchanged", "ensemble", "one_voice")


def practice_record(seed, cache):
    # Reuse the production training entry point and attach a passive microphone
    # to the readout. Its hook cannot alter a gradient, a batch or a forecast.
    peer = models(seed, cache)[5]
    stranger = seed + 20000
    _, tracks = record(stranger, "b", 32)
    x, y = examples(tracks)
    indices = batches(len(y), 160, 10000 * stranger + 912)
    # A separate listener transducer on the same recorded backing. No private label
    # is delivered across the room. Noise stays tied to a physical track and time.
    backing = add_noise(tracks.truth, 0.13, 930000731 + seed).reshape(-1, 3)
    heard_backing = note(backing[indices[:, 0]].numpy())
    tapes = {}
    donors = {}
    for world in WORLDS:
        model = copy.deepcopy(peer["untrained"]).requires_grad_(True)
        emitted = []

        def microphone(_module, _args, output, sink=emitted):
            sink.append(note(output[0].detach().numpy()))

        hook = model.readout.register_forward_hook(microphone)
        if world == "ensemble":
            teach(model, x, y, indices)
        elif world == "unchanged":
            with torch.no_grad():
                for batch in indices:
                    model(x[batch])
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
            for batch in indices:
                optimizer.zero_grad(set_to_none=True)
                notes = model(x[batch])
                torch.mean((notes[:, 0] - y[batch, 0]) ** 2).backward()
                optimizer.step()
        hook.remove()
        if world != "one_voice":
            expected = peer["trained" if world == "ensemble" else "untrained"]
            assert digest(model) == digest(expected)
        donors[world] = model.requires_grad_(False)
        tapes[world] = np.asarray(emitted)
    return donors, tapes, heard_backing, indices[:, 0].tolist()


def excerpt(tape, backing, end, rotate):
    step = np.arange(end - 4, end)
    axes = np.arange(4) % 3 if rotate else np.zeros(4, dtype=int)
    return tape[step, axes], backing[step, axes]


@torch.no_grad()
def partial_offers(seed, model, m, split=SPLIT):
    # Replace only the partner's potential lesson in the one-part practice world.
    out = copy.copy(m)
    out.offers = m.offers.copy()
    for block, first in enumerate(range(0, len(m.features), 16)):
        span = slice(first, first + 16)
        days, size = m.features[span].shape[:2]
        key = 400000 + seed * 1000 + split * 100 + block
        passage = bank(key, "exam", days * size, 12, True)
        out.offers[span, :, 3] = model(passage.v).reshape(days, size, 3).numpy()
    return out


def may_listen(fits, check, prior, goal, deadline, menu):
    if not menu[5]:
        return False
    possible = prior.copy()
    possible[5] = 0
    return (
        choose(fits, check, deadline, prior, goal, menu) != 5
        and choose(fits, check, deadline, possible, goal, menu) == 5
    )


def future(m, initial, prior, fits, sched, coins, f, world, rule, excerpt_error):
    state = initial.copy()
    grades = prior.copy()
    log = []
    scheduled = False
    private_menu = np.isin(np.arange(len(grades)), PRIVATE)
    for j in range(HORIZON):
        day = f * HORIZON + j
        goal, deadline, menu = sched[day]
        would_hear = may_listen(
            fits, attention_check(m, day, state, True), grades, goal, deadline, menu
        )
        paid = j == 0 and (
            rule in ("fixed_voice", "rotate", "forget", "paid_stale")
            or (rule == "selective" and would_hear)
        )
        if paid and rule != "paid_stale":
            grades[5] = excerpt_error
        check = attention_check(m, day, state, paid)
        deliberate = choose(fits, check, deadline, grades, goal, menu)
        # Re-evaluate the exact old tape with the current B, on this public menu.
        # These ablation choices are logged only; they never become feedback.
        stale = grades.copy()
        stale[5] = prior[5]
        no_tape = choose(fits, check, deadline, stale, goal, menu)
        if rule == "conventional":
            deliberate = ordinary(check, deadline, grades, goal, menu)
        elif rule in ("private", "scheduled_private"):
            deliberate = choose(
                fits, check, deadline, grades, goal, menu & private_menu
            )
        if (
            rule in ("scheduled", "scheduled_private")
            and not scheduled
            and menu[5]
            and goal != 2
        ):
            deliberate = 5
            scheduled = True
        random = coins[day, 0] < 0.15 and rule not in (
            "private",
            "conventional",
            "scheduled_private",
        )
        options = np.flatnonzero(menu)
        arm = int(options[int(coins[day, 1] * len(options))]) if random else deliberate
        mature = world != "unchanged"
        child = practice(m, day, state, arm, mature, deadline, paid)
        grade = None
        if arm in (3, 4, 5, 6):
            idx = {3: 0, 4: 1, 5: 2 + int(mature), 6: 4}[arm]
            head = 0 if arm >= 5 else 1
            grade = float(
                np.mean((m.offers[day, :16, idx] - m.personal[day, :16, head]) ** 2)
            )
            grades[arm] = grade
        if j == 0 and rule == "forget" and arm != 5:
            grades[5] = prior[5]
        # Independent intervention at a reached state. Both forks rehearse and then
        # lose the partner. The fallback includes the original conventional teachers.
        comparison = None
        if menu[5] and rule in ("rotate", "fixed_voice", "selective"):
            without = menu.copy()
            without[5] = False
            fallback = choose(fits, check, deadline, stale, goal, without)
            forks = [
                practice(m, day, state, k, mature, deadline, paid)
                for k in (5, fallback)
            ]
            comparison = {
                "fallback": fallback,
                "audit": [perform(m, day, 2, b, ORACLE)[1].tolist() for b in forks],
                "exam": [perform(m, day, 2, b)[1].tolist() for b in forks],
            }
        state = child
        log.append(
            {
                "goal": goal,
                "present": bool(menu[5]),
                "paid": paid,
                "random": bool(random),
                "investigate": deliberate,
                "chosen": arm,
                "no_tape": no_tape,
                "q": grade,
                "mse": perform(m, day, 2, state)[1].tolist(),
                "fork": comparison,
            }
        )
    return log


def run(seed, cache):
    _, initial, prior, _, fits = independent(seed, cache)
    donors, tapes, backing, tracks = practice_record(seed, cache)
    m = music(seed, SPLIT, FUTURES * HORIZON, cache)
    partial = partial_offers(seed, donors["one_voice"], m)
    sched = schedule(seed, FUTURES * HORIZON, SPLIT)
    coins = np.random.default_rng(873011 + seed).random((FUTURES * HORIZON, 2))
    paths = {}
    for world in WORLDS:
        scores = [
            hear(*excerpt(tapes[world], backing, 160, rotate))
            for rotate in (False, True)
        ]
        paths[world] = {}
        for rule in RULES:
            q = scores[int(rule != "fixed_voice")]
            field = partial if world == "one_voice" else m
            paths[world][rule] = [
                future(field, initial, prior, fits, sched, coins, f, world, rule, q)
                for f in range(FUTURES)
            ]
    return {
        "seed": seed,
        "parent": m.parent,
        "hashes": {w: digest(b) for w, b in donors.items()},
        "training_rows": tracks,
        "backing": backing.tolist(),
        "training_notes": {w: v.tolist() for w, v in tapes.items()},
        "paths": paths,
    }


def metrics(r):
    out = {}
    for world, paths in r["paths"].items():
        for rule, futures in paths.items():
            days = [d for life in futures for d in life]
            out[f"{world}_{rule}"] = float(
                np.mean([WEIGHTS[d["goal"]] @ d["mse"] for d in days])
            )
            out[f"ask_{world}_{rule}"] = float(
                np.mean([d["investigate"] == 5 for d in days if d["present"]])
            )
            out[f"pay_{world}_{rule}"] = float(
                np.mean([life[0]["paid"] for life in futures])
            )
        for rotate in (False, True):
            tape = np.asarray(r["training_notes"][world])
            backing = np.asarray(r["backing"])
            out[f"q_{world}_{int(rotate)}"] = hear(*excerpt(tape, backing, 160, rotate))
    return out


def summarize(rows):
    by_seed = [metrics(r) for r in rows]
    out = {k: interval([f[k] for f in by_seed]) for k in by_seed[0]}
    for rule in RULES:
        for comparison in (
            "previous",
            "private",
            "conventional",
            "paid_stale",
            "scheduled",
            "forget",
        ):

            ratios = []
            for f in by_seed:
                base = sum(f[f"{world}_{comparison}"] for world in WORLDS)
                score = sum(f[f"{world}_{rule}"] for world in WORLDS)
                ratios.append((base - score) / base)
            out[f"gain_{rule}_vs_{comparison}"] = interval(ratios)
    for key in ("q_one_voice", "q_ensemble", "q_unchanged"):
        out[f"{key}_rotation"] = interval(
            [f[key + "_1"] - f[key + "_0"] for f in by_seed]
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("development", "fresh"))
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, default=CACHE)
    a = p.parse_args()
    setup()
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEV if a.panel == "development" else RESERVE:
        row = run(seed, a.cache)
        save_json(a.output / f"{seed}.json.gz", row)
        rows.append(row)
    save_json(a.output / "summary.json", summarize(rows))
