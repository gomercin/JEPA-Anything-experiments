"""Charge the actual exploratory performances against a rule that can start immediately."""

import argparse
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import save_json, setup

from .audit import load
from .selection import SPAN, TRAIN, beginnings, competence_values, data_days, start
from .workshop import (
    ARMS,
    CACHE,
    TEACHER,
    WEIGHTS,
    lesson,
    music,
    perform,
    schedule,
    soundcheck,
)


def cost(seed, row, cache):
    m = music(seed, 1, data_days(TRAIN), cache)
    sched = schedule(seed, TRAIN, 1)
    prefixes = beginnings(seed, 1, TRAIN // SPAN)
    # The ordinary heuristic starts without fitted coefficients or past outcomes.
    empty_grade = np.full(len(ARMS), 0.25)
    out = {}
    for policy in ("paid_exploration", "ordinary_from_start"):
        errors = []
        contacts = updates = 0
        for i, (goal, deadline, avail) in enumerate(sched):
            block, offset = divmod(i, SPAN)
            d = block * (SPAN + 1) + offset + 1
            if offset == 0:
                h, prep = prefixes[block]
                state = start(m, d - 1, h, prep)
            if policy == "paid_exploration":
                arm, check, _, gain, _ = row["ledger"][i]
                assert np.allclose(check, soundcheck(m, d, h, state), atol=1e-14)
            else:
                values = competence_values(
                    WEIGHTS[goal], deadline, soundcheck(m, d, h, state), empty_grade
                )
                arm = int(np.where(avail, values, -np.inf).argmax())
            before = perform(m, d, h, state)[0]
            state, q, n = lesson(m, d, h, state, arm, True, deadline)
            measured, actual = perform(m, d, h, state)
            if policy == "paid_exploration":
                assert np.allclose(before - measured, gain, atol=1e-14)
            elif q is not None:
                empty_grade[arm] += 0.35 * (q - empty_grade[arm])
            contacts += int(arm in TEACHER)
            updates += n
            errors.append(float(WEIGHTS[goal] @ actual))
        out[policy] = {
            "consultations": contacts,
            "target_vectors": updates,
            "mse": errors,
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("--cache", type=Path, default=CACHE)
    a = p.parse_args()
    setup()
    results = {}
    for file in sorted(a.panel.glob("[0-9]*.json.gz")):
        row = load(file)
        results[row["seed"]] = cost(row["seed"], row, a.cache)
    save_json(a.panel / "costs.json", results)
