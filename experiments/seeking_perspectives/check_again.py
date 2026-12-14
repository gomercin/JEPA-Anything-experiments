"""Price one unsolicited check in actual later solo performances, with matched futures."""

import argparse
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.summary import comparison

from .audit import load
from .peer import CHANGE, choose, fit_models
from .workshop import (
    ARMS,
    CACHE,
    WEIGHTS,
    fresh_state,
    lesson,
    music,
    perform,
    schedule,
    soundcheck,
)

FUTURES = 24
HORIZON = 8


def checkpoint(row, m, h):
    state = fresh_state()
    grades = np.full(len(ARMS), 0.25)
    for r in row["paths"][f"{h}_0_responsive"][:CHANGE]:
        assert grades[5] == r["prior_peer"]
        arm = r["chosen"]
        state, q, _ = lesson(m, r["day"], h, state, arm, False, r["deadline"])
        assert q == r["heard_error"]
        if q is not None:
            grades[arm] = q
    return state, grades


def branches(seed, prior_stage, cache):
    fits = fit_models(prior_stage["ledger"])["responsive"]
    prefix = music(seed, 5, CHANGE, cache)
    m = music(seed, 7, FUTURES * HORIZON, cache, size=80)
    events = schedule(seed, FUTURES * HORIZON, 7)
    coins = np.random.default_rng(998763 + seed).random((FUTURES * HORIZON, 2))
    rows = []
    for h in (0, 2):
        initial, grade = checkpoint(prior_stage, prefix, h)
        for f in range(FUTURES):
            for mature in (False, True):
                for branch in ("ask", "forget", "alternative"):
                    state = initial.copy()
                    prior = grade.copy()
                    scores = []
                    acts = []
                    for j in range(HORIZON):
                        d = f * HORIZON + j
                        goal, deadline, menu = events[d]
                        menu = menu.copy()
                        if j == 0:
                            goal = 0
                            menu[5] = branch != "alternative"
                        check = soundcheck(m, d, h, state)
                        arm = choose(fits, check, deadline, prior, goal, menu)
                        if j == 0 and branch != "alternative":
                            arm = 5
                        elif j and coins[d, 0] < 0.15:
                            options = np.flatnonzero(menu)
                            arm = int(options[int(coins[d, 1] * len(options))])
                        state, q, _ = lesson(m, d, h, state, arm, mature, deadline)
                        if q is not None and not (j == 0 and branch == "forget"):
                            prior[arm] = q
                        acts.append(arm)
                        scores.append(float(WEIGHTS[goal] @ perform(m, d, h, state)[1]))
                    rows.append(
                        {
                            "h": h,
                            "future": f,
                            "mature": mature,
                            "branch": branch,
                            "actions": acts,
                            "mse": scores,
                        }
                    )
    return {"seed": seed, "parent": m.parent, "rows": rows}


def means(row):
    summary = {}
    for h in (0, 2):
        for world in ("unknown", "developed", "unchanged"):
            trials = [
                r
                for r in row["rows"]
                if r["h"] == h
                and (world == "unknown" or r["mature"] == (world == "developed"))
            ]
            for branch in ("ask", "forget", "alternative"):
                cells = [r for r in trials if r["branch"] == branch]
                for metric, span in (
                    ("now", slice(0, 1)),
                    ("later", slice(1, 8)),
                    ("whole", slice(0, 8)),
                ):
                    summary[f"{h}_{world}_{branch}_{metric}"] = float(
                        np.mean([r["mse"][span] for r in cells])
                    )
    return summary


def summarize(rows):
    vals = [means(r) for r in rows]
    panel = {k: [r[k] for r in vals] for k in vals[0]}
    effects = {}
    for h in (0, 2):
        for world in ("unknown", "developed", "unchanged"):
            for alternative in ("alternative", "forget"):
                for metric in ("now", "later", "whole"):
                    cat = f"{h}_{world}"
                    effects[f"{cat}_{alternative}_{metric}"] = comparison(
                        panel[f"{cat}_ask_{metric}"],
                        panel[f"{cat}_{alternative}_{metric}"],
                    )
    return {
        "mse": {k: float(np.mean(v)) for k, v in panel.items()},
        "contrasts": effects,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["development", "fresh"])
    parser.add_argument("parents", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    setup()
    rows = []
    for seed in DEV if a.panel == "development" else RESERVE:
        row = branches(seed, load(a.parents / f"{seed}.json.gz"), a.cache)
        save_json(a.output / f"{seed}.json.gz", row)
        rows.append(row)
    save_json(a.output / "summary.json", summarize(rows))


if __name__ == "__main__":
    main()
