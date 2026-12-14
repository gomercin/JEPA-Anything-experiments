"""Credit in a shared room with two independently practicing musicians."""

import argparse
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.summary import interval
from experiments.seeking_perspectives.peer import choose
from experiments.seeking_perspectives.workshop import (
    CACHE,
    ORACLE,
    PRIVATE,
    WEIGHTS,
    music,
    perform,
    schedule,
)

from .room import attention_check, independent, ordinary, practice
from .tape import partial_offers, practice_record

SPLIT = 100003


def listen(voices, backing, room, prior):
    # The mixed microphone reports a sum. Under two simultaneous players it cannot
    # tell which one contributed which note. An empty room supplies no discrepancy.
    count = room.sum(axis=1)
    sound = (voices * room).sum(axis=1)
    visible = count > 0
    errs = ((sound[visible] / count[visible] - backing[visible]) / 4) ** 2
    pooled = (prior + errs.sum()) / (1 + len(errs))
    own = []
    for player in range(2):
        alone = (count == 1) & room[:, player]
        err = ((sound[alone] - backing[alone]) / 4) ** 2
        own.append((prior + err.sum()) / (1 + len(err)))
    return own, pooled, sound.tolist()


def run(seed, cache):
    _, state, prior, _, fits = independent(seed, cache)
    donors, tapes, backing, _ = practice_record(seed, cache)
    m = music(seed, SPLIT, 32, cache)
    partial = partial_offers(seed, donors["one_voice"], m, SPLIT)
    rng = np.random.default_rng(seed + 974301)
    rows = []
    for day, (goal, deadline, menu) in enumerate(schedule(seed, 32, SPLIT)):
        # No evaluator selects a passage. Four consecutive ordinary steps; the
        # shared-room roster and public question are drawn independently of playing.
        start = int(rng.integers(128, 157))
        steps = np.arange(start, start + 4)
        channels = np.arange(4) % 3
        room = rng.random((4, 2)) < 0.70
        ref = backing[steps, channels]
        ensemble = tapes["ensemble"][steps, channels]
        specialist = tapes["one_voice"][steps, channels]
        pair = np.column_stack([ensemble, specialist])
        checks = [attention_check(m, day, state, paid) for paid in (False, True)]
        tables = {}
        for paid in (False, True):
            table = {}
            for arm in np.flatnonzero(menu):
                for key, field in (
                    (("ensemble", m), ("one_voice", partial))
                    if arm == 5
                    else ((str(arm), m),)
                ):
                    child = practice(field, day, state, int(arm), True, deadline, paid)
                    table[key] = [
                        float(WEIGHTS[goal] @ perform(m, day, 2, child, ix)[1])
                        for ix in (ORACLE, slice(32, 80))
                    ]
            tables[str(int(paid))] = table
        for identify in (0, 1):
            notes = pair if identify == 0 else pair[:, ::-1]
            credit, pooled, sound = listen(notes, ref, room, prior[5])
            # Both players present on the same passages. The acoustic record must
            # be exactly invariant under the role exchange, including its chronology.
            merged = notes.sum(axis=1)
            assert np.array_equal(merged, pair.sum(axis=1))
            mixed_grade = (prior[5] + np.sum(((merged / 2 - ref) / 4) ** 2)) / 5
            chosen = {}
            nomination = {}
            for rule, grades in {
                "separate_turns": credit,
                "mixed_only": [mixed_grade] * 2,
                "anonymous_turns": [pooled] * 2,
                "previous": [prior[5]] * 2,
                "private": [prior[5]] * 2,
                "conventional": [prior[5]] * 2,
            }.items():
                player = int(np.argmin(grades))
                grade = prior.copy()
                grade[5] = grades[player]
                paid = rule in ("separate_turns", "mixed_only", "anonymous_turns")
                check = checks[int(paid)]
                allowed = (
                    menu & np.isin(np.arange(len(menu)), PRIVATE)
                    if rule == "private"
                    else menu
                )
                if rule == "conventional":
                    arm = ordinary(check, deadline, grade, goal, allowed)
                else:
                    arm = choose(fits, check, deadline, grade, goal, allowed)
                nomination[rule] = player
                chosen[rule] = (
                    ("ensemble" if player == identify else "one_voice")
                    if arm == 5
                    else str(arm)
                )
            rows.append(
                {
                    "day": day,
                    "goal": goal,
                    "ensemble_player": identify,
                    "menu": np.flatnonzero(menu).tolist(),
                    "start": start,
                    "room": room.astype(int).tolist(),
                    "backing": ref.tolist(),
                    "mixture": sound,
                    "full_overlap": merged.tolist(),
                    "grade": credit,
                    "nomination": nomination,
                    "chosen": chosen,
                    "forks": tables,
                }
            )
    return {"seed": seed, "rows": rows}


def summarize(rows):
    by_seed = []
    for family in rows:
        rec = family["rows"]
        v = {}
        for rule in rec[0]["chosen"]:
            paid = int(rule in ("separate_turns", "mixed_only", "anonymous_turns"))
            v["correct_" + rule] = float(
                np.mean([r["nomination"][rule] == r["ensemble_player"] for r in rec])
            )
            v["solo_" + rule] = float(
                np.mean([r["forks"][str(paid)][r["chosen"][rule]][1] for r in rec])
            )
        by_seed.append(v)
    out = {k: interval([f[k] for f in by_seed]) for k in by_seed[0]}
    out["attribution_gain"] = interval(
        [f["correct_separate_turns"] - f["correct_mixed_only"] for f in by_seed]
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
