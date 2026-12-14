"""Overhear ordinary warm-ups before deciding whether to give a peer the rehearsal."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.summary import interval
from experiments.seeking_perspectives.audit import load
from experiments.seeking_perspectives.check_again import checkpoint
from experiments.seeking_perspectives.peer import choose, fit_models
from experiments.seeking_perspectives.selection import competence_values
from experiments.seeking_perspectives.workshop import (
    CACHE,
    ORACLE,
    PRIVATE,
    WEIGHTS,
    fit_step,
    lesson,
    losses,
    music,
    perform,
    predict,
    schedule,
)

HERE = Path(__file__).parent
PREVIOUS = HERE.parent / "seeking_perspectives" / "evidence"
SPLIT = 100001
POLICIES = (
    "previous",
    "private",
    "conventional",
    "scheduled",
    "random",
    "attend_old",
    "hear",
    "mispaired",
    "surprise",
    "error",
    "ordinary_hear",
    "direct",
)


def archive(seed):
    folder = "peer-dev" if seed in DEV else "peer"
    return load(PREVIOUS / folder / f"{seed}.json.gz")


def note(value):
    # Signed quarter-unit notes, saturating at eight steps from the middle.
    return np.clip(np.rint(value * 4), -8, 8).astype(int)


def playing(m, day, trained, register):
    # Independent work: every warm-up gets played even if B is busy or absent.
    # Both use the same velocity history. Only one quantized voice is audible.
    return note(m.offers[day, 16:32, 2 + int(trained), 0]) + register


def hear(notes, backing):
    return float(np.mean(((notes - backing) / 4) ** 2))


def observe(m, day, mature, register):
    # Play at the forecast origin. B's own noisy backing arrives eight ticks later.
    # The first four tracks by time always reach the ear; selection never uses quality.
    pitch = playing(m, day, mature, register)[:4]
    backing = note(m.personal[day, 16:20, 0, 0]) + register
    return pitch, backing


def attention_check(m, day, state, paid):
    rows = slice(20 if paid else 16, 32)
    return losses(predict(m, day, 2, state, rows), m.personal[day, rows])


def practice(m, day, state, arm, mature, deadline, paid):
    if not paid or arm < 7:
        return lesson(m, day, 2, state, arm, mature, deadline)[0]
    jobs = (
        [(arm - 7, slice(20, 32))]
        if arm < 9
        else [(0, slice(20, 26)), (1, slice(26, 32))]
    )
    updated = state.copy()
    for head, rows in jobs:
        residual = (
            m.personal[day, rows, head] - predict(m, day, 2, state, rows)[:, head]
        )
        updated[head] += fit_step(m.features[day, rows], residual)
    return updated


def ordinary(check, deadline, grade, goal, menu):
    return int(
        np.where(
            menu, competence_values(WEIGHTS[goal], deadline, check, grade), -np.inf
        ).argmax()
    )


def decide(
    fits, check, deadline, prior, goal, menu, pitch, backing, old_pitch, coin, day
):
    q = hear(pitch, backing)
    shifted = hear(pitch, np.roll(backing, 1))
    grade = prior.copy()
    grade[5] = q
    shuffled = prior.copy()
    shuffled[5] = shifted
    blind = choose(fits, check, deadline, prior, goal, menu)
    allowed = np.flatnonzero(menu)
    # A naive attention trigger, a direct accuracy gate and a contextual use of the
    # identical accuracy estimate. No rule receives the checkpoint or a fork score.
    possible = bool(menu[5] and goal != 2)
    raw = float(np.mean((pitch / 4 - old_pitch.mean() / 4) ** 2))
    return {
        "previous": blind,
        "private": choose(
            fits,
            check,
            deadline,
            prior,
            goal,
            menu & np.isin(np.arange(len(menu)), PRIVATE),
        ),
        "conventional": ordinary(check, deadline, prior, goal, menu),
        "scheduled": 5 if (day // 2) % 8 == 0 and possible else blind,
        "random": int(allowed[min(int(coin * len(allowed)), len(allowed) - 1)]),
        "attend_old": blind,
        "hear": choose(fits, check, deadline, grade, goal, menu),
        "mispaired": choose(fits, check, deadline, shuffled, goal, menu),
        "surprise": 5 if possible and raw > 0.5 else blind,
        "error": 5 if possible and q < 0.15 else blind,
        "ordinary_hear": ordinary(check, deadline, grade, goal, menu),
        "direct": blind,
    }


def independent(seed, cache):
    record = archive(seed)
    old = music(seed, 5, 32, cache)
    state, grades = checkpoint(record, old, 2)
    path = record["paths"]["2_0_responsive"][:32]
    tapes = {r["chosen"]: r["day"] for r in path if r["heard_error"] is not None}
    return old, state, grades, tapes, fit_models(record["ledger"])["responsive"]


def direct(m, day, state, pitch, register):
    # Generous use-only control: retain the four feature vectors and know the
    # transposition. Spend them directly on the audible coordinate of B's beat head.
    rows = slice(16, 20)
    updated = state.copy()
    residual = (pitch - register) / 4 - predict(m, day, 2, state, rows)[:, 0, 0]
    updated[0, :, 0] += fit_step(m.features[day, rows], residual)
    return updated


def event(
    m,
    day,
    state,
    prior,
    fits,
    old,
    tapes,
    goal,
    deadline,
    menu,
    mature,
    register,
    coin,
    old_pitch,
):
    pitch, backing = observe(m, day, mature, register)
    w = WEIGHTS[goal]
    data = {
        "notes": pitch.tolist(),
        "backing": backing.tolist(),
        "q": hear(pitch, backing),
        "old_grade": float(prior[5]),
        "goal": goal,
        "deadline": deadline,
        "menu": np.flatnonzero(menu).tolist(),
        "world": int(mature),
        "register": register,
        "day": day,
    }
    # Choices bind first. Policies without the ear use the intact private budget.
    selected = {}
    conditions = {}
    for paid in (False, True):
        check = attention_check(m, day, state, paid)
        options = decide(
            fits,
            check,
            deadline,
            prior,
            goal,
            menu,
            pitch,
            backing,
            old_pitch,
            coin,
            day,
        )
        for policy in POLICIES:
            uses_ear = policy not in (
                "previous",
                "private",
                "conventional",
                "scheduled",
                "random",
            )
            if paid == uses_ear:
                selected[policy] = options[policy]
        conditions[paid] = check.tolist()
    data["choices"] = selected
    data["check"] = list(conditions.values())
    forks = {}
    for paid in (False, True):
        table = {}
        for arm in np.flatnonzero(menu):
            child = practice(m, day, state, int(arm), mature, deadline, paid)
            table[str(arm)] = [
                float(w @ perform(m, day, 2, child, ix)[1])
                for ix in (ORACLE, slice(32, 80))
            ]
        for arm, past in tapes.items():
            child = practice(old, past, state, arm, False, deadline, False)
            table[f"tape_{arm}"] = [
                float(w @ perform(m, day, 2, child, ix)[1])
                for ix in (ORACLE, slice(32, 80))
            ]
        forks[str(int(paid))] = table
    data["forks"] = forks
    upd = direct(m, day, state, pitch, register)
    # Same selected rehearsal as the paid stale rule, extra direct sample absorption.
    child = practice(m, day, upd, selected["direct"], mature, deadline, True)
    data["direct_mse"] = float(w @ perform(m, day, 2, child)[1])
    return data


def run(seed, cache, witness=False):
    old, initial, prior, tapes, fits = independent(seed, cache)
    old_pitch = playing(old, 31, False, 0)[:4]
    if witness:
        m = music(seed, 5, 96, cache)
        parent = archive(seed)["paths"]["2_1_responsive"][32]
        goal, deadline, menu = schedule(seed, 96, 5)[32]
        row = event(
            m,
            32,
            initial,
            prior,
            fits,
            old,
            tapes,
            goal,
            deadline,
            menu,
            True,
            0,
            0.5,
            old_pitch,
        )
        for arm, v in parent["option_audit"].items():
            assert abs(row["forks"]["0"][arm][0] - WEIGHTS[goal] @ v) < 1e-12
        assert (
            abs(
                row["forks"]["0"][str(parent["chosen"])][1]
                - WEIGHTS[goal] @ parent["mse"]
            )
            < 1e-12
        )
        return {"seed": seed, "original": parent, "room": row}
    m = music(seed, SPLIT, 48, cache)
    sched = schedule(seed, 48, SPLIT)
    rng = np.random.default_rng(692188 + seed)
    rows = []
    # Each prospective opportunity is a separate fork of the exact old slot-32 B.
    # The same immutable recording is interpreted before and after private work.
    for d in range(1, 48, 2):
        goal, deadline, menu = sched[d]
        prep = 7 if (d // 2) % 2 == 0 else 8
        after = practice(m, d - 1, initial, prep, False, 23, False)
        register = int(rng.choice([0, 0, 0, 4, -4]))
        coin = rng.random()
        for maturity in (False, True):
            for preparation, state in ((0, initial), (prep, after)):
                row = event(
                    m,
                    d,
                    state,
                    prior,
                    fits,
                    old,
                    tapes,
                    goal,
                    deadline,
                    menu,
                    maturity,
                    register,
                    coin,
                    old_pitch,
                )
                row["preparation"] = preparation
                rows.append(row)
    return {
        "seed": seed,
        "parent": m.parent,
        "old_notes": old_pitch.tolist(),
        "old_grade": float(prior[5]),
        "last_encounters": {str(arm): day for arm, day in tapes.items()},
        "rows": rows,
        "slot32_state": hashlib.sha256(initial.tobytes()).hexdigest(),
    }


def metric(row):
    from collections import defaultdict

    cells = defaultdict(list)
    for r in row["rows"]:
        w = r["world"]
        cells[f"low_error_{w}"].append(float(r["q"] < 0.15))
        for p, arm in r["choices"].items():
            paid = p not in (
                "previous",
                "private",
                "conventional",
                "scheduled",
                "random",
            )
            table = r["forks"][str(int(paid))]
            score = r["direct_mse"] if p == "direct" else table[str(arm)][1]
            cells[p].append(score)
            if 5 in r["menu"]:
                cells[f"ask_{w}_{p}"].append(float(arm == 5))
    return {k: float(np.mean(v)) for k, v in cells.items()}


def summarize(rows):
    by_family = [metric(row) for row in rows]
    return {k: interval([s[k] for s in by_family]) for k in by_family[0]} | {
        "evidence_gap": interval(
            [s["low_error_1"] - s["low_error_0"] for s in by_family]
        ),
        "invitation_gap": interval(
            [s["ask_1_hear"] - s["ask_0_hear"] for s in by_family]
        ),
        "vs_private": interval(
            [(s["private"] - s["hear"]) / s["private"] for s in by_family]
        ),
        "vs_previous": interval(
            [(s["previous"] - s["hear"]) / s["previous"] for s in by_family]
        ),
        "vs_cost_matched": interval(
            [(s["attend_old"] - s["hear"]) / s["attend_old"] for s in by_family]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("witness", "development", "fresh"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    a = parser.parse_args()
    setup()
    a.output.mkdir(parents=True, exist_ok=False)
    if a.panel == "witness":
        save_json(a.output / "2401.json.gz", run(2401, a.cache, True))
        return
    rows = []
    for seed in DEV if a.panel == "development" else RESERVE:
        row = run(seed, a.cache)
        save_json(a.output / f"{seed}.json.gz", row)
        rows.append(row)
    save_json(a.output / "summary.json", summarize(rows))


if __name__ == "__main__":
    main()
