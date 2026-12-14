"""A peer practices out of sight. Compare freely chosen histories and memory-only forks."""

import argparse
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE

from .selection import Memory, Seeker, beginnings, data_days, design, start
from .workshop import (
    ARMS,
    CACHE,
    ORACLE,
    WEIGHTS,
    fresh_state,
    lesson,
    music,
    perform,
    schedule,
    soundcheck,
)

PRACTICE = 512
DAYS = 96
CHANGE = 32


def features(check, deadline, heard):
    return np.r_[design(check, deadline), min(3.0, heard)]


def acquire(seed, m):
    rng = np.random.default_rng(62543000 + seed)
    schedule_ = schedule(seed, PRACTICE, 4)
    prefixes = beginnings(seed, 4, PRACTICE // 4)
    # Stable neighborhoods of practice. Neither dates nor the latent checkpoint
    # are supplied to the seeker. Use separate RNG streams for acts and worlds.
    world_rng = np.random.default_rng(72543000 + seed)
    worlds = world_rng.integers(2, size=PRACTICE // 32)
    memory = Memory()
    prior = np.full(len(ARMS), 0.25)
    ledger = []
    for i, (_, deadline, avail) in enumerate(schedule_):
        block, offset = divmod(i, 4)
        d = block * 5 + offset + 1
        if offset == 0:
            h, prep = prefixes[block]
            state = start(m, d - 1, h, prep)
        check = soundcheck(m, d, h, state)
        arm = int(rng.choice(np.flatnonzero(avail)))
        before = perform(m, d, h, state)[0]
        state, quality, _ = lesson(m, d, h, state, arm, bool(worlds[i // 32]), deadline)
        gain = before - perform(m, d, h, state)[0]
        ledger.append(
            [arm, check.tolist(), deadline, float(prior[arm]), gain.tolist(), quality]
        )
        memory.observe(arm, check, deadline, gain, quality)
        if quality is not None:
            prior[arm] = quality
    return fit_models(ledger), Seeker(memory, seed), ledger


def fit_models(ledger):
    fits = {}
    for mode in ("responsive", "lagged"):
        coefficients = []
        for arm in range(len(ARMS)):
            obs = [r for r in ledger if r[0] == arm]
            # For completed training encounters the actual discrepancy is legal.
            # At every choice only a previously heard sample is available.
            X = np.array(
                [
                    features(
                        r[1],
                        r[2],
                        r[5] if mode == "responsive" and r[5] is not None else r[3],
                    )
                    for r in obs
                ]
            )
            Y = np.array([r[4] for r in obs])
            coefficients.append(
                np.linalg.solve(
                    X.T @ X + np.diag([0.01, 0.35, 0.35, 0.35, 0.35]), X.T @ Y
                )
            )
        fits[mode] = np.stack(coefficients)
    return fits


def choose(fits, check, deadline, prior, goal, available):
    x = np.array([features(check, deadline, q) for q in prior])
    values = np.einsum("af,afh,h->a", x, fits, WEIGHTS[goal])
    values[0] = 0
    return int(np.where(available, values, -np.inf).argmax())


def continuous(seed, m, h, develops, policy, fits, ordinary):
    # Identical rosters, exploration coins, music and initial B in both worlds.
    sched = schedule(seed, DAYS, 5)
    random = np.random.default_rng(340000 + seed).random((DAYS, 2))
    state = fresh_state()
    prior = np.full(len(ARMS), 0.25)
    logs = []
    before_switch = None
    tapes = {}
    for d, (g, deadline, available) in enumerate(sched):
        goal = 2 if d < CHANGE else g
        mature = develops and d >= CHANGE
        check = soundcheck(m, d, h, state)
        if d == CHANGE:
            frozen = prior.copy()
            before_switch = state.copy()
        used = prior
        if policy == "locked" and d >= CHANGE:
            used = frozen
        if policy in ("responsive", "locked", "lagged", "reuse"):
            deliberate = choose(
                fits["lagged" if policy == "lagged" else "responsive"],
                check,
                deadline,
                used,
                goal,
                available,
            )
        else:
            deliberate = ordinary.choose(
                policy, goal, deadline, available, check, 0.5, ordinary.recent, prior
            )
        explore = bool(random[d, 0] < 0.15)
        menu = np.flatnonzero(available)
        arm = int(menu[int(random[d, 1] * len(menu))]) if explore else deliberate
        # Audit after binding the action. The same causal state and music evaluate
        # both peer checkpoints regardless of who was contacted.
        old = perform(m, d, h, state, ORACLE)[1]
        alternatives = {}
        for option, trained in (
            (5, False),
            (5, True),
            (4, True),
            (3, True),
            (7, True),
            (8, True),
        ):
            fork = lesson(m, d, h, state, option, trained, deadline)[0]
            alternatives[f"{option}_{int(trained)}"] = (
                old - perform(m, d, h, fork, ORACLE)[1]
            ).tolist()
        option_audit = {}
        if policy == "responsive":
            for k in menu:
                candidate = lesson(m, d, h, state, int(k), mature, deadline)[0]
                option_audit[str(k)] = perform(m, d, h, candidate, ORACLE)[1].tolist()
            for k, (past, stage) in tapes.items():
                candidate = lesson(m, past, h, state, k, stage, deadline)[0]
                option_audit["tape_" + str(k)] = perform(m, d, h, candidate, ORACLE)[
                    1
                ].tolist()
        pre = perform(m, d, h, state)[0]
        replay = policy == "reuse" and not explore and arm in tapes
        if replay:
            past, stage = tapes[arm]
            state, _, n = lesson(m, past, h, state, arm, stage, deadline)
            q = None
        else:
            state, q, n = lesson(m, d, h, state, arm, mature, deadline)
            if q is not None:
                tapes[arm] = (d, mature)
        feedback, true = perform(m, d, h, state)
        logs.append(
            {
                "day": d,
                "goal": goal,
                "deadline": deadline,
                "available": menu.tolist(),
                "chosen": arm,
                "deliberate": deliberate,
                "explore": explore,
                "prior_peer": float(prior[5]),
                "heard_error": q,
                "own_error": check.tolist(),
                "gain": (pre - feedback).tolist(),
                "mse": true.tolist(),
                "n": n,
                "alternatives": alternatives,
                "option_audit": option_audit,
                "replay": replay,
            }
        )
        if q is not None:
            prior[arm] = q
    return logs, before_switch, state


def probes(seed, m, fits, states):
    # Two independent passages per probe; only the earlier chosen peer message
    # can enter memory. Cross the resulting memory with identical B weights.
    out = []
    for i in range(24):
        d = 2 * i
        for label, (h, state) in states.items():
            previous = {}
            for mature in (False, True):
                child, q, _ = lesson(m, d, h, state, 5, mature, 17)
                previous[mature] = (child, q)
            for mature in (False, True):
                pupil, _correct = previous[mature]
                check = soundcheck(m, d + 1, h, pupil)
                # Same actual rehearsal, pupil, future and menu; only the last
                # heard peer-error record is edited in the counterfactual.
                menu = np.ones(len(ARMS), bool)
                menu[6] = (
                    False  # Diagnostic visit without the conventional velocity teacher.
                )
                actual = {}
                audit = {}
                for arm in np.flatnonzero(menu):
                    child = lesson(m, d + 1, h, pupil, arm, mature, 17)[0]
                    actual[int(arm)] = float(perform(m, d + 1, h, child)[1][0])
                    audit[int(arm)] = float(perform(m, d + 1, h, child, ORACLE)[1][0])
                choices = []
                for recalled in (False, True, None):
                    prior = np.full(len(ARMS), 0.25)
                    if recalled is not None:
                        prior[5] = previous[recalled][1]
                    arm = choose(fits, check, 17, prior, 0, menu)
                    choices.append(arm)
                # Also hold the original recipient fixed before any independent jam.
                raw_check = soundcheck(m, d + 1, h, state)
                raw_choices = []
                raw_errors = []
                for recalled in (False, True, None):
                    prior = np.full(len(ARMS), 0.25)
                    if recalled is not None:
                        prior[5] = previous[recalled][1]
                    arm = choose(fits, raw_check, 17, prior, 0, menu)
                    raw_choices.append(arm)
                    child = lesson(m, d + 1, h, state, arm, mature, 17)[0]
                    raw_errors.append(float(perform(m, d + 1, h, child)[1][0]))
                # Fixed new tracks and exact B snapshots across start, middle and end.
                raw_forks = {}
                for option in (0, 3, 4, 5, 6, 7, 8):
                    child = lesson(m, d + 1, h, state, option, mature, 17)[0]
                    raw_forks[str(option)] = perform(m, d + 1, h, child, ORACLE)[
                        1
                    ].tolist()
                stale = lesson(m, d, h, state, 5, False, 17)[0]
                # Replay the weak lesson just heard, or hear today's peer anew.
                old_tape = lesson(m, d, h, stale, 5, False, 17)[0]
                new_meeting = lesson(m, d + 1, h, stale, 5, mature, 17)[0]
                cached_pair = [
                    float(perform(m, d + 1, h, z)[1][0])
                    for z in (old_tape, new_meeting)
                ]
                out.append(
                    {
                        "raw_forks": raw_forks,
                        "cached_pair": cached_pair,
                        "i": i,
                        "recipient": label,
                        "mature": mature,
                        "heard": [previous[False][1], previous[True][1]],
                        "choices": choices,
                        "actual": actual,
                        "audit": audit,
                        "raw_choices": raw_choices,
                        "raw_errors": raw_errors,
                    }
                )
    return out


def run(seed, cache):
    train = music(seed, 4, data_days(PRACTICE), cache, size=80)
    fits, ordinary, ledger = acquire(seed, train)
    del train
    stage = music(seed, 5, DAYS, cache)
    paths = {}
    states = {}
    for h in (0, 2):
        states[f"start_{h}"] = (h, fresh_state())
        for dev in (False, True):
            for policy in (
                "responsive",
                "locked",
                "lagged",
                "reuse",
                "competence",
                "solo_seeker",
            ):
                rows, mid, end = continuous(seed, stage, h, dev, policy, fits, ordinary)
                paths[f"{h}_{int(dev)}_{policy}"] = rows
                if dev and policy == "responsive":
                    states[f"middle_{h}"] = (h, mid)
                    states[f"end_{h}"] = (h, end)
    probe = music(seed, 6, 48, cache)
    return {
        "seed": seed,
        "parent": probe.parent,
        "ledger": ledger,
        "paths": paths,
        "probes": probes(seed, probe, fits["responsive"], states),
    }


def metrics(row):
    out = {}
    for h in (0, 2):
        for dev in (0, 1):
            for policy in (
                "responsive",
                "locked",
                "lagged",
                "reuse",
                "competence",
                "solo_seeker",
            ):
                rs = row["paths"][f"{h}_{dev}_{policy}"][CHANGE:]
                out[f"mse_{h}_{dev}_{policy}"] = float(
                    np.mean([WEIGHTS[r["goal"]] @ r["mse"] for r in rs])
                )
                out[f"peer_{h}_{dev}_{policy}"] = float(
                    np.mean([r["deliberate"] == 5 for r in rs])
                )
    for rec in ("start_0", "start_2", "middle_0", "middle_2", "end_0", "end_2"):
        for dev in (0, 1):
            rs = [
                r
                for r in row["probes"]
                if r["recipient"] == rec and r["mature"] == bool(dev)
            ]
            for j in (0, 1, 2):
                out[f"asked_{rec}_{dev}_{j}"] = float(
                    np.mean([r["choices"][j] == 5 for r in rs])
                )
                out[f"rawasked_{rec}_{dev}_{j}"] = float(
                    np.mean([r["raw_choices"][j] == 5 for r in rs])
                )
                out[f"rawerror_{rec}_{dev}_{j}"] = float(
                    np.mean([r["raw_errors"][j] for r in rs])
                )
                out[f"error_{rec}_{dev}_{j}"] = float(
                    np.mean([r["actual"][r["choices"][j]] for r in rs])
                )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["development", "fresh"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    args.cache.mkdir(parents=True, exist_ok=True)
    setup()
    summary = []
    for seed in DEV if args.panel == "development" else RESERVE:
        row = run(seed, args.cache)
        data = metrics(row)
        save_json(args.output / f"{seed}.json.gz", row)
        summary.append(data)
        print(seed, flush=True)
    save_json(
        args.output / "summary.json",
        {key: float(np.mean([s[key] for s in summary])) for key in summary[0]},
    )


if __name__ == "__main__":
    main()
