"""Fit a seeker on chosen personal outcomes. Evaluate actual paths and separate audit forks."""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.summary import comparison

from .workshop import (
    ARMS,
    CACHE,
    FOCUS,
    ORACLE,
    PRIVATE,
    TEACHER,
    WEIGHTS,
    fresh_state,
    lesson,
    music,
    perform,
    schedule,
    soundcheck,
)

TRAIN = 256
TEST = 96
SPAN = 4
POLICIES = (
    "seeker",
    "question",
    "recent",
    "competence",
    "foregone",
    "solo_seeker",
    "always_listen",
    "random_ear",
    "random",
    "keep",
    *ARMS[1:],
    "oracle",
)
# foregone is the control trained on the same ledger after breaking action/outcome credit.


@dataclass
class Memory:
    ledger: list = field(default_factory=list)
    recent: np.ndarray = field(default_factory=lambda: np.zeros((len(ARMS), 2)))
    quality: np.ndarray = field(default_factory=lambda: np.ones(len(ARMS)) * 0.25)
    heard: np.ndarray = field(default_factory=lambda: np.zeros(len(ARMS), int))

    def observe(self, arm, check, deadline, improvement, quality):
        self.ledger.append((arm, list(check), deadline, list(improvement), quality))
        self.recent[arm] = 0.75 * self.recent[arm] + 0.25 * improvement
        if quality is not None:
            rate = 0.35 if self.heard[arm] else 1.0
            self.quality[arm] += rate * (quality - self.quality[arm])
        self.heard[arm] += 1


def design(check, deadline):
    return np.array([1.0, *np.minimum(check, 3.0), (deadline - 20) / 4])


class Seeker:
    def __init__(self, memory, seed):
        self.quality = memory.quality.copy()
        self.recent = memory.recent.copy()
        self.coefficients = {}
        rng = np.random.default_rng(seed)
        reward = np.array([r[3] for r in memory.ledger])
        shuffled = reward[rng.permutation(len(reward))]
        for name in ("seeker", "question", "foregone"):
            coefficients = []
            for arm in range(len(ARMS)):
                ids = [i for i, row in enumerate(memory.ledger) if row[0] == arm]
                X = (
                    np.stack(
                        [design(memory.ledger[i][1], memory.ledger[i][2]) for i in ids]
                    )
                    if ids
                    else np.empty((0, 4))
                )
                if name == "question":
                    X[:, 1:3] = 0
                y = shuffled[ids] if name == "foregone" else reward[ids]
                coefficients.append(
                    np.linalg.solve(
                        X.T @ X + np.diag([0.01, 0.35, 0.35, 0.35]), X.T @ y
                    )
                )
            self.coefficients[name] = np.stack(coefficients)

    def choose(
        self, name, goal, deadline, available, check, draw, recent, quality, oracle=None
    ):
        if name == "random":
            return int(np.flatnonzero(available)[int(draw * sum(available))])
        if name in ARMS:
            # A fixed teacher who is absent yields the full solo opportunity.
            # Let the trained private-only rule choose the fallback.
            arm = ARMS.index(name)
            if available[arm]:
                return arm
            name = "solo_seeker"
        weights = WEIGHTS[goal]
        if name in ("always_listen", "random_ear"):
            if name == "random_ear":
                choice = self.choose(
                    "seeker", goal, deadline, available, check, draw, recent, quality
                )
                if choice in PRIVATE:
                    return choice
                options = TEACHER[available[TEACHER]]
                return int(options[int(draw * len(options))])
            if available[TEACHER].any():
                available = available.copy()
                available[PRIVATE] = False
            name = "seeker"
        if name == "oracle":
            values = -np.asarray(oracle) @ weights
        elif name == "recent":
            values = recent @ weights
        elif name == "competence":
            # Ordinary answer-quality heuristic. It sees only old selected offers.
            values = np.zeros(len(ARMS))
            for arm, h in enumerate(FOCUS[1:], 1):
                if arm == 9:
                    values[arm] = 0.5 * np.dot(
                        weights, check - np.array([0.13**2, 0.13**2 * 7.5 / 64])
                    )
                    continue
                if arm <= 2 or arm >= 7:
                    n = (
                        16
                        if arm >= 7
                        else min(16, deadline - (8 if h == 0 else 16) + 1)
                    )
                    # Own future sensor noise floor, supplied from the simulator.
                    q = 0.13**2 if h == 0 else 0.13**2 * 7.5 / 64
                else:
                    n = 16
                    q = quality[arm]
                values[arm] = weights[h] * n / 16 * (check[h] - q)
        else:
            fit = "seeker" if name == "solo_seeker" else name
            x = design(check, deadline)
            if fit == "question":
                x[1:3] = 0
            values = np.einsum("f,afh,h->a", x, self.coefficients[fit], weights)
            # Holding the weights fixed is known to have zero personal change.
            values[0] = 0
            if name == "solo_seeker":
                available = available.copy()
                available[TEACHER] = False
        return int(np.where(available, values, -np.inf).argmax())


def beginnings(seed, split, blocks):
    rng = np.random.default_rng(8140000 + seed * 100 + split)
    return [(int(rng.integers(3)), int(rng.choice([1, 2]))) for _ in range(blocks)]


def start(m, day, h, prep):
    return lesson(m, day, h, fresh_state(), prep, True, 23, all_labels=True)[0]


def data_days(count):
    # One independent preparation block, then four actual decisions in each residency.
    return count + count // SPAN


def experience(seed, m, split, count):
    rng = np.random.default_rng(765432 + seed * 100 + split)
    sched = schedule(seed, count, split)
    prefixes = beginnings(seed, split, count // SPAN)
    memory = Memory()
    for i, (task, deadline, avail) in enumerate(sched):
        block, offset = divmod(i, SPAN)
        d = block * (SPAN + 1) + offset + 1
        if offset == 0:
            h, prep = prefixes[block]
            state = start(m, d - 1, h, prep)
        check = soundcheck(m, d, h, state)
        arm = int(rng.choice(np.flatnonzero(avail)))
        before = perform(m, d, h, state)[0]
        state, quality, _ = lesson(m, d, h, state, arm, True, deadline)
        after = perform(m, d, h, state)[0]
        memory.observe(arm, check, deadline, before - after, quality)
    return memory


def forks(m, d, h, state, deadline, mature, avail):
    audited = np.full((len(ARMS), 2), np.nan)
    realized = np.full_like(audited, np.nan)
    for arm in np.flatnonzero(avail):
        child = lesson(m, d, h, state, int(arm), mature, deadline)[0]
        audited[arm] = perform(m, d, h, child, ORACLE)[1]
        realized[arm] = perform(m, d, h, child)[1]
    return audited, realized


def evaluated(seed, m, split, policies, selector, count=TEST, full=False):
    sched = schedule(seed, count, split, full=full)
    prefixes = beginnings(seed, split, count // SPAN)
    rng = np.random.default_rng(46589 + seed * 100 + split)
    draws = rng.random(count)
    paths = {}
    for name in policies:
        records = []
        recent = selector.recent.copy()
        quality = selector.quality.copy()
        for i, (goal, deadline, avail) in enumerate(sched):
            block, offset = divmod(i, SPAN)
            d = block * (SPAN + 1) + offset + 1
            if offset == 0:
                h, prep = prefixes[block]
                state = start(m, d - 1, h, prep)
            check = soundcheck(m, d, h, state)
            before, preclean = perform(m, d, h, state)
            args = (name, goal, deadline, avail, check, draws[i], recent, quality)
            if name == "oracle":
                audited, actual = forks(m, d, h, state, deadline, True, avail)
                arm = selector.choose(*args, oracle=np.nan_to_num(audited))
            else:
                arm = selector.choose(*args)
            child, q, n = lesson(m, d, h, state, arm, True, deadline)
            feedback, clean = perform(m, d, h, child)
            row = {
                "day": i,
                "h": h,
                "prep": prep,
                "goal": goal,
                "deadline": deadline,
                "available": np.flatnonzero(avail).tolist(),
                "chosen": arm,
                "n": n,
                "check": check.tolist(),
                "pre": preclean.tolist(),
                "mse": clean.tolist(),
                "gain": (before - feedback).tolist(),
            }
            if name == "seeker":
                audited, actual = forks(m, d, h, state, deadline, True, avail)
                assert np.allclose(actual[arm], clean)
                row["forks"] = {
                    int(k): [audited[k].tolist(), actual[k].tolist()]
                    for k in row["available"]
                }
            records.append(row)
            recent[arm] = 0.75 * recent[arm] + 0.25 * (before - feedback)
            if q is not None:
                quality[arm] = 0.65 * quality[arm] + 0.35 * q
            state = child
        paths[name] = records
    return paths


def continuation_forks(seed, m, selector, count=TEST):
    sched = schedule(seed, count, 2)
    prefixes = beginnings(seed, 2, count // SPAN)
    rows = []
    for block, (h, prep) in enumerate(prefixes):
        d = block * (SPAN + 1) + 1
        state = start(m, d - 1, h, prep)
        goal, _deadline, avail = sched[block * SPAN]
        choices = {}
        for forced in np.flatnonzero(avail):
            child = state
            path = []
            for j in range(SPAN):
                g, t, offered = sched[block * SPAN + j]
                arm = (
                    int(forced)
                    if j == 0
                    else selector.choose(
                        "seeker",
                        g,
                        t,
                        offered,
                        soundcheck(m, d + j, h, child),
                        0.5,
                        selector.recent,
                        selector.quality,
                    )
                )
                child, _, _ = lesson(m, d + j, h, child, arm, True, t)
                result = perform(m, d + j, h, child)[1]
                path.append([arm, float(WEIGHTS[g] @ result)])
            choices[int(forced)] = path
        rows.append(
            {"block": block, "goal": goal, "h": h, "prep": prep, "paths": choices}
        )
    return rows


def preference_forks(seed, m, selector, count=24):
    # The same duet, peer, question, complete roster and recipient start.
    # Only the preceding personal practice (8-beat vs later phrase) is changed.
    rows = []
    for i in range(count):
        d = i * 2 + 1
        for h in range(3):
            for prep in (1, 2):
                state = start(m, d - 1, h, prep)
                check = soundcheck(m, d, h, state)
                avail = np.ones(len(ARMS), bool)
                args = (1, 17, avail, check, 0.5, selector.recent, selector.quality)
                chosen = selector.choose("seeker", *args)
                fixed = selector.choose("question", *args)
                audit, actual = forks(m, d, h, state, 17, True, avail)
                rows.append(
                    {
                        "i": i,
                        "h": h,
                        "prep": prep,
                        "check": check.tolist(),
                        "chosen": chosen,
                        "fixed": fixed,
                        "audit": audit.tolist(),
                        "actual": actual.tolist(),
                    }
                )
    return rows


def path_scores(paths):
    return {
        p: float(np.mean([WEIGHTS[r["goal"]] @ r["mse"] for r in path]))
        for p, path in paths.items()
    }


def run(seed, cache):
    train = music(seed, 1, data_days(TRAIN), cache)
    mem = experience(seed, train, 1, TRAIN)
    selector = Seeker(mem, seed + 9876)
    del train
    test = music(seed, 2, data_days(TEST), cache)
    paths = evaluated(seed, test, 2, POLICIES, selector)
    continued = continuation_forks(seed, test, selector)
    diagnostic = music(seed, 3, 48, cache)
    return {
        "seed": seed,
        "parent": test.parent,
        "continuations": continued,
        "ledger": mem.ledger,
        "paths": paths,
        "personal": preference_forks(seed, diagnostic, selector),
        "scores": path_scores(paths),
    }


def summarize(rows):
    vals = {p: [r["scores"][p] for r in rows] for p in POLICIES}
    return {
        "mean_mse": {k: float(np.mean(v)) for k, v in vals.items()},
        "seeker_vs": {
            k: comparison(vals["seeker"], v) for k, v in vals.items() if k != "seeker"
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["development", "fresh"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    args.cache.mkdir(parents=True, exist_ok=True)
    setup()
    rows = []
    for seed in DEV if args.panel == "development" else RESERVE:
        row = run(seed, args.cache)
        save_json(args.output / f"{seed}.json.gz", row)
        rows.append(row)
        print(seed, row["scores"], flush=True)
    save_json(args.output / "summary.json", summarize(rows))


if __name__ == "__main__":
    main()
