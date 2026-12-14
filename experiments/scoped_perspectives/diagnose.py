"""Retrospective fixed-receipt forks isolating scope estimation and B's intervening practice."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.summary import interval
from experiments.seeking_perspectives.audit import load
from experiments.seeking_perspectives.workshop import (
    CACHE,
    EXAM,
    ORACLE,
    fresh_state,
    music,
)
from experiments.shared_rehearsal_room.room import independent
from experiments.shared_rehearsal_room.tape import partial_offers, practice_record

from .history import HERE, errors
from .invitations import EPISODES, SPAN, SPLIT, colleague, scoped, transmit
from .scopes import CHECK, PAIR, private_step


def run(seed, cache):
    _, returned, *_ = independent(seed, cache)
    archived = load(HERE / "evidence/requests-fresh" / f"{seed}.json.gz")
    donors, *_ = practice_record(seed, cache)
    c, topic, _ = colleague(seed)
    m = music(seed, SPLIT, EPISODES * SPAN, cache)
    a = partial_offers(seed, donors["one_voice"], m, SPLIT).offers[:, :, 3]
    b = partial_offers(seed, c, m, SPLIT).offers[:, :, 3]
    actual = np.stack([[1.0, 0.0, 0.0], topic])
    results = []
    for r in archived["rows"]:
        h = r["h"]
        e = r["episode"]
        s = e * SPAN
        d = s + 2
        initial = returned if h == 2 else fresh_state()
        state = private_step(m, s + 1, h, private_step(m, s, h, initial, PAIR), PAIR)
        senders = [partial(transmit, v[d, :16]) for v in (a, b)]
        scores = {}
        for paid, base in (("after", state), ("before", initial)):
            for label, axes in (
                ("known", actual),
                ("estimated", np.asarray(r["directions"])),
            ):
                for name, drop in (("both", ()), ("no_a", (0,)), ("no_c", (1,))):
                    z = scoped(
                        m, d, h, base, axes, [0, 1], senders=senders, discard=drop
                    )
                    solo = private_step(
                        m, d + 2, h, private_step(m, d + 1, h, z, CHECK), CHECK, 1
                    )
                    scores[f"{paid}_{label}_{name}"] = [
                        float(np.mean(errors(m, day, h, learner, rows)[0]))
                        for day, learner, rows in (
                            (d, z, ORACLE),
                            (d, z, EXAM),
                            (d + 3, solo, EXAM),
                        )
                    ]
        for label, k in (("known", "given"), ("estimated", "two")):
            assert np.allclose(
                scores[f"after_{label}_both"],
                [np.mean(r["scores"][k][t][0]) for t in ("audit", "alone", "retained")],
                rtol=0,
                atol=1e-14,
            )
        results.append({"episode": e, "h": h, "scores": scores})
    return {"seed": seed, "rows": results}


def summarize(rows):
    out = {}
    for h in (0, 2):
        for state in ("before", "after"):
            for mask in ("estimated", "known"):
                for ix, time in ((1, "alone"), (2, "retained")):
                    diff = []
                    for f in rows:
                        vals = [r["scores"] for r in f["rows"] if r["h"] == h]
                        avgs = [
                            np.mean([s[f"{state}_{mask}_{k}"][ix] for s in vals])
                            for k in ("both", "no_a", "no_c")
                        ]
                        best = min(avgs[1:])
                        diff.append(float((best - avgs[0]) / best))
                    out[f"{h}_{state}_{mask}_{time}"] = interval(diff)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, default=CACHE)
    a = p.parse_args()
    setup()
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in RESERVE:
        r = run(seed, a.cache)
        save_json(a.out / f"{seed}.json.gz", r)
        rows.append(r)
    save_json(a.out / "summary.json", summarize(rows))
