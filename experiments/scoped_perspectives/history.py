"""Reopen the 55 invitations at their factual pre-lesson state."""

import argparse
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.musicians import digest
from experiments.seeking_perspectives.audit import load
from experiments.seeking_perspectives.workshop import (
    CACHE,
    EXAM,
    ORACLE,
    WEIGHTS,
    music,
    predict,
    schedule,
)
from experiments.shared_rehearsal_room.room import HERE as ROOM
from experiments.shared_rehearsal_room.room import independent, practice
from experiments.shared_rehearsal_room.tape import (
    FUTURES,
    HORIZON,
    SPLIT,
    partial_offers,
    practice_record,
)

HERE = Path(__file__).parent


def errors(m, day, h, state, rows):
    return np.mean((predict(m, day, h, state, rows) - m.clean[day, rows]) ** 2, axis=0)


def score(cell, goal):
    return float(WEIGHTS[goal] @ np.mean(cell, axis=1))


def reopened(path):
    for j, d in enumerate(path):
        if d["chosen"] == 5:
            if not d["random"] and d["no_tape"] != 5:
                yield j
            return


def run(seed, cache):
    record = load(ROOM / "evidence" / "tape-fresh" / f"{seed}.json.gz")
    paths = record["paths"]["one_voice"]["fixed_voice"]
    visits = [(f, j) for f, p in enumerate(paths) for j in reopened(p)]
    if not visits:
        return {"seed": seed, "cases": []}
    _, initial, *_ = independent(seed, cache)
    donors, *_ = practice_record(seed, cache)
    assert digest(donors["one_voice"]) == record["hashes"]["one_voice"]
    m = partial_offers(
        seed, donors["one_voice"], music(seed, SPLIT, FUTURES * HORIZON, cache)
    )
    sched = schedule(seed, FUTURES * HORIZON, SPLIT)
    cases = []
    for f, j in visits:
        state = initial.copy()
        for k, r in enumerate(paths[f][:j]):
            day = f * HORIZON + k
            state = practice(m, day, state, r["chosen"], True, sched[day][1], r["paid"])
        day = f * HORIZON + j
        original = paths[f][j]
        goal, deadline, menu = sched[day]
        fallback = original["fork"]["fallback"]
        options = {
            str(a): practice(m, day, state, int(a), True, deadline, original["paid"])
            for a in np.flatnonzero(menu)
        }
        difference = options["5"] - state
        for mask in range(8):
            voices = np.array([(mask >> v) & 1 for v in range(3)])
            options[f"mask_{mask}"] = state + difference * voices
        tables = {}
        for bank, rows in (("audit", ORACLE), ("exam", EXAM)):
            table = {
                name: errors(m, day, 2, z, rows).tolist() for name, z in options.items()
            }
            for i, key in enumerate(("5", str(fallback))):
                assert np.allclose(
                    np.mean(table[key], axis=1),
                    original["fork"][bank][i],
                    atol=1e-14,
                    rtol=0,
                )
            tables[bank] = table
        assert np.allclose(
            options["mask_1"][0, :, 1:], state[0, :, 1:]
        ) and np.array_equal(options["mask_1"][1], state[1])
        cases.append(
            {
                "future": f,
                "concert": j,
                "day": day,
                "goal": goal,
                "fallback": fallback,
                "paid": original["paid"],
                "menu": np.flatnonzero(menu).tolist(),
                "tables": tables,
            }
        )
    return {"seed": seed, "cases": cases}


def summarize(rows):
    out = []
    for family in rows:
        for c in family["cases"]:
            values = {}
            for bank, t in c["tables"].items():
                s = {k: score(v, c["goal"]) for k, v in t.items()}
                best = min((f"mask_{i}" for i in range(8)), key=s.get)
                values[bank] = {
                    "whole": s["5"],
                    "hold": s["0"],
                    "fallback": s[str(c["fallback"])],
                    "voice": s["mask_1"],
                    "mask": best,
                    "best_available": min(s[str(a)] for a in c["menu"]),
                    "local_gain_vs_hold": t["0"][0][0] - t["mask_1"][0][0],
                }
            audit = values["audit"]
            exam = values["exam"]
            audited_mask = audit["mask"]
            exam["audit_mask_score"] = score(
                c["tables"]["exam"][audited_mask], c["goal"]
            )
            out.append(
                {
                    "seed": family["seed"],
                    "future": c["future"],
                    "concert": c["concert"],
                    **values,
                }
            )
    assert len(out) == 55
    stats = {}
    for bank in ("audit", "exam"):
        for alt in ("whole", "hold", "fallback", "best_available"):
            gain = [r[bank][alt] - r[bank]["voice"] for r in out]
            stats[f"{bank}_vs_{alt}"] = {
                "mean": float(np.mean(gain)),
                "wins": sum(x > 1e-12 for x in gain),
            }
    return {
        "families": sorted({r["seed"] for r in out}),
        "comparisons": stats,
        "cases": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, default=CACHE)
    a = p.parse_args()
    setup()
    a.out.mkdir(parents=True, exist_ok=False)
    rows = [run(s, a.cache) for s in RESERVE]
    save_json(a.out / "forks.json.gz", rows)
    save_json(a.out / "summary.json", summarize(rows))
