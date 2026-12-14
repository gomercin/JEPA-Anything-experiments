"""Verify area-of-practice prediction and trace the first invitation made from a recording."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import save_json
from experiments.developing_perspectives.summary import interval
from experiments.seeking_perspectives.audit import load
from experiments.seeking_perspectives.workshop import WEIGHTS

from .tape import WORLDS


def discrepancy(r, world, end, rotate):
    pitches = r["training_notes"][world]
    background = r["backing"]
    voices = (0, 1, 2, 0) if rotate else (0, 0, 0, 0)
    return (
        sum(
            (pitches[t][k] - background[t][k]) ** 2
            for t, k in zip(range(end - 4, end), voices, strict=True)
        )
        / 64
    )


def verify(rows):
    calls = {}
    counts = Counter()
    witnesses = {}
    for end in (4, 40, 80, 120, 160):
        for world in WORLDS:
            for rotate in (False, True):
                calls[f"{world}_{end}_{int(rotate)}"] = interval(
                    [discrepancy(r, world, end, rotate) for r in rows]
                )

    def delta(r, world):
        return discrepancy(r, world, 160, True) - discrepancy(r, world, 160, False)

    calls["coverage_interaction"] = interval(
        [delta(r, "one_voice") - delta(r, "ensemble") for r in rows]
    )
    calls["trained_discrepancy_advantage"] = interval(
        [
            discrepancy(r, "unchanged", 160, True)
            - discrepancy(r, "ensemble", 160, True)
            for r in rows
        ]
    )
    for r in rows:
        for world, paths in r["paths"].items():
            for policy in ("rotate", "fixed_voice", "selective"):
                for f, path in enumerate(paths[policy]):
                    paid = path[0]["paid"]
                    contacted = False
                    changed = []
                    for j, d in enumerate(path):
                        if paid and not contacted and not d["random"] and d["present"]:
                            fork = d["fork"]
                            w = WEIGHTS[d["goal"]]
                            a, b = [float(w @ v) for v in fork["exam"]]
                            lift = float(
                                w @ (np.array(fork["audit"][1]) - fork["audit"][0])
                            )
                            invites = d["chosen"] == 5 and d["no_tape"] != 5
                            if invites:
                                for k, yes in {
                                    "reopened": True,
                                    "helped": a < b,
                                    "hurt": a > b,
                                    "after_first": j > 0,
                                    "clear_vs_fallback": lift > 0.01,
                                }.items():
                                    if yes:
                                        counts[f"{policy}_{world}_{k}"] += 1
                                        witnesses.setdefault(
                                            f"{policy}_{world}_{k}",
                                            [
                                                r["seed"],
                                                f,
                                                j,
                                                d["goal"],
                                                fork["fallback"],
                                                a,
                                                b,
                                                lift,
                                            ],
                                        )
                                # Earlier rejection on this path may concern another goal or menu.
                                if changed:
                                    counts[f"{policy}_{world}_earlier_declined"] += 1
                                    witnesses.setdefault(
                                        f"{policy}_{world}_earlier_declined",
                                        [r["seed"], f, j, changed, a, b],
                                    )
                            elif d["chosen"] != 5:
                                changed.append([j, d["goal"], d["chosen"]])
                        contacted |= d["chosen"] == 5
    return {"calls": calls, "first_contact": dict(counts), "examples": witnesses}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    a = p.parse_args()
    save_json(
        a.panel / "audit.json",
        verify([load(f) for f in sorted(a.panel.glob("*.json.gz"))]),
    )
