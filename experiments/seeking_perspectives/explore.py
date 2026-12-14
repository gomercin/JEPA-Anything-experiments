"""Qualify the opportunity before training a seeker. Use development families only."""

import argparse
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import DEV, save_json, setup

from .workshop import ARMS, CACHE, WEIGHTS, fresh_state, lesson, music, perform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    setup()
    panel = []
    for seed in DEV:
        m = music(seed, 0, 20, CACHE, size=80)
        for day in range(1, 20):
            for hist in range(3):
                for prep in (1, 2):
                    state = lesson(
                        m, day - 1, hist, fresh_state(), prep, True, 23, True
                    )[0]
                    vals = []
                    for arm in range(len(ARMS)):
                        after = lesson(m, day, hist, state, arm, True, 17)[0]
                        vals.append(perform(m, day, hist, after)[1].tolist())
                    panel.append(
                        {
                            "seed": seed,
                            "day": day,
                            "history": hist,
                            "prep": prep,
                            "mse": vals,
                        }
                    )
    save_json(args.out / "forks.json.gz", panel)
    for hist in range(3):
        for prep in (1, 2):
            matrix = np.array(
                [r["mse"] for r in panel if r["history"] == hist and r["prep"] == prep]
            )
            print(
                hist,
                prep,
                dict(zip(ARMS, np.round(matrix.mean(0) @ WEIGHTS[1], 3))),
                np.bincount((matrix @ WEIGHTS[1]).argmin(1), minlength=len(ARMS)),
            )


if __name__ == "__main__":
    main()
