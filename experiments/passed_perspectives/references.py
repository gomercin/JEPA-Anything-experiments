"""Pass a direction by pointing to an ordinary note both custodians heard."""

import argparse
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.summary import interval
from experiments.seeking_perspectives.workshop import CACHE

from . import community

POLICIES = (
    "cue",
    "cue_ideal",
    "cue_literal",
    "cue_cached",
    "cue_cached_literal",
    "anchors",
    "exact_paid",
    "literal_paid",
    "literal",
    "relay",
    "no_record",
    "private",
    "conventional",
)


def run(seed, cache):
    return community.run(
        seed, cache, split=300003, first_person=32, policies=POLICIES, lottery=906011
    )


def summary(rows):
    out = {}
    for world in ("changed", "stable"):
        for target in POLICIES:
            states = [f["paths"][world][target] for f in rows]
            for t, index in (("opening", 0), ("life", None)):

                def average(path, index=index):
                    return float(
                        np.mean(
                            [
                                r["scores"] if index is None else r["scores"][index]
                                for r in path
                            ]
                        )
                    )

                v = [average(path) for path in states]
                out[f"{world}_{target}_{t}"] = interval(v)
                alts = {
                    "cue": (
                        "cue_literal",
                        "cue_ideal",
                        "anchors",
                        "literal",
                        "private",
                    ),
                    "cue_cached": ("cue_cached_literal", "cue", "private"),
                    "anchors": ("literal_paid", "exact_paid", "private"),
                }.get(target, ())
                for alt in alts:
                    b = [average(f["paths"][world][alt]) for f in rows]
                    out[f"{world}_{target}_{t}_vs_{alt}"] = interval(
                        [(y - x) / y for x, y in zip(v, b, strict=True)]
                    )
            out[f"{world}_{target}_read_fee"] = interval(
                [float(np.mean([r["read_fee"] for r in path])) for path in states]
            )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("development", "fresh"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    a = parser.parse_args()
    setup()
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEV if a.panel == "development" else RESERVE:
        f = run(seed, a.cache)
        save_json(a.out / f"{seed}.json.gz", f)
        rows.append(f)
    save_json(a.out / "summary.json", summary(rows))


if __name__ == "__main__":
    main()
