"""Sensitivity of commissioning to the discoverer's own four subsequent auditions."""

import argparse
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.scoped_perspectives.scopes import CHECK, PAIR, private_step
from experiments.seeking_perspectives.audit import load
from experiments.seeking_perspectives.workshop import CACHE, EXAM, music, predict
from experiments.shared_rehearsal_room.room import independent

from .audit import lasting
from .rehearsal import HERE, OLD, history


def accounts(cache):
    rows = []
    for seed in RESERVE:
        evidence = load(HERE / "evidence/visit-fresh" / f"{seed}.json.gz")
        source = history(seed, cache)
        m = music(seed, OLD, 16, cache)
        _, state, *_ = independent(seed, cache)
        scores = {}
        for rule in ("private", "discover", "take"):
            z = state.copy()
            path = []
            for t in range(4):
                if t == 2 and rule == "take":
                    z[0] = source.mentor_states[0]
                else:
                    z = private_step(
                        m, t, 2, z, PAIR if t < 2 and rule != "private" else CHECK
                    )
                path.append(
                    float(
                        np.mean(
                            (predict(m, t, 2, z, EXAM)[:, 0] - m.clean[t, EXAM, 0]) ** 2
                        )
                    )
                )
            scores[rule] = path
        original = np.array(evidence["mentor"]["charged_scores"]["2"])
        np.testing.assert_allclose(original[:, 0], scores["take"][:3], atol=1e-12)
        np.testing.assert_allclose(original[:, 1], scores["private"][:3], atol=1e-12)
        charge = sum(scores["discover"]) - sum(scores["private"])
        tape_charge = sum(scores["take"]) - sum(scores["private"])
        comparisons = {}
        for stage in ("young", "practiced"):
            cohort = [r for r in evidence["rows"] if r["stage"] == stage]
            for rival in (
                "discover",
                "discover_integrate",
                "private",
                "conventional",
                "compiled_lesson",
                "musical_tape",
            ):
                gains = np.cumsum(
                    [
                        sum(r["scores"][rival]) - sum(r["scores"]["scope"])
                        for r in cohort
                    ]
                )
                both = (
                    gains
                    - charge
                    + (
                        tape_charge
                        if rival in ("compiled_lesson", "musical_tape")
                        else 0.0
                    )
                )
                comparisons[f"{stage}_{rival}"] = {
                    "already_discovered": lasting(gains),
                    "commissioned": lasting(both),
                    "commissioned_net": both.tolist(),
                }
        rows.append(
            {
                "seed": seed,
                "discoverer_solo_scores": scores,
                "four_date_charge": charge,
                "tape_charge": tape_charge,
                "comparisons": comparisons,
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    setup()
    save_json(a.output, accounts(a.cache))


if __name__ == "__main__":
    main()
