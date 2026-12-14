"""Recount frozen calls from observations and optionally reproduce every seeded ledger."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.summary import interval
from experiments.seeking_perspectives.audit import load
from experiments.seeking_perspectives.workshop import CACHE

from . import overlap, room, tape, tape_audit


def overlap_counts(families):
    counts = Counter()
    witnesses = {}
    for family in families:
        rows = family["rows"]
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert (
                a["full_overlap"] == b["full_overlap"] and a["backing"] == b["backing"]
            )
            assert a["nomination"]["mixed_only"] == b["nomination"]["mixed_only"]
        for r in rows:
            arm = r["chosen"]["separate_turns"]
            correct = r["nomination"]["separate_turns"] == r["ensemble_player"]
            solo = any(sum(s) == 1 for s in r["room"])
            counts["identified"] += int(correct)
            counts["windows"] += 1
            counts["no_exclusive"] += int(not solo)
            counts["identified_no_exclusive"] += int(not solo and correct)
            if 5 not in r["menu"]:
                continue
            counts["available"] += 1
            paid = r["forks"]["1"]
            peers = ["ensemble", "one_voice"]
            nominee = peers[int(not correct)]
            counts["nominee_better_lesson"] += int(
                paid[nominee][0] < paid[peers[int(correct)]][0]
            )
            if arm not in peers:
                continue
            counts["meetings"] += 1
            counts["met_ensemble"] += int(arm == "ensemble")
            margin = min(v[0] for k, v in paid.items() if k != arm) - paid[arm][0]
            counts["clear_meeting"] += int(margin > 0.01)
            old = r["chosen"]["previous"]
            delta = r["forks"]["0"][old][1] - paid[arm][1]
            counts["better_than_old"] += int(delta > 0)
            counts["worse_than_old"] += int(delta < 0)
            tag = "improved" if delta > 0 else "adverse"
            witnesses.setdefault(
                tag,
                [
                    family["seed"],
                    r["day"],
                    r["ensemble_player"],
                    r["goal"],
                    r["room"],
                    r["grade"],
                    arm,
                    old,
                    delta,
                    margin,
                ],
            )
    return {"counts": dict(counts), "examples": witnesses}


def check(directory, replay, cache=CACHE):
    setup()
    results = {"checked_families": [], "replayed": []}
    rooms, tapes, overlaps = [], [], []
    for seed in (*DEV, *RESERVE):
        first, second, third = (
            ("development", "tape-dev", "overlap-dev")
            if seed in DEV
            else ("fresh", "tape-fresh", "overlap-fresh")
        )
        rs, ts, os = [
            load(directory / label / f"{seed}.json.gz")
            for label in (first, second, third)
        ]
        source = room.archive(seed)
        assert rs["parent"] == ts["parent"] == source["parent"]
        assert len(ts["training_rows"]) == 160
        for r in rs["rows"]:
            assert (
                r["q"]
                == sum(
                    (a - b) ** 2 for a, b in zip(r["notes"], r["backing"], strict=True)
                )
                / 64
            )
        if replay:
            assert rs == room.run(seed, cache)
            assert ts == tape.run(seed, cache)
            assert os == overlap.run(seed, cache)
            results["replayed"].append(seed)
        if seed in RESERVE:
            rooms.append(rs)
            tapes.append(ts)
            overlaps.append(os)
        results["checked_families"].append(seed)
    witness = load(directory / "witness" / "2401.json.gz")
    if replay:
        assert witness == room.run(2401, cache, True)
    # Independent aggregation of the primary invitation contrast over available dates.
    diffs = []
    for family in rooms:
        rows = family["rows"]
        possible = [r for r in rows if 5 in r["menu"]]
        prop = [
            np.mean([r["choices"]["hear"] == 5 for r in possible if r["world"] == w])
            for w in (0, 1)
        ]
        diffs.append(float(prop[1] - prop[0]))
    results["room_invitation_gap"] = interval(diffs)
    results["tape_coverage_interaction"] = tape_audit.verify(tapes)["calls"][
        "coverage_interaction"
    ]
    results["overlap_attribution_gap"] = interval(
        [
            float(
                np.mean(
                    [
                        r["nomination"]["separate_turns"] == r["ensemble_player"]
                        for r in f["rows"]
                    ]
                )
            )
            - 0.5
            for f in overlaps
        ]
    )
    for name, file, field in (
        ("room_invitation_gap", "fresh/summary.json", "invitation_gap"),
        ("overlap_attribution_gap", "overlap-fresh/summary.json", "attribution_gain"),
    ):
        expected = json.loads((directory / file).read_text())[field]
        assert np.allclose(
            results[name]["values"], expected["values"], rtol=0, atol=1e-14
        )
    reported = json.loads((directory / "tape-fresh/audit.json").read_text())
    assert (
        results["tape_coverage_interaction"]
        == reported["calls"]["coverage_interaction"]
    )
    results["overlap"] = overlap_counts(overlaps)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=CACHE)
    a = p.parse_args()
    save_json(a.output, check(room.HERE / "evidence", a.replay, a.cache))
