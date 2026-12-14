"""Recount decisions from the public ledgers and optionally replay every family."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.seeking_perspectives.audit import load
from experiments.seeking_perspectives.workshop import CACHE

from . import audit, community, references, referral
from .rehearsal import HERE


def same(a, b):
    # JSON turns integer keys into strings. Compare the public serialized values.
    return json.loads(json.dumps(a, allow_nan=False)) == b


def check_community(f):
    paths = f["paths"]
    assert len(set(f["participants"])) == community.LENGTH
    for world, arms in paths.items():
        for policy, rows in arms.items():
            for i, r in enumerate(rows):
                assert r["stage"] == ("young", "practiced")[i % 2]
                if i < community.CHANGE:
                    assert r == paths["stable"][policy][i]
                for author, date, _ in r["incoming"].values():
                    assert author == date < i
                    if date >= 0:
                        assert rows[date]["wrote"]
                if r["write_fee"]:
                    assert r["joined"] and r["wrote"]
                assert sum(r["scores"]) >= 0
                assert r["read_fee"] <= 30
                if policy.startswith("cue"):
                    assert set(r["cue_indices"]) == set(r["incoming"])
                    fee = len(r["cue_indices"]) * 4
                    if fee and "cached" not in policy:
                        fee += 9 + 3 * len(set(r["cue_indices"].values()))
                    assert fee == r["read_fee"]
                if r.get("frame_fork"):
                    assert r["frame_fork"]["chosen"] == r["asks"]
                if not r["link"]:
                    assert not r["incoming"]
                if r["changed_teacher_probe"] and world == "stable":
                    a, b, c, d = r["changed_teacher_probe"]
                    assert max(abs(a - b), abs(c - d)) < 1e-10
        if "relay_clear" in arms:
            for relay_row, shelf_row in zip(
                arms["relay_clear"], arms["shelf_clear"], strict=True
            ):
                for key in ("asks", "old_asks", "write_fee", "read_fee", "joined"):
                    assert relay_row[key] == shelf_row[key]
                np.testing.assert_allclose(
                    relay_row["scores"], shelf_row["scores"], rtol=0, atol=1e-11
                )
        assert arms["private"] == paths["stable"]["private"]
        assert arms["conventional"] == paths["stable"]["conventional"]


def verify(replay, cache):
    results = {}
    seen = set()
    for kind, runner, recount in (
        ("visit", referral, audit.visit),
        ("relay", community, audit.relay),
        ("notes", references, audit.notes),
    ):
        for split, seeds in (("dev", DEV), ("fresh", RESERVE)):
            directory = HERE / "evidence" / f"{kind}-{split}"
            families = []
            hashes = {}
            for seed in seeds:
                path = directory / f"{seed}.json.gz"
                fam = load(path)
                assert fam["seed"] == seed
                if replay:
                    assert same(runner.run(seed, cache), fam), path
                ids = (
                    fam["participants"]
                    if kind != "visit"
                    else [r["recipient_model_hash"] for r in fam["rows"]]
                )
                assert len(set(ids)) == len(ids) and not seen.intersection(ids)
                seen.update(ids)
                if kind != "visit":
                    check_community(fam)
                else:
                    for r in fam["rows"]:
                        assert (
                            r["scores"]["personal"] == r["scores"]["directory_matched"]
                        )
                        np.testing.assert_allclose(
                            r["scores"]["personal"],
                            r["scores"]["weak_referrer"],
                            rtol=0,
                            atol=1e-11,
                        )
                hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
                families.append(fam)
            assert same(
                runner.summary(families),
                json.loads((directory / "summary.json").read_text()),
            )
            if (directory / "audit.json").exists():
                assert same(
                    recount(families),
                    json.loads((directory / "audit.json").read_text()),
                )
            results[directory.name] = hashes
    return {
        "full_replay": replay,
        "archives": results,
        "unique_recipient_states": len(seen),
        "parent": "5a34cdcc1b64a6f7cfa872cec889a598ed461b7d",
        "freezes": ["575693d", "4f41759", "9fbfbac"],
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "family_splits": [referral.SPLIT, community.SPLIT, 300003],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    setup()
    save_json(args.output, verify(args.replay, args.cache))


if __name__ == "__main__":
    main()
