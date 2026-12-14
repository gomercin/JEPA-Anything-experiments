"""Recount the key effects without the production summaries and replay both records."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from experiments.developing_perspectives.encounter import setup
from experiments.returning_perspectives.reunion import HERE as PARENT
from experiments.returning_perspectives.reunion import read

from .audit import load
from .check_again import branches
from .peer import CHANGE
from .peer import run as run_peer
from .selection import run as run_selection
from .workshop import CACHE

HERE = Path(__file__).parent
EV = HERE / "evidence"


def interval(values, saved):
    center = mean(values)
    half = 2.093024 * stdev(values) / math.sqrt(20)
    for x, y in zip(
        (center, center - half, center + half),
        (saved["mean"], *saved["ci"]),
        strict=True,
    ):
        assert math.isclose(x, y, abs_tol=1e-12)


def score(path):
    out = []
    for r in path:
        m = r["mse"]
        out.append(m[0] if r["goal"] == 0 else m[1] if r["goal"] == 2 else mean(m))
    return mean(out)


def check():
    origins = {
        r["seed"]: r["arms"]["trained"]["160"]["state"]
        for r in read(PARENT / "evidence/reunion/paired.json.gz")
    }
    report = json.loads((EV / "selection/summary.json").read_text())
    second = json.loads((EV / "peer/audit.json").read_text())
    last = json.loads((EV / "check/summary.json").read_text())
    checking_costs = []
    reductions = []
    invites = []
    scores = []
    total = 0
    contacts = 0
    for seed in range(2401, 2421):
        a, b = [
            load(EV / folder / f"{seed}.json.gz") for folder in ("selection", "peer")
        ]
        assert a["parent"] == b["parent"] == origins[seed]
        assert len(a["ledger"]) == 256 and len(b["ledger"]) == 512
        treated = score(a["paths"]["seeker"])
        ref = score(a["paths"]["question"])
        reductions.append(1 - treated / ref)
        for r in a["paths"]["seeker"]:
            assert r["chosen"] in r["available"]
            assert r["forks"][str(r["chosen"])][1] == r["mse"]
            total += 1
            contacts += int(3 <= r["chosen"] <= 6)
        for h in (0, 2):
            for policy in (
                "responsive",
                "locked",
                "lagged",
                "reuse",
                "competence",
                "solo_seeker",
            ):
                weak, trained = [b["paths"][f"{h}_{k}_{policy}"] for k in (0, 1)]
                for x, y in zip(weak, trained, strict=True):
                    assert (x["day"], x["goal"], x["available"], x["explore"]) == (
                        y["day"],
                        y["goal"],
                        y["available"],
                        y["explore"],
                    )
                    assert (
                        x["own_error"] == y["own_error"]
                        and x["prior_peer"] == y["prior_peer"]
                    )
                    assert (
                        x["chosen"] == y["chosen"]
                        and x["deliberate"] == y["deliberate"]
                    )
                    if x["day"] >= CHANGE and x["chosen"] == 5 and not x["replay"]:
                        break
                    assert x["mse"] == y["mse"]
        r = [p for p in b["probes"] if p["recipient"] == "middle_2" and p["mature"]]
        assert len(r) == 24
        invites.append(
            mean(int(p["choices"][1] == 5) - int(p["choices"][0] == 5) for p in r)
        )
        correct = mean(p["actual"][str(p["choices"][1])] for p in r)
        wrong = mean(p["actual"][str(p["choices"][0])] for p in r)
        scores.append(1 - correct / wrong)
        last_row = load(EV / "check" / f"{seed}.json.gz")
        assert last_row["parent"] == origins[seed]
        futures = {
            (r["h"], r["mature"], r["future"], r["branch"]): r for r in last_row["rows"]
        }
        assert len(futures) == 2 * 2 * 24 * 3
        losses = {"ask": [], "alternative": []}
        for world in (False, True):
            for f in range(24):
                ask = futures[2, world, f, "ask"]
                erased = futures[2, world, f, "forget"]
                assert (
                    ask["mse"][0] == erased["mse"][0]
                    and ask["actions"][0] == erased["actions"][0] == 5
                )
                assert futures[2, world, f, "alternative"]["actions"][0] != 5
                for name, values in losses.items():
                    values.extend(futures[2, world, f, name]["mse"])
        checking_costs.append(1 - mean(losses["ask"]) / mean(losses["alternative"]))
    interval(reductions, report["seeker_vs"]["question"]["fraction"])
    interval(invites, second["contrasts"]["memory_invite_middle_2_1"])
    interval(scores, second["contrasts"]["right_vs_wrong_middle_2_1"]["fraction"])
    interval(
        checking_costs, last["contrasts"]["2_unknown_alternative_whole"]["fraction"]
    )
    assert (total, contacts) == (1920, 810)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    check()
    if args.replay:
        setup()
        args.cache.mkdir(parents=True, exist_ok=True)
        for folder, runner in (("selection", run_selection), ("peer", run_peer)):
            observed = json.loads(json.dumps(runner(2401, args.cache)))
            assert observed == load(EV / folder / "2401.json.gz"), folder
        row = branches(2401, load(EV / "peer/2401.json.gz"), args.cache)
        assert row == load(EV / "check/2401.json.gz")
    print(
        "All three primary contrasts, parent hashes and information boundaries verified."
    )


if __name__ == "__main__":
    main()
