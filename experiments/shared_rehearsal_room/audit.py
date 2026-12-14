"""Recount decisions, paid forks, tape reinterpretations and family contrasts."""

import argparse
from collections import Counter
from pathlib import Path

from experiments.developing_perspectives.encounter import save_json
from experiments.developing_perspectives.summary import interval
from experiments.seeking_perspectives.audit import load

from .room import POLICIES, metric


def audit(rows):
    counts = Counter()
    witnesses = {}
    families = []
    for family in rows:
        seed = family["seed"]
        paired = {}
        for r in family["rows"]:
            goal = r["goal"]
            world = r["world"]
            paid = r["forks"]["1"]
            act = r["choices"]["hear"]
            paired[r["day"], world, r["preparation"]] = r
            if 5 not in r["menu"]:
                counts["absent"] += 1
                continue
            best = min(v[0] for k, v in paid.items() if k != "5")
            margin = best - paid["5"][0]
            prev = r["choices"]["attend_old"]
            heard_before = "5" in family.get("last_encounters", {})
            facts = {
                "present": True,
                "heard_before": heard_before,
                "notice_low_error": r["q"] < 0.15,
                "reopened": act == 5 and prev != 5,
                "declined": act != 5 and prev == 5,
                "benefited_on_solo": act == 5
                and paid["5"][1] < paid[str(prev)][1]
                and prev != 5,
                "harm_on_solo": act == 5
                and paid["5"][1] > paid[str(prev)][1]
                and prev != 5,
                "clear": margin > 0.01,
                "clear_taken": margin > 0.01 and act == 5,
                "false_invite": margin < -0.01 and act == 5,
                "irrelevant_good": goal == 2 and r["q"] < 0.15 and act != 5,
                "weak_surprise": not world and r["choices"]["surprise"] == 5,
                "ever_met_reopened": heard_before and act == 5 and prev != 5,
            }
            for k, yes in facts.items():
                if yes:
                    counts[f"{world}_{k}"] += 1
                    witnesses.setdefault(
                        k,
                        [
                            seed,
                            r["day"],
                            world,
                            r["preparation"],
                            goal,
                            prev,
                            act,
                            margin,
                            paid[str(prev)][1],
                            paid[str(act)][1],
                            r["q"],
                        ],
                    )
        for (day, world, prep), r in paired.items():
            if prep == 0:
                continue
            old = paired[day, world, 0]
            assert old["notes"] == r["notes"] and old["backing"] == r["backing"]
            if world and 5 in r["menu"]:

                def margin(row):
                    t = row["forks"]["1"]
                    return min(v[0] for k, v in t.items() if k != "5") - t["5"][0]

                a, b = margin(old), margin(r)
                actions = [old["choices"]["hear"], r["choices"]["hear"]]
                for label, yes in {
                    "newly_clear": a <= 0 and b > 0.01,
                    "redundant": a > 0.01 and b <= 0,
                    "new_hearing": actions[0] != 5 and actions[1] == 5,
                    "leave_peer": actions[0] == 5 and actions[1] != 5,
                }.items():
                    if yes:
                        counts[label] += 1
                        witnesses.setdefault(
                            label, [seed, day, prep, a, b, actions, r["q"]]
                        )
        families.append(metric(family))
    diff = {
        p: interval([(f[p] - f["hear"]) / f[p] for f in families]) for p in POLICIES
    }
    gaps = {
        p: interval([f[f"ask_1_{p}"] - f[f"ask_0_{p}"] for f in families])
        for p in POLICIES
    }
    return {
        "counts": dict(counts),
        "first_in_seed_order": witnesses,
        "relative_reduction_by_hear": diff,
        "invitation_difference": gaps,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    a = p.parse_args()
    save_json(
        a.panel / "audit.json",
        audit([load(f) for f in sorted(a.panel.glob("*.json.gz"))]),
    )
