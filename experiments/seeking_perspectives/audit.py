"""Recompute family-level scores and selection diagnostics from recorded paths and forks."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

from experiments.developing_perspectives.encounter import save_json
from experiments.developing_perspectives.summary import comparison, interval

from .workshop import ARMS, PRIVATE, TEACHER, WEIGHTS


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def first(row):
    stats = {}
    scores = {
        name: mean(float(WEIGHTS[r["goal"]] @ r["mse"]) for r in path)
        for name, path in row["paths"].items()
    }
    assert all(abs(scores[k] - v) < 1e-12 for k, v in row["scores"].items())
    for name in ("seeker", "question", "competence", "oracle"):
        path = row["paths"][name]
        stats[name + "_consult_rate"] = mean(int(r["chosen"] in TEACHER) for r in path)
        stats[name + "_practice_vectors"] = mean(r["n"] for r in path)
    for h in range(3):
        for name in ("seeker", "question", "solo_seeker", "competence"):
            vals = [
                float(WEIGHTS[r["goal"]] @ r["mse"])
                for r in row["paths"][name]
                if r["h"] == h
            ]
            stats[f"path_{h}_{name}"] = mean(vals)
        matched = [r for r in row["personal"] if r["h"] == h]
        pairs = list(zip(matched[::2], matched[1::2], strict=True))
        stats[f"changed_choice_{h}"] = mean(
            int(a["chosen"] != b["chosen"]) for a, b in pairs
        )
        for group in ("chosen", "fixed"):
            stats[f"matched_{h}_{group}"] = mean(
                mean(r["actual"][r[group]]) for r in matched
            )
        for prep in (1, 2):
            subset = [r for r in matched if r["prep"] == prep]
            for arm in range(len(ARMS)):
                stats[f"audit_{h}_{prep}_{ARMS[arm]}"] = mean(
                    mean(r["audit"][arm]) for r in subset
                )
    counts = {k: [0, 0] for k in ("partner", "private", "near", "absent")}
    counts["harm_when_consulted"] = [0, 0]
    regrets = []
    for r in row["paths"]["seeker"]:
        cmp = {
            int(k): (
                float(WEIGHTS[r["goal"]] @ vals[0]),
                float(WEIGHTS[r["goal"]] @ vals[1]),
            )
            for k, vals in r["forks"].items()
        }
        assert abs(cmp[r["chosen"]][1] - float(WEIGHTS[r["goal"]] @ r["mse"])) < 1e-12
        if r["chosen"] in TEACHER:
            counts["harm_when_consulted"][int(cmp[r["chosen"]][1] > cmp[0][1])] += 1
        partners = [k for k in cmp if k in TEACHER]
        if partners:
            pa = min(cmp[k][0] for k in partners)
            pr = min(cmp[k][0] for k in cmp if k in PRIVATE)
            key = (
                "partner" if pr - pa > 0.01 else "private" if pa - pr > 0.01 else "near"
            )
        else:
            key = "absent"
        counts[key][int(r["chosen"] in TEACHER)] += 1
        regrets.append(cmp[r["chosen"]][1] - cmp[min(cmp, key=lambda k: cmp[k][0])][1])
    stats["observed_auditor_gap"] = mean(regrets)
    # First action chosen on the factual path vs forcing alternatives and then
    # letting each recipient choose all three later actions for itself.
    disagree = []
    for j, f in enumerate(row["continuations"]):
        paths = f["paths"]
        best_now = min(paths, key=lambda k: paths[k][0][1])
        best_total = min(paths, key=lambda k: sum(x[1] for x in paths[k]))
        disagree.append(int(best_now != best_total))
        true = row["paths"]["seeker"][4 * j : 4 * j + 4]
        forced = paths[str(true[0]["chosen"])]
        assert all(
            t["chosen"] == v[0]
            and abs(float(WEIGHTS[t["goal"]] @ t["mse"]) - v[1]) < 1e-12
            for t, v in zip(true, forced, strict=True)
        )
    stats["future_differs"] = mean(disagree)
    return stats, counts


def audit(folder):
    rows = [load(p) for p in sorted(folder.glob("*.json.gz"))]
    out = {}
    if not rows:
        raise ValueError("No families")
    stats = []
    totals = {}
    for r in rows:
        stat, counts = first(r)
        stats.append(stat)
        for k, v in counts.items():
            totals[k] = [a + b for a, b in zip(totals.get(k, [0, 0]), v, strict=True)]
    out["counts"] = totals
    out["means"] = {k: interval([r[k] for r in stats]) for k in stats[0]}
    out["matched_vs_question"] = {
        str(h): comparison(
            [s[f"matched_{h}_chosen"] for s in stats],
            [s[f"matched_{h}_fixed"] for s in stats],
        )
        for h in range(3)
    }
    for h in range(3):
        out[f"path_{h}_vs_question"] = comparison(
            [s[f"path_{h}_seeker"] for s in stats],
            [s[f"path_{h}_question"] for s in stats],
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    save_json(args.out, audit(args.panel))
