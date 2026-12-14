"""Family-paired effects, recipient-dependent decisions and preserved joint opportunities."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import save_json
from experiments.developing_perspectives.summary import interval
from experiments.seeking_perspectives.audit import load


def scope(rows):
    results = {}
    counts = Counter()
    for h in (0, 2):
        for method in ("accuracy", "conditional_accuracy", "given_axis", "relative"):
            for other in ("hold", "private", "ordinary_teacher", "axis_gate"):
                for time in ("alone", "retained"):
                    vals = []
                    for f in rows:
                        chosen = [r for r in f["rows"] if r["h"] == h]

                        def average(k, chosen=chosen, time=time):
                            return np.mean([r["scores"][k][time][0] for r in chosen])

                        base = average(other)
                        vals.append(float((base - average(method)) / base))
                    results[f"{h}_{method}_vs_{other}_{time}"] = interval(vals)
    for f in rows:
        old = {}
        for r in f["rows"]:
            e, h = r["episode"], r["h"]
            take = np.trace(r["matrices"]["conditional_accuracy"]) > 0.5
            old[e, h] = take
            t = r["scores"]
            counts[f"accept_{h}"] += int(take)
            counts[f"evaluated_{h}"] += 1
            for tm in ("audit", "alone", "retained"):
                diff = np.mean(t["hold"][tm][0]) - np.mean(t["accuracy"][tm][0])
                counts[f"{h}_{tm}_useful"] += int(diff > 0)
                counts[f"{h}_{tm}_accepted_harm"] += int(take and diff < 0)
                counts[f"{h}_{tm}_declined_help"] += int(not take and diff > 0)
            counts[f"outside_worse_{h}"] += int(
                np.mean(t["accuracy"]["alone"][0][1:])
                > np.mean(t["hold"]["alone"][0][1:])
            )
        counts["stop_after_development"] += sum(
            old[e, 0] and not old[e, 2] for e, h in old if h == 0
        )
    return {"contrasts": results, "decisions": dict(counts)}


def joint(rows, temporal):
    counts = Counter()
    first = {}
    methods = (
        {
            "both_same": ("both", "drop_beat", "drop_phrase"),
            "both_repriced": ("both", "beat", "phrase"),
            "given_same": ("given_both", "given_beat", "given_phrase"),
        }
        if temporal
        else {
            "two_same": ("two", "drop_a", "drop_c"),
            "two_repriced": ("two", "single_a", "single_c"),
            "select_repriced": ("select", "single_a", "single_c"),
            "pre_given": ("pre_two", "pre_a", "pre_c"),
            "pre_repriced": ("pre_filled_two", "pre_filled_a", "pre_filled_c"),
        }
    )
    for f in rows:
        for r in f["rows"]:
            h = r["h"]
            scores = r["scores"]
            for name, (both, a, b) in methods.items():

                def score(k, time, scores=scores):
                    val = scores[k][time]
                    return float(np.mean(val if temporal else val[0]))

                gains = {
                    tm: min(score(a, tm), score(b, tm)) - score(both, tm)
                    for tm in ("audit", "alone", "retained")
                }
                for tag, yes in {
                    "audit": gains["audit"] > 0,
                    "both_banks": min(gains["alone"], gains["audit"]) > 0,
                    "clear_both": min(gains["alone"], gains["audit"]) > 0.01,
                    "all_three": min(gains.values()) > 0,
                    "clear_persists": min(gains["alone"], gains["audit"]) > 0.01
                    and gains["retained"] > 0,
                    "worse_both": all(
                        score(both, tm) > max(score(a, tm), score(b, tm))
                        for tm in ("audit", "alone")
                    ),
                }.items():
                    if yes:
                        key = f"{h}_{name}_{tag}"
                        counts[key] += 1
                        first.setdefault(
                            key,
                            {
                                "seed": f["seed"],
                                "episode": r["episode"],
                                "gains": gains,
                                "alone": [score(k, "alone") for k in (both, a, b)],
                                "retained": [
                                    score(k, "retained") for k in (both, a, b)
                                ],
                            },
                        )
    return {"counts": dict(counts), "examples": first}


def audit(kind, path):
    families = [load(f) for f in sorted(path.glob("*.json.gz"))]
    return scope(families) if kind == "scope" else joint(families, kind == "temporal")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("scope", "temporal", "invitations"))
    p.add_argument("panel", type=Path)
    a = p.parse_args()
    save_json(a.panel / "audit.json", audit(a.kind, a.panel))
