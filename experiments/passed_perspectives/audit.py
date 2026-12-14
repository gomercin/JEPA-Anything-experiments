"""Recount third-person effects and commissioning break-even from the charged paths."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import save_json
from experiments.developing_perspectives.summary import interval
from experiments.seeking_perspectives.audit import load


def lasting(values):
    return next((i + 1 for i in range(len(values)) if min(values[i:]) > 0), None)


def visit(families):
    contrasts = {}
    counts = Counter()
    examples = {}
    payback = {}
    for stage in ("young", "practiced"):
        cases = [[r for r in f["rows"] if r["stage"] == stage] for f in families]
        for rule, alts in (
            (
                "scope",
                (
                    "discover",
                    "discover_integrate",
                    "unearned_scope",
                    "name_check",
                    "private",
                    "conventional",
                    "weak_direct_in_scope",
                    "direct_in_scope",
                    "compiled_lesson",
                    "identity",
                ),
            ),
            (
                "personal",
                ("scope_matched", "directory_matched", "mentor_need", "wrong_frame"),
            ),
        ):
            for alt in alts:
                for t, i in (("first", 0), ("late", 3), ("life", None)):
                    changes = []
                    for rows in cases:

                        def ave(k, rows=rows, i=i):
                            return np.mean(
                                [
                                    r["scores"][k] if i is None else r["scores"][k][i]
                                    for r in rows
                                ]
                            )

                        b = ave(alt)
                        changes.append(float((b - ave(rule)) / b))
                    contrasts[f"{stage}_{rule}_vs_{alt}_{t}"] = interval(changes)
        for alt in (
            "discover",
            "discover_integrate",
            "private",
            "direct_experienced",
            "compiled_lesson",
            "conventional",
        ):
            ledgers = []
            for f, rows in zip(families, cases, strict=True):
                cost = sum(a - b for a, b in f["mentor"]["charged_scores"]["2"][:2])
                diff = [sum(r["scores"][alt]) - sum(r["scores"]["scope"]) for r in rows]
                net = np.cumsum(diff) - cost
                ledgers.append(
                    {
                        "seed": f["seed"],
                        "discovery_cost": cost,
                        "marginal": diff,
                        "net": net.tolist(),
                        "first": next(
                            (i + 1 for i, v in enumerate(net) if v > 0), None
                        ),
                        "lasting": lasting(net),
                    }
                )
            clears = [p["lasting"] for p in ledgers if p["lasting"] is not None]
            payback[f"{stage}_{alt}"] = {
                "families": ledgers,
                "paid_through_eight": len(clears),
                "median_among_payers": float(np.median(clears)) if clears else None,
                "net_at_eight": interval([p["net"][-1] for p in ledgers]),
            }
        for f, rows in zip(families, cases, strict=True):
            for r in rows:
                assert r["scores"]["personal"] == r["scores"]["directory_matched"]
                g = r["generic"]
                picked = r["chosen"] if r["chosen"] >= 0 else 2
                ideal = np.argmin(r["audit"])
                grade = r["source_errors"]
                weak = grade[2] > grade[0]
                s = r["scores"]
                for key, yes in {
                    "all": True,
                    "weak_performer": weak,
                    "weak_and_better_referral": weak
                    and s["scope"][0] < s["weak_direct_in_scope"][0],
                    "weak_referral_beats_direct_and_discovery": weak
                    and s["scope"][0]
                    < min(s["weak_direct_in_scope"][0], s["discover"][0]),
                    "weak_retained": weak
                    and all(
                        s["scope"][i]
                        < min(s["weak_direct_in_scope"][i], s["discover"][i])
                        for i in (0, 3)
                    ),
                    "root_performs_better_here": grade[1] <= grade[0],
                    "own_use_would_decline": f["records"][g]["gain_for_mentor"] <= 0,
                    "scope_beats_private": s["scope"][0] < s["private"][0],
                    "personal_agrees_oracle": picked == ideal,
                    "personal_declined": picked == 2,
                    "switched_from_generic": picked != g,
                    "switch_helped": picked != g
                    and r["realised"][picked] < r["realised"][g],
                    "switch_hurt": picked != g
                    and r["realised"][picked] > r["realised"][g],
                }.items():
                    if yes:
                        k = f"{stage}_{key}"
                        counts[k] += 1
                        examples.setdefault(
                            k,
                            {
                                "family": f["seed"],
                                "index": r["index"],
                                "scope": s["scope"],
                                "scoped_direct": s["weak_direct_in_scope"],
                                "private": s["private"],
                                "discover": s["discover"],
                                "source_errors": grade,
                            },
                        )
    for f in families:
        people = {}
        for r in f["rows"]:
            people[r["index"], r["stage"]] = r
        for (i, h), r in people.items():
            if h == "practiced":
                prev = people[i, "young"]["chosen"]
                if r["chosen"] != prev:
                    counts["different_after_practice"] += 1
                    now = 2 if r["chosen"] < 0 else r["chosen"]
                    was = 2 if prev < 0 else prev
                    counts["revision_helped"] += int(
                        r["realised"][now] < r["realised"][was]
                    )
    return {
        "contrasts": contrasts,
        "counts": dict(counts),
        "examples": examples,
        "payback": payback,
    }


def relay(families):
    counts = Counter()
    examples = {}
    contrasts = {}
    for world in ("stable", "changed"):
        for policy in families[0]["paths"][world]:
            for f in families:
                rows = f["paths"][world][policy]
                for r in rows:
                    i = r["i"]
                    if i < 6:
                        continue
                    new = any(author >= 0 for author, date, q in r["incoming"].values())
                    acted = bool(r["asks"] and r["incoming"][str(r["asks"][0])][0] >= 0)
                    gain = r["old_fork"][0] - r["scores"][0]
                    audit = r["old_fork"][1] - r["first_audit"]
                    for n, y in {
                        "openings": True,
                        "with_card": bool(r["incoming"]),
                        "renewed": new,
                        "used_successor": acted,
                        "earlier_than_previous": acted
                        and r["incoming"][str(r["asks"][0])][0] < i - 1,
                        "changed_choice": r["asks"] != r["old_asks"],
                        "renewal_helped": acted and min(gain, audit) > 0,
                        "renewal_hurt": acted and max(gain, audit) < 0,
                        "duets": r["joined"],
                        "published": r["wrote"],
                    }.items():
                        if y:
                            k = f"{world}_{policy}_{n}"
                            counts[k] += 1
                            examples.setdefault(
                                k,
                                [
                                    f["seed"],
                                    i,
                                    r["incoming"],
                                    r["asks"],
                                    r["old_asks"],
                                    gain,
                                    audit,
                                ],
                            )
            if policy in ("relay", "shelf", "pooled", "cold_relay", "frozen"):
                val = []
                for f in families:
                    rows = f["paths"][world][policy][6:]
                    val.append(
                        float(
                            np.mean([r["old_fork"][0] - r["scores"][0] for r in rows])
                        )
                    )
                contrasts[world + "_" + policy + "_renewal"] = interval(val)
            if policy in ("shelf", "relay"):
                effects = []
                checked = []
                for f in families:
                    first = []
                    second = []
                    for r in f["paths"][world][policy][6:]:
                        p = r["changed_teacher_probe"]
                        first.append(p[1] - p[0] if p else 0.0)
                        second.append(p[3] - p[2] if p else 0.0)
                        if p:
                            counts[f"{world}_{policy}_C_refresh_available"] += 1
                            counts[f"{world}_{policy}_C_refresh_asked"] += int(
                                r["asks"] == [1]
                            )
                            counts[f"{world}_{policy}_C_refresh_beneficial"] += int(
                                min(p[1] - p[0], p[3] - p[2]) > 1e-10
                            )
                            counts[f"{world}_{policy}_C_refresh_adverse"] += int(
                                max(p[1] - p[0], p[3] - p[2]) < -1e-10
                            )
                    effects.append(float(np.mean(first)))
                    checked.append(float(np.mean(second)))
                contrasts[f"{world}_{policy}_C_scope"] = interval(effects)
                contrasts[f"{world}_{policy}_C_scope_audit"] = interval(checked)
    return {"counts": dict(counts), "examples": examples, "contrasts": contrasts}


def notes(families):
    out = {}
    for world in ("changed", "stable"):
        for rule in ("anchors", "cue", "cue_cached"):
            first, final, overlap, audit_results = [], [], [], []
            pairs = 0
            for f in families:
                rows = f["paths"][world][rule]
                active = [r for r in rows if r.get("frame_fork")]
                pairs += sum(bool(r["asks"]) for r in active)
                overlap.append(
                    float(
                        np.mean(
                            [
                                v
                                for r in active
                                for v in r["frame_fork"]["squared_overlap"].values()
                            ]
                        )
                    )
                )
                first.append(
                    sum(r["frame_fork"]["literal"][0] - r["scores"][0] for r in active)
                    / len(rows)
                )
                audit_results.append(
                    sum(
                        r["frame_fork"]["literal"][1] - r["first_audit"] for r in active
                    )
                    / len(rows)
                )
                final.append(float(np.mean([r["scores"][-1] for r in rows])))
            out[f"{world}_{rule}"] = {
                "local_overlap": interval(overlap),
                "same_invitation_same_fee": interval(first),
                "audit_same_invitation_same_fee": interval(audit_results),
                "final_solo": interval(final),
                "invited_with_card": pairs,
            }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("visit", "relay", "notes"))
    p.add_argument("path", type=Path)
    a = p.parse_args()
    rows = [load(f) for f in sorted(a.path.glob("*.json.gz"))]
    save_json(
        a.path / "audit.json",
        {"visit": visit, "relay": relay, "notes": notes}[a.kind](rows),
    )


if __name__ == "__main__":
    main()
