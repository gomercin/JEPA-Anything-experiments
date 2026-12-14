"""Reproduce the original cases and every seeded comparison, then check joint witnesses."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.summary import interval
from experiments.seeking_perspectives.audit import load
from experiments.seeking_perspectives.workshop import CACHE
from experiments.shared_rehearsal_room.room import HERE as ROOM

from . import audit, composition, history, invitations, scopes


def together(rows, temporal):
    found = {}
    for h in (0, 2):
        witness = None
        counts = {
            "paired": 0,
            "retained": 0,
            "clear_persisted": 0,
            "also_private": 0,
            "also_conventional": 0,
        }
        for f in rows:
            for r in f["rows"]:
                if r["h"] != h:
                    continue
                names = (
                    ("both", "drop_beat", "drop_phrase", "drop_both", "beat", "phrase")
                    if temporal
                    else (
                        "two",
                        "drop_a",
                        "drop_c",
                        "drop_both",
                        "single_a",
                        "single_c",
                    )
                )

                def score(k, time, row=r):
                    t = row["scores"][k][time]
                    return float(np.mean(t if temporal else t[0]))

                gains = {
                    t: min(score(k, t) for k in names[1:]) - score(names[0], t)
                    for t in ("alone", "audit", "retained")
                }
                if min(gains["alone"], gains["audit"]) > 0:
                    counts["paired"] += 1
                    if gains["retained"] > 0:
                        counts["retained"] += 1
                        clear = min(gains["alone"], gains["audit"]) > 0.01
                        counts["clear_persisted"] += int(clear)
                        pc = (
                            ("private", "private_focus", "self")
                            if temporal
                            else ("private",)
                        )
                        comparator = "ordinary" if temporal else "conventional"
                        counts["also_private"] += int(
                            all(
                                score(names[0], t) < min(score(k, t) for k in pc)
                                for t in gains
                            )
                        )
                        counts["also_conventional"] += int(
                            all(
                                score(names[0], t) < score(comparator, t) for t in gains
                            )
                        )
                        if witness is None or (clear and not witness["clear"]):
                            witness = {
                                "seed": f["seed"],
                                "episode": r["episode"],
                                "clear": clear,
                                "differences": gains,
                                "scores": {
                                    k: {t: score(k, t) for t in gains}
                                    for k in (*names, *pc, comparator)
                                },
                            }
        found[str(h)] = {"counts": counts, "witness": witness}
    return found


def check(replay, cache):
    setup()
    base = history.HERE / "evidence"
    archive = load(base / "history/forks.json.gz")
    report = {"family_replays": [], "checked": []}
    if replay:
        assert archive == [history.run(s, cache) for s in RESERVE]
    hs = history.summarize(archive)
    assert hs == json.loads((base / "history/summary.json").read_text())
    for name in ("hold", "fallback", "best_available"):
        report["historical_both_vs_" + name] = sum(
            all(r[b][name] > r[b]["voice"] + 1e-12 for b in ("audit", "exam"))
            for r in hs["cases"]
        )
    for seed in (*DEV, *RESERVE):
        parents = load(
            ROOM
            / "evidence"
            / ("tape-dev" if seed in DEV else "tape-fresh")
            / f"{seed}.json.gz"
        )
        for module, stem in (
            (scopes, "scope"),
            (composition, "compose"),
            (invitations, "requests"),
        ):
            directory = base / (stem + ("-dev" if seed in DEV else "-fresh"))
            row = load(directory / f"{seed}.json.gz")
            assert row["parent"] == parents["parent"]
            if module == invitations:
                assert row["first"] == parents["hashes"]["one_voice"]
                assert row["colleague"] != row["colleague_before"]
            if replay:
                assert row == module.run(seed, cache), (stem, seed)
        report["checked"].append(seed)
        if replay:
            report["family_replays"].append(seed)
    for module, stem, kind in (
        (scopes, "scope", "scope"),
        (composition, "compose", "temporal"),
        (invitations, "requests", "invitations"),
    ):
        path = base / (stem + "-fresh")
        rows = [load(f) for f in sorted(path.glob("*.json.gz"))]
        assert module.summarize(rows) == json.loads((path / "summary.json").read_text())
        assert audit.audit(kind, path) == json.loads((path / "audit.json").read_text())
        if stem != "scope":
            report[stem + "_joint"] = together(rows, kind == "temporal")
        if stem == "requests":
            report["topic_squared_overlap_with_original"] = interval(
                [float(r["topic"][0] ** 2) for r in rows]
            )
            for h in (0, 2):
                v = [module.metrics(r) for r in rows]
                for alt in ("stale_c", "stale_direction"):
                    for t in ("alone", "retained"):
                        report[f"{h}_trained_vs_{alt}_{t}"] = interval(
                            [
                                (r[f"{h}_{alt}_{t}"] - r[f"{h}_two_{t}"])
                                / r[f"{h}_{alt}_{t}"]
                                for r in v
                            ]
                        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    save_json(a.output, check(a.replay, a.cache))
