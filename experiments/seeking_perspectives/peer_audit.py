"""Family-paired effects of a peer's practice, remembered evidence and actual access."""

import argparse
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import save_json
from experiments.developing_perspectives.summary import comparison, interval

from .audit import load
from .peer import CHANGE
from .workshop import WEIGHTS


def family(row):
    stats = {}
    counts = {}
    for h in (0, 2):
        for world in (0, 1):
            for policy in (
                "responsive",
                "locked",
                "lagged",
                "reuse",
                "competence",
                "solo_seeker",
            ):
                path = row["paths"][f"{h}_{world}_{policy}"][CHANGE:]
                stats[f"path_{h}_{world}_{policy}"] = float(
                    np.mean([WEIGHTS[r["goal"]] @ r["mse"] for r in path])
                )
                if policy != "responsive":
                    continue
                choices = np.array([r["chosen"] == 5 and not r["replay"] for r in path])
                deliberate = np.array(
                    [r["deliberate"] == 5 and not r["explore"] for r in path]
                )
                present = np.array([5 in r["available"] for r in path])
                counts[f"peer_{h}_{world}"] = [
                    int(sum(present)),
                    int(sum(choices)),
                    int(sum(deliberate)),
                    int(choices.any()),
                ]
                stats[f"want_{h}_{world}"] = float(
                    np.mean([r["deliberate"] == 5 for r in path])
                )
                clear = used = harms = 0
                for r in path:
                    if 5 not in r["available"]:
                        continue
                    values = {
                        k: float(WEIGHTS[r["goal"]] @ v)
                        for k, v in r["option_audit"].items()
                    }
                    alternatives = [v for k, v in values.items() if k != "5"]
                    if min(alternatives) - values["5"] > 0.01:
                        clear += 1
                        used += int(r["chosen"] == 5)
                    if r["chosen"] == 5 and values["5"] > values["0"] + 0.01:
                        harms += 1
                counts[f"opportunity_{h}_{world}"] = [clear, used, harms]
    for label in ("start_0", "start_2", "middle_0", "middle_2", "end_0", "end_2"):
        for dev in (0, 1):
            cells = [
                r
                for r in row["probes"]
                if r["recipient"] == label and r["mature"] == bool(dev)
            ]
            for j in (0, 1, 2):
                stats[f"invite_{label}_{dev}_{j}"] = float(
                    np.mean([r["choices"][j] == 5 for r in cells])
                )
                stats[f"error_{label}_{dev}_{j}"] = float(
                    np.mean([r["actual"][str(r["choices"][j])] for r in cells])
                )
            for k, name in enumerate(("tape", "fresh")):
                stats[f"{name}_{label}_{dev}"] = float(
                    np.mean([r["cached_pair"][k] for r in cells])
                )
            if "raw_forks" in cells[0]:
                for arm, head in ((3, 1), (4, 1), (5, 0), (6, 0), (7, 0), (8, 1)):
                    stats[f"gain_{label}_{dev}_{arm}"] = float(
                        np.mean(
                            [
                                r["raw_forks"]["0"][head]
                                - r["raw_forks"][str(arm)][head]
                                for r in cells
                            ]
                        )
                    )
    return stats, counts


def audit(folder):
    families = [family(load(p)) for p in sorted(folder.glob("*.json.gz"))]
    vals = {k: [s[k] for s, _ in families] for k in families[0][0]}
    out = {
        "means": {k: interval(v) for k, v in vals.items()},
        "totals": {
            k: np.sum([c[k] for _, c in families], axis=0).tolist()
            for k in families[0][1]
        },
        "contrasts": {},
    }

    def pair(name, a, b):
        out["contrasts"][name] = comparison(vals[a], vals[b])

    def difference(name, a, b):
        out["contrasts"][name] = interval(
            [x - y for x, y in zip(vals[a], vals[b], strict=True)]
        )

    for h in (0, 2):
        for world in (0, 1):
            for policy in ("locked", "lagged", "reuse", "competence", "solo_seeker"):
                pair(
                    f"responsive_vs_{policy}_{h}_{world}",
                    f"path_{h}_{world}_responsive",
                    f"path_{h}_{world}_{policy}",
                )
        difference(f"natural_invite_change_{h}", f"want_{h}_1", f"want_{h}_0")
        for stage in ("start", "middle", "end"):
            label = f"{stage}_{h}"
            for dev in (0, 1):
                difference(
                    f"memory_invite_{label}_{dev}",
                    f"invite_{label}_{dev}_1",
                    f"invite_{label}_{dev}_0",
                )
                pair(
                    f"right_vs_wrong_{label}_{dev}",
                    f"error_{label}_{dev}_{dev}",
                    f"error_{label}_{dev}_{1 - dev}",
                )
                pair(
                    f"fresh_vs_tape_{label}_{dev}",
                    f"fresh_{label}_{dev}",
                    f"tape_{label}_{dev}",
                )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    save_json(a.out, audit(a.folder))
