"""Recompute the contrasts from individual tracks and replay a whole family per panel."""

import itertools
import json
import math
import tempfile
from pathlib import Path
from statistics import mean, stdev

from experiments.developing_perspectives.encounter import setup

from .other_drummer import family
from .reunion import ANCESTOR, HERE, read, seed_result

EVIDENCE = HERE / "evidence"


def check(treated, reference, saved):
    assert len(reference) == len(treated) == 20
    for stat, differences in (
        ("absolute", [b - a for a, b in zip(treated, reference, strict=True)]),
        ("fraction", [1 - a / b for a, b in zip(treated, reference, strict=True)]),
    ):
        assert all(math.isfinite(x) for x in differences)
        center = mean(differences)
        half = 2.093024 * stdev(differences) / math.sqrt(20)
        stats = saved[stat]
        for x, y in zip(
            (center, center - half, center + half, *differences),
            (stats["mean"], *stats["ci"], *stats["values"]),
            strict=True,
        ):
            assert math.isclose(x, y, abs_tol=1e-12)
        assert stats["positive"] == sum(x > 0 for x in differences)


def witnesses(row):
    w = row["witness_data"]
    pairs = list(itertools.combinations(range(len(w["target"])), 2))

    def distance(values, p):
        return math.dist(values[p[0]], values[p[1]]) / math.sqrt(3)

    close = sorted(pairs, key=lambda p: distance(w["old_b"], p))[: len(pairs) // 100]
    out = {}
    for name, pick in (("divergent", max), ("similar", min)):
        i, j = pick(close, key=lambda p: distance(w["a"]["trained"], p))
        d = max(
            range(3),
            key=lambda d: abs(w["a"]["trained"][i][d] - w["a"]["trained"][j][d]),
        )
        out[name] = (i, j, d)
    return out


def archives():
    rows = read(EVIDENCE / "reunion/paired.json.gz")
    report = json.loads((EVIDENCE / "reunion/summary.json").read_text())
    assert [r["seed"] for r in rows] == list(range(2401, 2421))
    parents = read(ANCESTOR / "lesson/parents.json.gz")
    for row, parent in zip(rows, parents, strict=True):
        assert row["parent_hashes"] == parent["state_sha256"]
        assert row["b_start"] == row["parent_hashes"]["b_after"]
        w = row["witness_data"]
        for arm, cells in row["arms"].items():
            for cell in cells.values():
                assert cell["curve"]["0"] == row["arms"]["echo"]["0"]["curve"]["0"]
            for i, (pred, truth) in enumerate(
                zip(w["direct_b"][arm], w["target"], strict=True)
            ):
                assert math.isclose(
                    mean((a - b) ** 2 for a, b in zip(pred, truth, strict=True)),
                    cells["160"]["direct"][i],
                    abs_tol=1e-12,
                )
    for step in ("0", "160"):
        for metric in ("native", "direct", "12", "24", "96"):
            data = {}
            for arm in rows[0]["arms"]:
                cells = [r["arms"][arm][step] for r in rows]
                data[arm] = [
                    mean(
                        c[metric]
                        if metric in ("native", "direct")
                        else c["curve"][metric]
                    )
                    for c in cells
                ]
            for arm, values in data.items():
                if arm != "trained":
                    check(
                        data["trained"],
                        values,
                        report["checkpoints"][step][metric]["trained_vs"][arm],
                    )
    hybrid = lambda arm: [mean(r["arms"][arm]["160"]["direct"]) for r in rows]
    check(
        hybrid("trained_residual"),
        hybrid("trained_projection"),
        report["residual_vs_projection"],
    )
    assert witnesses(rows[0]) == {"divergent": (84, 119, 1), "similar": (51, 63, 1)}
    crossed = read(EVIDENCE / "identity/paired.json.gz")
    report = json.loads((EVIDENCE / "identity/summary.json").read_text())
    parents = read(ANCESTOR / "second/parents.json.gz")
    assert [r["seed"] for r in crossed] == list(range(1601, 1621))
    for row, parent in zip(crossed, parents, strict=True):
        assert row["parent_hashes"] == parent["state_sha256"]
        for k in ("trained", "untrained"):
            assert (
                row["teachers"]["original_" + k]["first_hash"]
                == row["parent_hashes"][k]
            )
    for metric in ("direct", "turn"):

        def pairing(state, swap, metric=metric):
            scores = []
            for row in crossed:
                cells = row["receivers"]
                matches = (
                    (("original", "other"), ("other", "original"))
                    if swap
                    else (("original", "original"), ("other", "other"))
                )
                v = [cells[p][t + "_" + state] for p, t in matches]
                scores.append(
                    mean(
                        mean(c["direct"] if metric == "direct" else c["turn"]["24"])
                        for c in v
                    )
                )
            return scores

        own, foreign = pairing("trained", False), pairing("trained", True)
        check(own, foreign, report[metric]["own_trained_vs"]["other_trained"])
        check(
            own,
            pairing("untrained", False),
            report[metric]["own_trained_vs"]["own_untrained"],
        )
        check(
            foreign,
            pairing("untrained", True),
            report[metric]["other_trained_vs_other_untrained"],
        )
    return rows[0], crossed[0]


def main():
    reunion, cross = archives()
    setup()
    with tempfile.TemporaryDirectory() as path:
        cache = Path(path)
        assert seed_result(2401, cache, 12) == reunion
        assert family(1601, cache) == cross
    print(
        "Paired intervals, sensor-only predictions, passage selection and both complete replay records verified."
    )


if __name__ == "__main__":
    main()
