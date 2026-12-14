"""Estimate helpful directions using a recipient's own outcomes, then rehearse without labels."""

import argparse
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.summary import interval
from experiments.seeking_perspectives.workshop import (
    CACHE,
    EXAM,
    ORACLE,
    fit_step,
    fresh_state,
    music,
    predict,
)
from experiments.shared_rehearsal_room.room import independent
from experiments.shared_rehearsal_room.tape import partial_offers, practice_record

from .history import errors

SPLIT = 200001
EPISODES = 16
CHECK = slice(16, 32)
PAIR = slice(16, 24)
LESSON = slice(0, 16)


def rotation(seed, n):
    rng = np.random.default_rng(seed)
    q, upper = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.sign(upper.diagonal())


def masks(b, t, y):
    """Only public forecasts and personal, delayed measurements in B's reporting frame."""
    n, k = b.shape
    self_error, peer_error, diff = y - b, y - t, t - b
    gain = (self_error.T @ self_error - peer_error.T @ peer_error) / n
    values, axes = np.linalg.eigh(gain)
    _, reliable = np.linalg.eigh(peer_error.T @ peer_error / n)
    teacher = np.outer(reliable[:, 0], reliable[:, 0])
    useful = axes[:, values > 0]
    return {
        "relative": useful @ useful.T,
        "axis_gate": np.diag((gain.diagonal() > 0).astype(float)),
        "accuracy": teacher,
        "conditional_accuracy": teacher * (np.trace(teacher @ gain) > 0),
        "whole_choice": np.eye(k) * float(np.trace(gain) > 0),
        "whole": np.eye(k),
        "scalar_blend": np.eye(k)
        * np.clip(np.sum(diff * self_error) / (np.sum(diff**2) + 0.04 * n), 0, 1),
        "ridge_blend": np.linalg.solve(
            diff.T @ diff + 0.10 * n * np.eye(k), diff.T @ self_error
        ),
    }


def private_step(m, day, h, state, rows, head=0):
    state = state.copy()
    residual = m.personal[day, rows, head] - predict(m, day, h, state, rows)[:, head]
    state[head] += fit_step(m.features[day, rows], residual)
    return state


def apply_advice(m, day, h, state, target, matrix, rows=LESSON):
    state = state.copy()
    delta = target - predict(m, day, h, state, rows)[:, 0]
    state[0] += fit_step(m.features[day, rows], delta @ matrix)
    return state


def run(seed, cache):
    _, returned, *_ = independent(seed, cache)
    donors, *_ = practice_record(seed, cache)
    data = music(seed, SPLIT, EPISODES * 5, cache)
    m = partial_offers(seed, donors["one_voice"], data, SPLIT)
    native = np.diag([1.0, 0.0, 0.0])
    report = rotation(170033 + seed, 3)
    records = []
    for e in range(EPISODES):
        d = e * 5
        for h, initial in ((2, returned), (0, fresh_state())):
            listen = private_step(m, d, h, initial, PAIR)
            solo = private_step(m, d, h, initial, CHECK)
            before = predict(m, d, h, initial, PAIR)[:, 0] @ report
            advice = m.offers[d, PAIR, 3] @ report
            own = m.personal[d, PAIR, 0] @ report
            learned = masks(before, advice, own)
            learned["mispaired"] = masks(before, advice[::-1], own)["relative"]
            world = {k: report @ v @ report.T for k, v in learned.items()}
            world["given_axis"] = native
            world["hold"] = np.zeros((3, 3))
            options = {
                name: apply_advice(
                    m, d + 1, h, listen, m.offers[d + 1, LESSON, 3], weight
                )
                for name, weight in world.items()
            }
            options["paid_private"] = private_step(m, d + 1, h, listen, CHECK)
            options["private"] = private_step(m, d + 1, h, solo, CHECK)
            options["ordinary_teacher"] = apply_advice(
                m, d + 1, h, solo, m.offers[d + 1, LESSON, 4], np.eye(3)
            )
            options["ensemble_teacher"] = apply_advice(
                m, d + 1, h, solo, data.offers[d + 1, LESSON, 3], np.eye(3)
            )
            # The conventional teacher can infer its own selective update on the same budget.
            reg = masks(before, m.offers[d, PAIR, 4] @ report, own)["ridge_blend"]
            options["ordinary_blend"] = apply_advice(
                m, d + 1, h, listen, m.offers[d + 1, LESSON, 4], report @ reg @ report.T
            )
            # Cheap ordinary whole-partner/private choice from prior personal evidence.
            options["chooser"] = (
                options["whole"]
                if np.trace(learned["whole_choice"]) > 0
                else options["paid_private"]
            )
            bars = {}
            for name, child in options.items():
                full_budget = name in (
                    "private",
                    "ordinary_teacher",
                    "ensemble_teacher",
                )
                preparation = solo if full_budget else listen
                # Both specialists have now left. Subsequent practice uses personal labels only.
                later = private_step(m, d + 2, h, child, CHECK, 0)
                final = private_step(m, d + 3, h, later, CHECK, 1)
                bars[name] = {
                    "acquisition": errors(m, d, h, preparation, EXAM).tolist(),
                    "audit": errors(m, d + 1, h, child, ORACLE).tolist(),
                    "alone": errors(m, d + 1, h, child, EXAM).tolist(),
                    "private_1": errors(m, d + 2, h, later, EXAM).tolist(),
                    "private_2": errors(m, d + 3, h, final, EXAM).tolist(),
                    "retained": errors(m, d + 4, h, final, EXAM).tolist(),
                }
            records.append(
                {
                    "episode": e,
                    "h": h,
                    "matrices": {k: v.tolist() for k, v in world.items()},
                    "teacher": advice.tolist(),
                    "own": own.tolist(),
                    "before": before.tolist(),
                    "scores": bars,
                }
            )
    return {
        "seed": seed,
        "parent": m.parent,
        "rotation": report.tolist(),
        "rows": records,
    }


def metrics(family):
    out = {}
    for h in (0, 2):
        rows = [r for r in family["rows"] if r["h"] == h]
        for name in rows[0]["scores"]:
            for time in ("alone", "retained", "career", "outside"):

                def read(r):
                    t = r["scores"][name]
                    if time == "career":
                        return np.mean(
                            [
                                t[k][0]
                                for k in (
                                    "acquisition",
                                    "alone",
                                    "private_1",
                                    "private_2",
                                    "retained",
                                )
                            ]
                        )
                    if time == "outside":
                        return np.mean(t["alone"][0][1:])
                    return np.mean(t[time][0])

                out[f"{h}_{name}_{time}"] = float(np.mean([read(r) for r in rows]))
        for name in ("relative", "accuracy", "axis_gate", "conditional_accuracy"):
            mat = np.array([r["matrices"][name] for r in rows])
            out[f"{h}_{name}_active"] = float(np.mean(mat[:, 0, 0]))
            out[f"{h}_{name}_leak"] = float(
                np.mean(np.trace(mat[:, 1:, 1:], axis1=1, axis2=2))
            )
    return out


def summarize(rows):
    vals = [metrics(f) for f in rows]
    out = {k: interval([r[k] for r in vals]) for k in vals[0]}
    for h in (0, 2):
        for other in (
            "axis_gate",
            "accuracy",
            "conditional_accuracy",
            "ridge_blend",
            "mispaired",
            "whole",
            "given_axis",
            "hold",
            "private",
            "ordinary_teacher",
            "chooser",
        ):
            for t in ("alone", "retained", "career"):
                k = f"{h}_{other}_{t}"
                out[f"{h}_relative_vs_{other}_{t}"] = interval(
                    [(r[k] - r[f"{h}_relative_{t}"]) / r[k] for r in vals]
                )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("development", "fresh"))
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, default=CACHE)
    a = p.parse_args()
    setup()
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEV if a.panel == "development" else RESERVE:
        r = run(seed, a.cache)
        save_json(a.out / f"{seed}.json.gz", r)
        rows.append(r)
    save_json(a.out / "summary.json", summarize(rows))
