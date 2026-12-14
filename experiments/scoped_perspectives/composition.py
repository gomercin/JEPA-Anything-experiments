"""Learn a map from two untitled forecasts into the recipient's own two clocks."""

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
from .scopes import CHECK, private_step, rotation

SPLIT = 200002
EPISODES = 12
CAL = 4
SPAN = 8
SOURCES = {"both": (3, 0), "beat": (3,), "phrase": (0,), "ordinary": (4, 1), "self": ()}
VIEWS = {"both": (0, 1), "beat": (0,), "phrase": (1,), "ordinary": (2, 3), "self": ()}


def calibrate(m, start, h, initial, count):
    state = initial.copy()
    # Six-component backing costs two three-vector observations. Each consulted
    # musician adds one per passage. All remaining tokens are usable for private work.
    n = 16 // (2 + count)
    rows = []
    for j in range(CAL):
        d = start + j
        for head in range(2):
            bonus = int(count == 1 and head == j % 2)
            state = private_step(m, d, h, state, slice(16, 16 + n + bonus), head)
        rows.extend((d, i) for i in range(16, 16 + n))
    return state, rows


def sample(m, h, state, days, idx, q, source_views):
    # These are learner observations. This interface cannot read clean scores.
    features = m.features[days, idx]
    b = (m.bases[days, idx, h] + np.einsum("nk,hkj->nhj", features, state)).reshape(
        -1, 6
    ) @ q
    own = np.column_stack([features, b])
    ts = [m.offers[days, idx, k] @ rot for k, rot in source_views]
    return b, own, ts


def regress(x, y):
    # Isotropic regularization gives every receiver-output direction equal rights.
    return np.linalg.solve(x.T @ x + len(x) * 0.04 * np.eye(x.shape[1]), x.T @ y)


def design(own, signals, selected):
    return np.column_stack([own, *[signals[i] for i in selected]])


def distill(m, d, state, delta, q):
    # The apparatus decodes B's own output frame. The maps fitted in that frame
    # never see the waveform axes, the teacher's specialty or the physical clocks.
    native = (delta @ q.T).reshape(-1, 2, 3)
    x = m.features[d, : len(delta)]
    child = state.copy()
    for head in range(2):
        child[head] += fit_step(x, native[:, head])
    return child


def visit(m, start, h, initial, kind, q, rotations):
    src = SOURCES[kind]
    views = [(k, rotations[i]) for k, i in zip(src, VIEWS[kind], strict=True)]
    state, origins = calibrate(m, start, h, initial, len(src))
    days, idx = np.asarray(origins).T
    b, own, ss = sample(m, h, state, days, idx, q, views)
    # The recipient can replay its own current forecast on its saved calibration material.
    target = m.personal[days, idx].reshape(-1, 6) @ q - b
    lesson = start + CAL
    methods = {}

    def integrate(name, selected, n):
        x = design(own, ss, selected)
        coeff = regress(x, target)
        _, new_own, new_signals = sample(
            m, h, state, lesson, np.arange(n), q, [views[i] for i in selected]
        )
        pred = np.column_stack([new_own, *new_signals]) @ coeff
        methods[name] = distill(m, lesson, state, pred, q)
        return coeff

    all_sources = tuple(range(len(src)))
    n = 8 if len(src) == 2 else 16
    weights = integrate(kind, all_sources, n)
    # Conventional multi-output regression restricted to privately observed variables.
    if kind == "both":
        for name, ids in (
            ("drop_beat", (1,)),
            ("drop_phrase", (0,)),
            ("drop_both", ()),
        ):
            integrate(name, ids, 8)
        # Compare single-source translators by leaving out an entire calibration
        # date at a time; the winner gets all 16 integration messages.
        scores = []
        for i in range(2):
            x = design(own, ss, (i,))
            residual = np.empty_like(target)
            for d in np.unique(days):
                keep = days != d
                residual[~keep] = target[~keep] - x[~keep] @ regress(
                    x[keep], target[keep]
                )
            scores.append(float(np.mean(residual**2)))
        winner = int(np.argmin(scores))
        integrate("choose_partner", (winner,), 16)
        # The published native jobs and instrument transforms are given only here.
        for key, beat, phrase in (
            ("given_both", True, True),
            ("given_beat", True, False),
            ("given_phrase", False, True),
            ("literal_whole", True, True),
        ):
            child = state.copy()
            base = predict(m, lesson, h, state, slice(0, 8))
            if beat:
                delta = m.offers[lesson, :8, 3] - base[:, 0]
                if key != "literal_whole":
                    delta = delta.copy()
                    delta[:, 1:] = 0
                child[0] += fit_step(m.features[lesson, :8], delta)
            if phrase:
                child[1] += fit_step(
                    m.features[lesson, :8], m.offers[lesson, :8, 0] - base[:, 1]
                )
            methods[key] = child
    elif kind == "self":
        methods["private"] = state.copy()
        for head in range(2):
            methods["private"] = private_step(
                m,
                lesson,
                h,
                methods["private"],
                slice(16 + 8 * head, 24 + 8 * head),
                head,
            )
        # Current-error private choice has 16 labels and can put all on one clock.
        # Estimate need on old paid recordings, not on the new lesson's future.
        err = ((target @ q.T).reshape(-1, 2, 3) ** 2).mean(axis=(0, 2))
        methods["private_focus"] = private_step(
            m, lesson, h, state, CHECK, int(np.argmax(err))
        )
    out = {}
    for name, child in methods.items():
        native = private_step(m, lesson + 1, h, child, CHECK, 0)
        final = private_step(m, lesson + 2, h, native, CHECK, 1)
        out[name] = {
            "prepared": errors(m, lesson, h, state, EXAM).tolist(),
            "alone": errors(m, lesson, h, child, EXAM).tolist(),
            "audit": errors(m, lesson, h, child, ORACLE).tolist(),
            "retained": errors(m, lesson + 3, h, final, EXAM).tolist(),
        }
    # Recover physical sensitivity only in the audit. Signed maps allow a teacher's
    # scalar part to predict a different direction or horizon in B.
    audit_maps = []
    for i, (_, rot) in enumerate(views):
        coeff = weights[own.shape[1] + 3 * i : own.shape[1] + 3 * i + 3]
        audit_maps.append((rot @ coeff @ q.T).tolist())
    return out, audit_maps


def run(seed, cache):
    _, returned, *_ = independent(seed, cache)
    donors, *_ = practice_record(seed, cache)
    m = partial_offers(
        seed, donors["one_voice"], music(seed, SPLIT, EPISODES * SPAN, cache), SPLIT
    )
    q = rotation(287904 + seed, 6)
    rots = [rotation(760138 + 17 * seed + i, 3) for i in range(4)]
    records = []
    for e in range(EPISODES):
        for h, state in ((2, returned), (0, fresh_state())):
            out = {}
            maps = {}
            for k in SOURCES:
                methods, mapping = visit(m, e * SPAN, h, state, k, q, rots)
                out.update(methods)
                maps[k] = mapping
            records.append({"episode": e, "h": h, "scores": out, "audit_maps": maps})
    return {"seed": seed, "parent": m.parent, "rows": records}


def metrics(f):
    out = {}
    for h in (0, 2):
        rows = [r for r in f["rows"] if r["h"] == h]
        for k in rows[0]["scores"]:
            for time in ("prepared", "alone", "retained"):
                out[f"{h}_{k}_{time}"] = float(
                    np.mean([r["scores"][k][time] for r in rows])
                )
        for clock in range(2):
            for k in ("both", "drop_beat", "drop_phrase", "drop_both"):
                out[f"{h}_{k}_clock{clock}"] = float(
                    np.mean([r["scores"][k]["alone"][clock] for r in rows])
                )
    return out


def summarize(rows):
    vals = [metrics(f) for f in rows]
    out = {k: interval([r[k] for r in vals]) for k in vals[0]}
    for h in (0, 2):
        for name, opts in (
            ("same", ("drop_beat", "drop_phrase")),
            ("repriced", ("beat", "phrase")),
            ("whole_choice", ("choose_partner",)),
            ("private", ("private", "private_focus", "self")),
            ("ordinary", ("ordinary",)),
            ("given", ("given_both",)),
            ("self_only", ("drop_both",)),
        ):
            for t in ("alone", "retained"):
                ref = [min(r[f"{h}_{a}_{t}"] for a in opts) for r in vals]
                out[f"{h}_both_vs_{name}_{t}"] = interval(
                    [
                        (x - r[f"{h}_both_{t}"]) / x
                        for r, x in zip(vals, ref, strict=True)
                    ]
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
