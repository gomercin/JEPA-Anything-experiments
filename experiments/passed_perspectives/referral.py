"""A discovery finished before a different musician enters the room."""

import argparse
from pathlib import Path

import numpy as np

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.summary import interval
from experiments.scoped_perspectives.scopes import rotation
from experiments.seeking_perspectives.workshop import CACHE, ORACLE, fit_step

from .rehearsal import (
    Entry,
    choose,
    full,
    history,
    material,
    need,
    newborn,
    private,
    raw,
    score,
    take,
)

SPLIT = 300001
PEOPLE = 8


def encounter(days, model, source, index, seed):
    bases = [raw(model, d.v) for d in days]
    z = np.zeros((7, 3))
    day = days[0]
    b = bases[0]
    frame = rotation(712345 + seed * 32 + index, 3)
    records = source.records[0]
    physical = np.stack([source.frame @ r.axis for r in records])
    # The transducer knows the relation between reporting frames; the fitted rule
    # sees only directions and errors. The blind fork copies the symbols literally.
    recv = physical @ frame
    axes = recv @ frame.T
    blind = np.stack([r.axis for r in records]) @ frame.T
    quality = np.array([r.error for r in records])
    gen = int(np.argmin(quality))
    own = need(day, b, z)
    chosen = choose(recv, quality, frame.T @ own @ frame)
    ixs = [] if chosen < 0 else [chosen]
    grade = np.asarray([r.personal_gain for r in records])
    mentor = int(np.argmax(grade)) if max(grade) > 0 else -1
    mentor_ids = [] if mentor < 0 else [mentor]
    states = {}
    states["private"] = private(day, b, z)
    states["conventional"] = full(day, b, z, day.ordinary)
    states["direct_experienced"] = full(day, b, z, day.direct[:, 0])
    states["direct_less_practiced"] = full(day, b, z, day.direct[:, 1])
    states["identity"] = full(day, b, z, day.offers[:, gen], 1)
    states["random_identity"] = full(day, b, z, day.offers[:, index % 2], 1)
    states["scope"] = take(day, b, z, axes, [gen], 5)
    states["scope_matched"] = take(day, b, z, axes, [gen], 11)
    states["mentor_need"] = take(day, b, z, axes, mentor_ids, 5)
    states["personal"] = take(day, b, z, axes, ixs, 11)
    states["wrong_frame"] = take(day, b, z, blind, ixs, 11)
    states["swapped"] = take(day, b, z, axes[::-1], ixs, 11)
    states["both"] = take(day, b, z, axes, [0, 1], 10)
    states["directory"] = take(day, b, z, axes, ixs, 10)
    states["directory_matched"] = take(day, b, z, axes, ixs, 11)
    weak_axes = np.stack([source.frame @ r.axis for r in source.records[1]])
    weak_id = choose(weak_axes, np.array([r.error for r in source.records[1]]), own)
    states["weak_referrer"] = take(
        day, b, z, weak_axes, [] if weak_id < 0 else [weak_id], 11
    )
    states["unearned_scope"] = take(
        day, b, z, rotation(671033 + seed * 32 + index, 3)[:2], [gen], 5
    )
    states["public_axis"] = take(
        day, b, z, np.stack([frame[:, 0], frame[:, 0]]), [gen], 5
    )
    for k, name in enumerate(("direct_in_scope", "weak_direct_in_scope")):
        states[name] = take(day, b, z, axes, [gen], 5, performer=day.direct[:, k])
    states["musical_tape"] = take(
        day,
        b,
        z,
        axes,
        [gen],
        5,
        tape=source.tape_targets,
        shared_inputs=(source.tape_x, raw(model, source.tape_v)),
    )
    states["compiled_lesson"] = take(
        day, b, z, axes, [gen], 11, function=source.tape_fit
    )
    # A name alone still allows checking the named player and scoping its reply.
    ix = slice(16, 20)
    local = Entry.from_encounter(gen, day.offers[ix, gen], day.y[ix], b[ix], frame)
    local_axes = axes.copy()
    local_axes[gen] = frame @ local.axis
    small = z + fit_step(day.x[ix], day.y[ix] - b[ix])
    states["name_check"] = take(day, b, small, local_axes, [gen], 25)
    pairs = []
    for tag in ("discover", "discover_integrate"):
        parts = []
        records_here = {}
        state = z.copy()
        for d in range(2):
            t = (index + d) % 2
            when = days[d]
            base = bases[d]
            ix = slice(16, 24)
            before = base[ix] + when.x[ix] @ state
            offer = when.offers[ix, t]
            y = when.y[ix]
            rec = Entry.from_encounter(t, offer, y, before, frame)
            records_here[t] = rec
            labels = y.copy()
            if tag == "discover_integrate" and rec.personal_gain > 0:
                u = frame @ rec.axis
                labels += np.outer((offer - y) @ u, u)
            state = state + fit_step(when.x[ix], labels - before)
            parts.append(state.copy())
        ds = np.stack([frame @ records_here[t].axis for t in (0, 1)])
        q = np.array([records_here[t].error for t in (0, 1)])
        selection = choose(ds, q, need(days[2], bases[2], state))
        parts.append(
            take(days[2], bases[2], state, ds, [] if selection < 0 else [selection], 0)
        )
        pairs.append((tag, parts))
    # Bind learner choices above, then fork from the exact recipient before rehearsal.
    counter = [take(day, b, z, axes, [k], 11) for k in (0, 1)] + [
        take(day, b, z, axes, [], 11)
    ]
    audit = [score(day, b, state, ORACLE) for state in counter]
    realised = [score(day, b, state) for state in counter]
    public_error = day.truth[ORACLE]
    skills = [
        np.mean(((src[ORACLE] - public_error) @ axes[gen]) ** 2)
        for src in (day.offers[:, gen], day.direct[:, 0], day.direct[:, 1])
    ]
    scores = {}
    for tag, first in states.items():
        second = private(days[1], bases[1], first)
        third = private(days[2], bases[2], second)
        if tag == "conventional":
            # Retain an additional, stronger always-available conventional route.
            s = full(days[1], bases[1], first, days[1].ordinary)
            t = full(days[2], bases[2], s, days[2].ordinary)
            pairs.append(("conventional_repeat", [first, s, t]))
        pairs.append((tag, [first, second, third]))
    for tag, path in pairs:
        scores[tag] = [
            score(days[i], bases[i], state) for i, state in enumerate(path)
        ] + [score(days[3], bases[3], path[-1])]
    return {
        "index": index,
        "chosen": chosen,
        "generic": gen,
        "mentor": mentor,
        "own_error": own.tolist(),
        "need_signature": (frame.T @ own @ frame).tolist(),
        "audit": audit,
        "realised": realised,
        "source_errors": [float(x) for x in skills],
        "scores": scores,
    }


def run(seed, cache):
    source = history(seed, cache)
    film = material(seed, SPLIT, 4 * PEOPLE, source)
    rows = []
    for i in range(PEOPLE):
        practiced, topic, young = newborn(seed, i)
        for stage, model in (("young", young), ("practiced", practiced)):
            r = encounter(film[i * 4 : i * 4 + 4], model, source, i, seed)
            r.update(
                stage=stage,
                recipient_model_hash=_digest(model),
                private_topic=topic.tolist(),
            )
            rows.append(r)
    return {
        "seed": seed,
        "mentor": source.provenance,
        "records": [
            {
                "source": v.source,
                "axis": v.axis.tolist(),
                "error": v.error,
                "covariance": v.covariance.tolist(),
                "full_error": v.grade,
                "gain_for_mentor": v.personal_gain,
            }
            for v in source.records[0]
        ],
        "rows": rows,
    }


def _digest(model):
    from experiments.developing_perspectives.musicians import digest

    return digest(model)


def means(f):
    out = {}
    for stage in ("young", "practiced"):
        rows = [r for r in f["rows"] if r["stage"] == stage]
        for tag in rows[0]["scores"]:
            for time, i in (("first", 0), ("late", 3), ("life", None)):
                vals = [
                    r["scores"][tag] if i is None else r["scores"][tag][i] for r in rows
                ]
                out[f"{stage}_{tag}_{time}"] = float(np.mean(vals))
    return out


def summary(rows):
    vals = [means(f) for f in rows]
    out = {k: interval([r[k] for r in vals]) for k in vals[0]}
    for stage in ("young", "practiced"):
        for alt in (
            "identity",
            "name_check",
            "scope_matched",
            "discover",
            "discover_integrate",
            "private",
            "conventional",
            "direct_experienced",
            "direct_less_practiced",
            "compiled_lesson",
            "wrong_frame",
            "directory",
        ):
            for t in ("first", "late", "life"):
                base = f"{stage}_{alt}_{t}"
                rule = f"{stage}_personal_{t}"
                out[f"{rule}_vs_{alt}"] = interval(
                    [(r[base] - r[rule]) / r[base] for r in vals]
                )
    return out


def main():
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
    save_json(a.out / "summary.json", summary(rows))


if __name__ == "__main__":
    main()
