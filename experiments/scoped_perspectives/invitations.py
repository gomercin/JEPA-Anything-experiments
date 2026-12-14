"""Ask for scalar lessons in directions inferred from two musicians' independent work."""

import argparse
import copy
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.musicians import (
    Musician,
    batches,
    digest,
    examples,
    record,
)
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
from .scopes import CHECK, LESSON, PAIR, apply_advice, private_step, rotation

SPLIT = 200003
EPISODES = 16
SPAN = 6


def colleague(seed):
    # This musician picks one part of its *own* problem before practicing it.
    # No vector, basis of the other musician, or B's needs enter this decision.
    stranger = seed + 71000
    _, tracks = record(stranger, "b", 32)
    x, y = examples(tracks)
    model = Musician(x, 3, 10000 * stranger + 902)
    initial = copy.deepcopy(model).requires_grad_(False)
    with torch.no_grad():
        err = model(x) - y
        _, vec = torch.linalg.eigh(err.T @ err / len(err))
        topic = vec[:, -1]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for ids in batches(len(y), 160, 10000 * stranger + 912):
        optimizer.zero_grad(set_to_none=True)
        loss = ((model(x[ids]) - y[ids]) @ topic).square().mean()
        loss.backward()
        optimizer.step()
    return model.requires_grad_(False), topic.numpy(), initial


def direction(teacher, own, before):
    diff = teacher - own
    _, axes = np.linalg.eigh(diff.T @ diff)
    u = axes[:, 0]
    gain = np.mean(((own - before) @ u) ** 2 - ((own - teacher) @ u) ** 2)
    return u, float(gain)


def transmit(notes, count, request):
    """The sender can transmit a requested scalar or its ordinary full forecast."""
    return notes[:count] if request is None else notes[:count] @ request


def scoped(
    m,
    d,
    h,
    state,
    directions,
    invited,
    *,
    senders,
    read=16,
    headers=True,
    fill=True,
    discard=(),
    additive=False,
):
    # A new sample and a buffered, mature private sample are different tracks.
    # A full lesson has 16 origins and 48 scalar receipts. Request coefficients
    # consume the same scalar budget. Sending a scalar never saves a forward pass.
    read = int(read)
    tokens = (3 + read if headers else 3 * read) * len(invited)
    remaining = 48 - tokens
    if remaining < 0:
        raise ValueError("Exceeded the rehearsal budget")
    child = state.copy()
    base = predict(m, d, h, state, slice(0, read))[:, 0]
    active = []
    residuals = []
    for i in invited:
        axis = directions[i]
        response = senders[i](read, axis if headers else None)
        if i not in discard:
            scalar = response if headers else response @ axis
            residuals.append(fit_step(m.features[d, :read], scalar - base @ axis))
            active.append(i)
    if active:
        u = directions[active]
        coeff = np.column_stack(residuals)
        inverse = (
            np.eye(len(active))
            if additive
            else np.linalg.inv(u @ u.T + 0.08 * np.eye(len(active)))
        )
        child[0] += coeff @ inverse @ u
    # Ordinary private component rehearsal on unclaimed directions. Repriced singles
    # get all returned capacity. Deleted-source controls retain the original budget.
    if fill:
        if invited:
            _, _, vt = np.linalg.svd(directions[invited], full_matrices=True)
            complement = vt[len(invited) :]
        else:
            complement = np.eye(3)
        priv = predict(m, d, h, state, CHECK)[:, 0]
        for j, u in enumerate(complement):
            n = min(16, (remaining + len(complement) - 1 - j) // len(complement))
            if n:
                delta = (m.personal[d, 16 : 16 + n, 0] - priv[:n]) @ u
                child[0] += np.outer(fit_step(m.features[d, 16 : 16 + n], delta), u)
    return child


def run(seed, cache):
    _, returned, *_ = independent(seed, cache)
    donors, *_ = practice_record(seed, cache)
    c, topic, young = colleague(seed)
    m = music(seed, SPLIT, EPISODES * SPAN, cache)
    a = partial_offers(seed, donors["one_voice"], m, SPLIT).offers[:, :, 3]
    b = partial_offers(seed, c, m, SPLIT).offers[:, :, 3]
    early_c = partial_offers(seed, young, m, SPLIT).offers[:, :, 3]
    streams = [a, b]
    truth = np.stack([[1.0, 0.0, 0.0], topic])
    q = rotation(819433 + seed, 3)
    records = []
    for e in range(EPISODES):
        s = e * SPAN
        d = s + 2
        offers = [v[d, :16] for v in streams]
        for h, initial in ((2, returned), (0, fresh_state())):
            state = initial
            isolated = initial
            directions = []
            gains = []
            grades = []
            for j, stream in enumerate(streams):
                before = predict(m, s + j, h, state, PAIR)[:, 0] @ q
                teacher = stream[s + j, PAIR] @ q
                own = m.personal[s + j, PAIR, 0] @ q
                u, gain = direction(teacher, own, before)
                grades.append(float(np.mean((teacher - own) ** 2)))
                directions.append(q @ u)
                gains.append(gain)
                state = private_step(m, s + j, h, state, PAIR)
                isolated = private_step(m, s + j, h, isolated, CHECK)
            young_direction, _ = direction(early_c[s + 1, PAIR] @ q, own, before)
            stale = np.stack([directions[0], q @ young_direction])
            dirs = np.stack(directions)
            invited = np.flatnonzero(np.asarray(gains) > 0).tolist()
            opts = {}

            rehearse = partial(
                scoped, m, d, h, senders=[partial(transmit, v) for v in offers]
            )

            opts["two"] = rehearse(state, dirs, [0, 1])
            sampled_early = [
                partial(transmit, offers[0]),
                partial(transmit, early_c[d, :16]),
            ]
            opts["stale_c"] = scoped(
                m, d, h, state, stale, [0, 1], senders=sampled_early
            )
            opts["stale_direction"] = rehearse(state, stale, [0, 1])
            opts["select"] = rehearse(state, dirs, invited)
            opts["one_a"] = rehearse(state, dirs, [0])
            opts["one_c"] = rehearse(state, dirs, [1])
            opts["drop_a"] = rehearse(state, dirs, [0, 1], discard=(0,))
            opts["drop_c"] = rehearse(state, dirs, [0, 1], discard=(1,))
            opts["drop_both"] = rehearse(state, dirs, [0, 1], discard=(0, 1))
            opts["post_filter"] = rehearse(state, dirs, [0, 1], read=8, headers=False)
            opts["unused"] = rehearse(state, dirs, [0, 1], fill=False)
            opts["sum"] = rehearse(state, dirs, [0, 1], additive=True)
            opts["given"] = rehearse(state, truth, [0, 1])
            # This diagnostic asks if an opportunity existed *before* discovery.
            # No elapsed learning or cost credit is inferred from this fork.
            for name, ids in (("pre_two", [0, 1]), ("pre_a", [0]), ("pre_c", [1])):
                opts[name] = rehearse(initial, truth, ids, fill=False)
            for name, ids in (
                ("pre_filled_two", [0, 1]),
                ("pre_filled_a", [0]),
                ("pre_filled_c", [1]),
            ):
                opts[name] = rehearse(initial, truth, ids)
            opts["pre_private"] = private_step(m, d, h, initial, CHECK)
            opts["pre_hold"] = initial
            opts["paid_hold"] = state
            opts["paid_private"] = private_step(m, d, h, state, CHECK)
            opts["private"] = private_step(m, d, h, isolated, CHECK)
            opts["conventional"] = apply_advice(
                m, d, h, isolated, m.offers[d, LESSON, 4], np.eye(3)
            )
            winner = int(np.argmin(grades))
            opts["whole_partner"] = apply_advice(
                m, d, h, state, offers[winner], np.eye(3)
            )
            # Each standalone peer can also spend its unnecessary discovery slot on
            # 16 intact private labels. Re-evaluate the exact receiver in that branch.
            for i, name in enumerate(("single_a", "single_c")):
                base = initial
                for j in range(2):
                    base = private_step(m, s + j, h, base, PAIR if j == i else CHECK)
                opts[name] = rehearse(base, dirs, [i])
            out = {}
            for name, z in opts.items():
                mid = private_step(m, d + 1, h, z, CHECK)
                end = private_step(m, d + 2, h, mid, CHECK, 1)
                out[name] = {
                    "audit": errors(m, d, h, z, ORACLE).tolist(),
                    "alone": errors(m, d, h, z, EXAM).tolist(),
                    "retained": errors(m, d + 3, h, end, EXAM).tolist(),
                }
            records.append(
                {
                    "episode": e,
                    "h": h,
                    "directions": dirs.tolist(),
                    "gains": gains,
                    "invited": invited,
                    "grades": grades,
                    "scores": out,
                }
            )
    return {
        "seed": seed,
        "parent": m.parent,
        "first": digest(donors["one_voice"]),
        "colleague": digest(c),
        "colleague_before": digest(young),
        "topic": topic.tolist(),
        "rows": records,
    }


def metrics(f):
    out = {}
    for h in (0, 2):
        rows = [r for r in f["rows"] if r["h"] == h]
        for k in rows[0]["scores"]:
            for time in ("alone", "retained"):
                out[f"{h}_{k}_{time}"] = float(
                    np.mean([r["scores"][k][time][0] for r in rows])
                )
        out[f"{h}_align_c"] = float(
            np.mean([(np.asarray(r["directions"])[1] @ f["topic"]) ** 2 for r in rows])
        )
        out[f"{h}_asks"] = float(np.mean([len(r["invited"]) for r in rows]))
    return out


def summarize(rows):
    vals = [metrics(f) for f in rows]
    out = {k: interval([r[k] for r in vals]) for k in vals[0]}
    for h in (0, 2):
        for method in ("two", "select", "pre_two"):
            for name, opts in (
                ("same", ("drop_a", "drop_c")),
                ("single", ("single_a", "single_c")),
                ("pre_single", ("pre_a", "pre_c")),
                ("private", ("private",)),
                ("conventional", ("conventional",)),
                ("post_filter", ("post_filter",)),
            ):
                for t in ("alone", "retained"):
                    base = [min(r[f"{h}_{k}_{t}"] for k in opts) for r in vals]
                    out[f"{h}_{method}_vs_{name}_{t}"] = interval(
                        [
                            (x - r[f"{h}_{method}_{t}"]) / x
                            for r, x in zip(vals, base, strict=True)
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
