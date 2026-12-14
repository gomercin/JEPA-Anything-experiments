"""Successive musicians inherit, check and pass on observations from their own duets."""

import argparse
import copy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from experiments.developing_perspectives.encounter import DEV, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE
from experiments.developing_perspectives.musicians import (
    batches,
    digest,
    examples,
    record,
)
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
    stats,
    take,
)

SPLIT = 300002
LENGTH = 12
CHANGE = 6
POLICIES = (
    "relay",
    "relay_clear",
    "shelf",
    "shelf_clear",
    "pooled",
    "shelf_expire",
    "frozen",
    "cold_relay",
    "cold_shelf",
    "anchors",
    "exact_paid",
    "literal",
    "voluntary",
    "no_record",
    "private",
    "conventional",
)


@dataclass
class Card:
    source: int
    axis: np.ndarray
    error: float
    date: int
    author: int
    covariance: np.ndarray


def develop_again(seed, c):
    new = copy.deepcopy(c).requires_grad_(True)
    _, native = record(83000 + seed, "b", 32)
    x, y = examples(native)
    with torch.no_grad():
        err = new(x) - y
        axis = torch.linalg.eigh(err.T @ err).eigenvectors[:, -1]
    opt = torch.optim.Adam(new.parameters(), lr=0.003)
    for ids in batches(len(y), 160, (83000 + seed) * 10000 + 912):
        opt.zero_grad(set_to_none=True)
        loss = (((new(x[ids]) - y[ids]) @ axis) ** 2).mean()
        loss.backward()
        opt.step()
    return new.requires_grad_(False), axis.numpy()


def translate(cards, bridge):
    return {
        i: replace(
            c, axis=bridge.T @ c.axis, covariance=bridge.T @ c.covariance @ bridge
        )
        for i, c in cards.items()
    }


def register(a, b):
    # The only observations needed by this fitted translator are paired, local
    # readings of common music. No teacher competency enters the fit.
    u, _, v = np.linalg.svd(a.T @ b)
    return u @ v


def exemplars(cards, a, b):
    # A sign-free direction can be indicated by a mutually observed event.
    # Each custodian sees only its local readings indexed by the shared order.
    left = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    right = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    indices = {}
    out = {}
    for k, c in cards.items():
        j = int(np.argmax(np.abs(left @ c.axis)))
        indices[k] = j
        u = right[j].copy()
        out[k] = replace(c, axis=u, covariance=c.error * np.outer(u, u))
    return out, indices


def advise(cards, frame, cov):
    axes = np.zeros((2, 3))
    if not cards:
        return [], axes
    keys = sorted(cards)
    for i in keys:
        axes[i] = frame @ cards[i].axis
    local = choose(axes[keys], np.asarray([cards[i].error for i in keys]), cov)
    return ([] if local < 0 else [keys[local]]), axes


def live(
    rule,
    world,
    film,
    drift,
    players,
    frames,
    anchors,
    source,
    meet,
    duet,
    coin,
    audit_frames=False,
):
    table = rule in (
        "shelf",
        "shelf_clear",
        "pooled",
        "shelf_expire",
        "cold_shelf",
        "frozen",
    )
    clear = rule in ("relay_clear", "shelf_clear")
    root = {
        r.source: Card(r.source, r.axis, r.error, -1, -1, r.covariance)
        for r in source.records[0]
    }
    cards = {} if rule.startswith("cold") else root.copy()
    store_frame = source.frame
    rows = []
    for i, (base, stage) in enumerate(players):
        d0, d1, d2, d3 = (drift if world == "changed" and i >= CHANGE else film)[
            i * 4 : i * 4 + 4
        ]
        b0, b1, b2, b3 = base
        frame = frames[i]
        z = np.zeros((7, 3))
        route = bool(meet[i] or clear)
        uses = rule not in ("private", "conventional", "no_record")
        available = cards.copy() if route and uses else {}
        if rule == "shelf_expire":
            available = {k: c for k, c in available.items() if i - c.date <= 4}
        bridge = store_frame.T @ frame
        # A local handoff can use three naturally consecutive common backing events.
        # Both sets of 3x3 readings debit this opening slot. The prior writer can
        # have gone: the immediate outgoing custodian plays the anchor, not the writer.
        extra = 0
        if available and rule in ("anchors", "exact_paid"):
            extra = 18
            if rule == "anchors":
                a, b = anchors[i]
                bridge = register(a @ store_frame, b @ frame)
        if available and rule == "literal_paid":
            extra = 18
        if rule in ("literal", "literal_paid"):
            bridge = np.eye(3)
        incoming = translate(available, bridge)
        fee = 6 * len(incoming) + extra
        cue_indices = {}
        if rule.startswith("cue") and available:
            a, b = anchors[i]
            cued, cue_indices = exemplars(available, a @ store_frame, b @ frame)
            fee = 4 * len(available)
            if "cached" not in rule:
                fee += 9 + 3 * len(set(cue_indices.values()))
            if rule.endswith("literal"):
                incoming = translate(available, np.eye(3))
            elif not rule.endswith("ideal"):
                incoming = cued
        ids, axes = advise(incoming, frame, need(d0, b0, z))
        first = take(d0, b0, z, axes, ids, fee)
        alignment = {}
        if audit_frames and rule in ("cue", "cue_cached", "anchors") and incoming:
            original_frame = translate(available, store_frame.T @ frame)
            literal_frame = translate(available, np.eye(3))
            scores = []
            for counter in (original_frame, literal_frame):
                other = axes.copy()
                for k, card in counter.items():
                    other[k] = frame @ card.axis
                alternative = take(d0, b0, z, other, ids, fee)
                scores.append(
                    [score(d0, b0, alternative), score(d0, b0, alternative, ORACLE)]
                )
            alignment = {
                "chosen": ids,
                "exact": scores[0],
                "literal": scores[1],
                "squared_overlap": {
                    k: float((c.axis @ original_frame[k].axis) ** 2)
                    for k, c in incoming.items()
                },
            }
        if rule == "conventional":
            first = full(d0, b0, z, d0.ordinary)
        if rule == "private":
            first = private(d0, b0, z)
        # Compare with the last historical message under the same expenditure.
        # Domain registration here is supplied to the evaluator; forks are never feedback.
        original = translate({k: root[k] for k in available}, source.frame.T @ frame)
        old_ids, old_axes = advise(original, frame, need(d0, b0, z))
        old = take(d0, b0, z, old_axes, old_ids, fee)
        none = take(d0, b0, z, np.zeros((2, 3)), [], fee)
        # Outside the learner, replace just C's latest scope by what the same
        # previous writer would have observed had C continued playing as before.
        # Both forks invite C and spend the actual reading and integration fees.
        probe = None
        if rule in ("shelf", "relay") and 1 in incoming and incoming[1].date >= CHANGE:
            date = incoming[1].date
            stable_duet = film[4 * date + 1]
            ix = slice(16, 23)
            witness = frames[date]
            cv = stats(stable_duet.offers[ix, 1] @ witness, stable_duet.y[ix] @ witness)
            alternative = axes.copy()
            alternative[1] = witness @ np.linalg.eigh(cv)[1][:, 0]
            current = take(d0, b0, z, axes, [1], fee)
            stale = take(d0, b0, z, alternative, [1], fee)
            probe = [
                score(d0, b0, current),
                score(d0, b0, stale),
                score(d0, b0, current, ORACLE),
                score(d0, b0, stale, ORACLE),
            ]
        source_id = int(duet[i])
        joined = source_id >= 0 and rule not in ("private", "conventional")
        if joined and rule == "voluntary":
            imagined = need(d1, b1, first)
            if source_id in incoming:
                card = incoming[source_id]
                u = frame @ card.axis
                joined = bool(u @ imagined @ u > card.error or coin[i] < 0.15)
            else:
                joined = bool(coin[i] < 0.15)
        writing = joined and uses and rule != "frozen"
        # A stable shelf retains its other entry across missed access. Local players
        # can retain only the cards that actually arrived. No invisible ancestor copy.
        if not table:
            cards = incoming.copy()
            store_frame = frame
        if joined:
            write_cost = (9 if rule == "pooled" else 6) if writing else 0
            n = (48 - write_cost) // 6
            idx = slice(16, 16 + n)
            old_forecast = b1[idx] + d1.x[idx] @ first
            t = d1.offers[idx, source_id]
            y = d1.y[idx]
            entry = Entry.from_encounter(source_id, t, y, old_forecast, frame)
            labels = y.copy()
            if entry.personal_gain > 0:
                u = frame @ entry.axis
                labels += np.outer((t - y) @ u, u)
            second = first + fit_step(d1.x[idx], labels - old_forecast)
            remaining = (48 - write_cost - 6 * n) // 3
            if remaining:
                ix = slice(16 + n, 16 + n + remaining)
                second += fit_step(d1.x[ix], d1.y[ix] - b1[ix] - d1.x[ix] @ second)
            if writing:
                obs = Card(source_id, entry.axis, entry.error, i, i, entry.covariance)
                converted = translate({source_id: obs}, frame.T @ store_frame)[
                    source_id
                ]
                if rule == "pooled" and source_id in cards:
                    cv = 0.5 * (cards[source_id].covariance + converted.covariance)
                    val, eig = np.linalg.eigh(cv)
                    converted = replace(
                        converted, axis=eig[:, 0], error=float(val[0]), covariance=cv
                    )
                cards[source_id] = converted
        else:
            write_cost = 0
            second = (
                full(d1, b1, first, d1.ordinary)
                if rule == "conventional"
                else private(d1, b1, first)
            )
        third = (
            full(d2, b2, second, d2.ordinary)
            if rule == "conventional"
            else private(d2, b2, second)
        )
        rows.append(
            {
                "i": i,
                "stage": stage,
                "link": route,
                "incoming": {
                    str(k): [v.author, v.date, v.error] for k, v in incoming.items()
                },
                "asks": ids,
                "duty": source_id,
                "joined": bool(joined),
                "wrote": bool(writing),
                "read_fee": fee,
                "write_fee": write_cost,
                **({"cue_indices": cue_indices} if rule.startswith("cue") else {}),
                **(
                    {"frame_fork": alignment}
                    if audit_frames and rule in ("cue", "cue_cached", "anchors")
                    else {}
                ),
                "old_asks": old_ids,
                "changed_teacher_probe": probe,
                "old_fork": [score(d0, b0, old), score(d0, b0, old, ORACLE)],
                "ignore_fork": [score(d0, b0, none), score(d0, b0, none, ORACLE)],
                "first_audit": score(d0, b0, first, ORACLE),
                "scores": [
                    score(d0, b0, first),
                    score(d1, b1, second),
                    score(d2, b2, third),
                    score(d3, b3, third),
                ],
            }
        )
    return rows


def run(seed, cache, *, split=SPLIT, first_person=16, policies=POLICIES, lottery=0):
    src = history(seed, cache)
    new, new_axis = develop_again(seed, src.artists[1])
    film = material(seed, split, LENGTH * 4, src)
    drift = []
    for d in film:
        v = d.offers.copy()
        v[:, 1] = raw(new, d.v)
        drift.append(replace(d, offers=v))
    rng = np.random.default_rng(814051 + seed + lottery)
    meet = rng.random(LENGTH) > 0.18
    duet = rng.choice([-1, 0, 1], LENGTH, p=[0.25, 0.375, 0.375])
    coin = rng.random(LENGTH)
    frames = []
    players = []
    anchors = []
    hashes = []
    for i in range(LENGTH):
        f = rotation(921857 + seed * 32 + i + lottery, 3)
        frames.append(f)
        mature, _, young = newborn(seed, first_person + i)
        stage = ("young", "practiced")[i % 2]
        model = young if stage == "young" else mature
        hashes.append(digest(model))
        part = film[i * 4 : i * 4 + 4]
        players.append(([raw(model, d.v) for d in part], stage))
        # Physics creates a second independent noisy microphone on the same sounds.
        anchors.append(
            (part[0].truth[16:19] + rng.normal(0, 0.13, (3, 3)), part[0].y[16:19])
        )
    paths = {
        world: {
            k: live(
                k,
                world,
                film,
                drift,
                players,
                frames,
                anchors,
                src,
                meet,
                duet,
                coin,
                audit_frames=split == 300003,
            )
            for k in policies
        }
        for world in ("stable", "changed")
    }
    return {
        "seed": seed,
        "root": src.provenance,
        "participants": hashes,
        "next_teacher": digest(new),
        "new_topic": new_axis.tolist(),
        "paths": paths,
    }


def metrics(f):
    out = {}
    for world, paths in f["paths"].items():
        for k, rows in paths.items():
            for slice_name, part in (("all", rows), ("later", rows[CHANGE:])):
                out[f"{world}_{k}_{slice_name}_opening"] = float(
                    np.mean([r["scores"][0] for r in part])
                )
                out[f"{world}_{k}_{slice_name}_life"] = float(
                    np.mean([r["scores"] for r in part])
                )
    return out


def summary(rows):
    vals = [metrics(f) for f in rows]
    out = {k: interval([f[k] for f in vals]) for k in vals[0]}
    for world in ("stable", "changed"):
        for policy, base in (
            ("relay", "frozen"),
            ("shelf", "frozen"),
            ("shelf", "relay"),
            ("pooled", "shelf"),
            ("shelf_expire", "shelf"),
            ("cold_relay", "no_record"),
            ("anchors", "literal"),
            ("anchors", "exact_paid"),
            ("relay", "private"),
            ("voluntary", "relay"),
        ):
            for t in ("opening", "life"):
                ref = f"{world}_{base}_later_{t}"
                key = f"{world}_{policy}_later_{t}"
                out[key + "_vs_" + base] = interval(
                    [(f[ref] - f[key]) / f[ref] for f in vals]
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
