"""Chronological source histories and paid lessons for independently born recipients."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from experiments.developing_perspectives.encounter import DEV
from experiments.developing_perspectives.musicians import digest
from experiments.developing_perspectives.second_piece import level_and_trend
from experiments.returning_perspectives.reunion import bank
from experiments.scoped_perspectives.history import HERE as PARENT
from experiments.scoped_perspectives.invitations import SPLIT as OLD
from experiments.scoped_perspectives.invitations import (
    colleague,
    direction,
    scoped,
    transmit,
)
from experiments.scoped_perspectives.scopes import (
    CHECK,
    PAIR,
    private_step,
    rotation,
)
from experiments.seeking_perspectives.audit import load
from experiments.seeking_perspectives.workshop import (
    EXAM,
    fit_step,
    fresh_state,
    models,
    music,
    predict,
)
from experiments.shared_rehearsal_room.room import independent
from experiments.shared_rehearsal_room.tape import partial_offers, practice_record

HERE = Path(__file__).parent
LIMIT = 48


def passage(seed, split, block, days):
    return bank(
        400000 + seed * 1000 + split * 100 + block, "exam", days * 176, 12, True
    )


def features(v):
    a = level_and_trend(v) * torch.tensor([1, 1, 1, 10, 10, 10])
    return torch.cat([torch.ones_like(a[:, :1]), a], 1).numpy()


def stats(t, y):
    err = t - y
    return err.T @ err / len(err)


@dataclass
class Entry:
    source: int
    covariance: np.ndarray
    axis: np.ndarray
    error: float
    grade: float
    personal_gain: float

    @classmethod
    def from_encounter(cls, i, t, y, b, frame):
        # Sound and backing live in the observer's reporting frame.
        axis, gain = direction(t @ frame, y @ frame, b @ frame)
        cov = stats(t @ frame, y @ frame)
        return cls(
            i, cov, axis, float(axis @ cov @ axis), float(np.trace(cov) / 3), gain
        )


@torch.no_grad()
def raw(model, v):
    result = model(v)
    return (result[0] if isinstance(result, tuple) else result).numpy()


@dataclass
class Source:
    frame: np.ndarray
    records: list
    artists: list
    ordinary: object
    mentor_models: list
    mentor_states: list
    tape_v: torch.Tensor
    tape_x: np.ndarray
    tape_targets: np.ndarray
    tape_fit: np.ndarray
    provenance: dict


def history(seed, cache):
    _, returned, *_ = independent(seed, cache)
    early, _, late, _, _, _, ordinary, _ = models(seed, cache)
    specialists, *_ = practice_record(seed, cache)
    c, _, _ = colleague(seed)
    artists = [specialists["one_voice"], c]
    # The first full block reproduces exactly the original first two meetings and take.
    m = music(seed, OLD, 16, cache)
    old = load(
        PARENT
        / "evidence"
        / ("requests-dev" if seed in DEV else "requests-fresh")
        / f"{seed}.json.gz"
    )
    assert [digest(a) for a in artists] == [old["first"], old["colleague"]]
    signals = [partial_offers(seed, a, m, OLD).offers[:, :, 3] for a in artists]
    frame = rotation(819433 + seed, 3)
    records = []
    states = []
    costs = {}
    notes = None
    for h, initial in ((2, returned), (0, fresh_state())):
        factual = initial.copy()
        private = initial.copy()
        costs[h] = []
        trail = []
        for i, sig in enumerate(signals):
            teacher = sig[i, PAIR]
            own = m.personal[i, PAIR, 0]
            before = predict(m, i, h, factual, PAIR)[:, 0]
            trail.append(Entry.from_encounter(i, teacher, own, before, frame))
            factual = private_step(m, i, h, factual, PAIR)
            private = private_step(m, i, h, private, CHECK)
            costs[h].append(
                [
                    float(
                        np.mean(
                            (predict(m, i, h, z, EXAM)[:, 0] - m.clean[i, EXAM, 0]) ** 2
                        )
                    )
                    for z in (factual, private)
                ]
            )
        archived = next(r for r in old["rows"] if r["episode"] == 0 and r["h"] == h)
        axes = np.asarray([frame @ entry.axis for entry in trail])
        assert np.allclose(axes, archived["directions"], rtol=0, atol=1e-12)
        assert np.allclose(
            [e.personal_gain for e in trail], archived["gains"], rtol=0, atol=1e-12
        )
        offers = [sig[2, :16] for sig in signals]
        from functools import partial

        actual = scoped(
            m,
            2,
            h,
            factual,
            axes,
            [0, 1],
            senders=[partial(transmit, o) for o in offers],
        )
        score = np.mean(
            (predict(m, 2, h, actual, EXAM)[:, 0] - m.clean[2, EXAM, 0]) ** 2, axis=0
        )
        assert np.allclose(
            score, archived["scores"]["two"]["alone"][0], rtol=0, atol=1e-13
        )
        private = private_step(m, 2, h, private, CHECK)
        costs[h].append(
            [
                float(np.mean(score)),
                float(
                    np.mean(
                        (predict(m, 2, h, private, EXAM)[:, 0] - m.clean[2, EXAM, 0])
                        ** 2
                    )
                ),
            ]
        )
        records.append(trail)
        states.append(actual[0])
        notes = np.column_stack([o @ u for o, u in zip(offers, axes, strict=True)])
    old_v = passage(seed, OLD, 0, 16).v.reshape(16, 176, 8, 3)[2, :16]
    x = m.features[2, :16]
    coeff = np.linalg.solve(
        x.T @ x + 0.02 * len(x) * np.diag([0, 1, 1, 1, 1, 1, 1]), x.T @ notes
    )
    return Source(
        frame,
        records,
        artists,
        ordinary,
        [late, early],
        states,
        old_v,
        x,
        notes,
        coeff,
        {
            "seed": seed,
            "archived_recipient": old["parent"],
            "artists": [digest(a) for a in artists],
            "start_episode": 0,
            "charged_scores": {str(k): v for k, v in costs.items()},
        },
    )


@dataclass
class Day:
    v: torch.Tensor
    x: np.ndarray
    y: np.ndarray
    truth: np.ndarray
    offers: np.ndarray
    direct: np.ndarray
    ordinary: np.ndarray


@torch.no_grad()
def material(seed, split, days, source, artists=None):
    artists = source.artists if artists is None else artists
    out = []
    for block, start in enumerate(range(0, days, 16)):
        n = min(days - start, 16)
        p = passage(seed, split, block, n)
        x = features(p.v)
        t = np.stack([raw(a, p.v) for a in artists], axis=1)
        direct = np.stack(
            [
                raw(model, p.v) + x @ state
                for model, state in zip(
                    source.mentor_models, source.mentor_states, strict=True
                )
            ],
            axis=1,
        )
        ordinary = source.ordinary(p.v).numpy()
        for d in range(n):
            ix = slice(d * 176, (d + 1) * 176)
            out.append(
                Day(
                    p.v[ix],
                    x[ix],
                    p.native[ix].numpy(),
                    p.native_truth[ix].numpy(),
                    t[ix],
                    direct[ix],
                    ordinary[ix],
                )
            )
    return out


def private(day, b, z):
    return z + fit_step(day.x[CHECK], day.y[CHECK] - b[CHECK] - day.x[CHECK] @ z)


def full(day, b, z, teacher, fee=0):
    n = min(16, (LIMIT - fee) // 3)
    return z + fit_step(day.x[:n], teacher[:n] - b[:n] - day.x[:n] @ z)


def score(day, b, z, rows=EXAM):
    return float(np.mean((b[rows] + day.x[rows] @ z - day.truth[rows]) ** 2))


def need(day, b, z):
    err = b[CHECK] + day.x[CHECK] @ z - day.y[CHECK]
    return err.T @ err / len(err)


def choose(axes, quality, covariance):
    benefit = np.einsum("ni,ij,nj->n", axes, covariance, axes) - quality
    return int(np.argmax(benefit)) if max(benefit) > 0 else -1


def take(
    day,
    b,
    z,
    axes,
    ids,
    fee,
    *,
    tape=None,
    function=None,
    shared_inputs=None,
    performer=None,
):
    """Debit metadata, requests and answers before allocating mature private labels."""
    k = len(ids)
    if k == 0:
        n = (LIMIT - fee) // 3
        return z + fit_step(
            day.x[16 : 16 + n],
            day.y[16 : 16 + n] - b[16 : 16 + n] - day.x[16 : 16 + n] @ z,
        )
    u = axes[ids]
    header = 0 if tape is not None or function is not None else 3 * k
    n = min(16, (LIMIT - fee - header) // k) if function is None else 16
    if n <= 0:
        raise ValueError("Insufficient budget for a lesson")
    x = day.x[:n]
    prior = b[:n] + x @ z
    if tape is not None:
        x, old_b = shared_inputs
        x = x[:n]
        prior = old_b[:n] + x @ z
        answers = tape[:n, ids]
    elif function is not None:
        answers = x @ function[:, ids]
    else:
        answers = np.column_stack(
            [
                (day.offers[:n, i] if performer is None else performer[:n]) @ axis
                for i, axis in zip(ids, u, strict=True)
            ]
        )
    weights = fit_step(x, answers - prior @ u.T)
    child = z + weights @ np.linalg.solve(u @ u.T + 0.08 * np.eye(k), u)
    left = LIMIT - fee - header - (0 if function is not None else k * n)
    _, _, v = np.linalg.svd(u, full_matrices=True)
    complement = v[k:]
    # A single direction can leave two useful independent private exercises.
    for j, axis in enumerate(complement):
        count = min(16, (left + len(complement) - 1 - j) // len(complement))
        if count:
            ix = slice(16, 16 + count)
            child += np.outer(
                fit_step(day.x[ix], (day.y[ix] - b[ix] - day.x[ix] @ z) @ axis), axis
            )
    return child


def newborn(seed, index):
    # Independent initialization, private sensor history and practice objective per person.
    return colleague(250000 + seed * 64 + index)
