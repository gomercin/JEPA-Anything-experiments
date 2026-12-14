"""One rehearsal slot, two independently audible velocity questions, four possible teachers."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from experiments.developing_perspectives.forecast_lesson import restore
from experiments.developing_perspectives.musicians import (
    digest,
    examples,
    record,
    ridge,
)
from experiments.developing_perspectives.second_piece import (
    fit_readout,
    level_and_trend,
)
from experiments.returning_perspectives.reunion import HERE as RETURN
from experiments.returning_perspectives.reunion import (
    ReturnedB,
    bank,
    read,
    recover,
    seed_result,
)

ARMS = (
    "keep",
    "self_beat",
    "self_phrase",
    "clarinet",
    "position_rule",
    "peer",
    "velocity_rule",
    "replay_beat",
    "replay_phrase",
    "replay_both",
)
FOCUS = (None, 0, 1, 1, 1, 0, 0, 0, 1, None)
TEACHER = np.array([3, 4, 5, 6])
PRIVATE = np.array([0, 1, 2, 7, 8, 9])
WEIGHTS = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
N = 176
# Within each opportunity, one track per origin. Audition tracks and soundcheck
# tracks are independent of every practice track and each other.
PRACTICE = slice(0, 16)
CHECK = slice(16, 32)
EXAM = slice(32, 80)
ORACLE = slice(80, 176)
CACHE = Path("/private/tmp/return-154-parents")


@lru_cache(maxsize=1)
@torch.enable_grad()
def models(seed, cache):
    b, experts, hashes = recover(seed, cache)
    early = restore(cache / str(seed), "b_before", 3, hashes).requires_grad_(False)
    returned = ReturnedB(b)
    file = cache / str(seed) / "return-12" / "trained.pt"
    archive = "controls-development" if seed in (101, 102, 103, 104) else "reunion"
    parent = next(
        r
        for r in read(RETURN / "evidence" / archive / "paired.json.gz")
        if r["seed"] == seed
    )
    if not file.exists():
        seed_result(seed, cache, 12)
    returned.load_state_dict(torch.load(file, weights_only=True))
    assert digest(returned) == parent["arms"]["trained"]["160"]["state"]
    # Independent velocity colleague, using exactly the established childhood budget.
    from experiments.returning_perspectives.other_drummer import other

    peer = other(seed)
    xb, yb = examples(record(seed + 20000, "b", 32)[1])
    v_rule = ridge(xb, yb)
    a = bank(seed, "a_lessons", 24, 12, True)
    return (
        early,
        b,
        returned.requires_grad_(False),
        experts["trained"],
        a,
        peer,
        v_rule,
        parent,
    )


@dataclass
class Music:
    features: np.ndarray
    bases: np.ndarray
    personal: np.ndarray
    clean: np.ndarray
    offers: np.ndarray
    parent: str


@torch.no_grad()
def music(seed, split, rounds, cache, size=N):
    early, b, returned, clarinet, a, peer, v_rule, parent = models(seed, cache)
    # Chunk keys differ by seed, split and chunk. Keep each trajectory's eight
    # observations, its true label and both noisy future labels on the same row.
    chunks = []
    for block in range((rounds + 15) // 16):
        count = min(16, rounds - 16 * block) * size
        key = 400000 + seed * 1000 + split * 100 + block
        p = bank(key, "exam", count, 12, True)
        x = level_and_trend(p.v) * torch.tensor([1, 1, 1, 10, 10, 10])
        x = torch.cat([torch.ones_like(x[:, :1]), x], 1)
        original = b(p.v)
        native, late = returned(p.v)
        zero = torch.zeros_like(original)
        bases = torch.stack(
            [
                torch.stack([early(p.v), zero], 1),
                torch.stack([original, zero], 1),
                torch.stack([native, late], 1),
            ],
            1,
        )
        offer_a = fit_readout(
            clarinet.encode(a.q), a.displacement, clarinet.encode(p.q)
        )
        offer_p = fit_readout(
            level_and_trend(a.q), a.displacement, level_and_trend(p.q)
        )
        offers = torch.stack(
            [
                offer_a,
                offer_p,
                peer["untrained"](p.v),
                peer["trained"](p.v),
                v_rule(p.v),
            ],
            1,
        )
        pieces = [
            x,
            bases,
            torch.stack([p.native, p.velocity], 1),
            torch.stack([p.native_truth, p.truth], 1),
            offers,
        ]
        chunks.append([v.numpy().reshape(-1, size, *v.shape[1:]) for v in pieces])
    return Music(
        *(np.concatenate(c) for c in zip(*chunks, strict=True)),
        parent["arms"]["trained"]["160"]["state"],
    )


def predict(m, day, history, weights, rows):
    return m.bases[day, rows, history] + np.einsum(
        "nk,hkj->nhj", m.features[day, rows], weights
    )


def losses(out, labels):
    return np.mean((out - labels) ** 2, axis=(0, 2))


def fit_step(x, residual):
    # A stable online ridge correction anchored to the current B readout.
    return np.linalg.solve(x.T @ x + len(x) * 0.20 * np.eye(x.shape[1]), x.T @ residual)


def lesson(m, day, history, state, arm, mature, deadline, all_labels=False):
    if arm == 0:
        return state.copy(), None, 0
    if arm >= 7:
        updated = state.copy()
        jobs = (
            [(FOCUS[arm], CHECK)]
            if arm < 9
            else [(0, slice(16, 24)), (1, slice(24, 32))]
        )
        for head, rows in jobs:
            x = m.features[day, rows]
            base = predict(m, day, history, state, rows)[:, head]
            updated[head] += fit_step(x, m.personal[day, rows, head] - base)
        return updated, None, 16
    focus = FOCUS[arm]
    if arm <= 2:
        n = (
            16
            if all_labels
            else min(16, max(0, deadline - (8 if focus == 0 else 16) + 1))
        )
        labels = m.personal[day, :n, focus]
    else:
        n = 16
        idx = {3: 0, 4: 1, 5: 2 if not mature else 3, 6: 4}[arm]
        labels = m.offers[day, :n, idx]
    updated = state.copy()
    if n:
        x = m.features[day, :n]
        out = predict(m, day, history, state, slice(0, n))[:, focus]
        updated[focus] += fit_step(x, labels - out)
    quality = (
        None if arm <= 2 else float(np.mean((labels - m.personal[day, :n, focus]) ** 2))
    )
    return updated, quality, n


def fresh_state():
    return np.zeros((2, 7, 3))


def soundcheck(m, day, history, state):
    return losses(predict(m, day, history, state, CHECK), m.personal[day, CHECK])


def perform(m, day, history, state, rows=EXAM):
    out = predict(m, day, history, state, rows)
    return losses(out, m.personal[day, rows]), losses(out, m.clean[day, rows])


def schedule(seed, rounds, split, full=False):
    rng = np.random.default_rng(9000000 + seed * 100 + split)
    schedule = []
    for day in range(rounds):
        task = int(rng.choice(3, p=[0.25, 0.5, 0.25]))
        deadline = int(rng.choice([17, 23]))
        avail = np.ones(len(ARMS), dtype=bool)
        if not full:
            avail[TEACHER] = rng.random(4) < 0.70
        schedule.append((task, deadline, avail))
    return schedule
