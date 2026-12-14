"""Reunite matched velocity learners with four developmental histories of A."""

import argparse
import copy
import gzip
import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch
from torch import nn

from experiments.coupled_oscillators.noise_data import add_noise
from experiments.coupled_oscillators.nonlinear import DuffingSimulator
from experiments.developing_perspectives.encounter import DEV, run_seed, save_json, setup
from experiments.developing_perspectives.forecast_lesson import RESERVE, restore
from experiments.developing_perspectives.musicians import (
    batches, digest, examples, generator, record, teach, whiten,
)
from experiments.developing_perspectives.second_piece import fit_readout, level_and_trend
from experiments.developing_perspectives.summary import comparison

HERE = Path(__file__).parent
ANCESTOR = HERE.parent / "developing_perspectives" / "evidence"
HISTORIES = ("trained", "untrained", "solo", "ordinary")
ROLES = ("a_lessons", "reunion", "b_solo", "b_lessons", "exam")
COUNTS = (0, 12, 24, 96)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


@dataclass
class Passage:
    q: torch.Tensor
    v: torch.Tensor
    displacement: torch.Tensor
    velocity: torch.Tensor
    native: torch.Tensor
    truth: torch.Tensor
    native_truth: torch.Tensor
    t: torch.Tensor


def bank(seed, role, count, center, single):
    # Disjoint from every original RNG bank, including the +4000 A continuation.
    key = 1000000000 + 10000 * seed + 100 * ROLES.index(role)
    physics = DuffingSimulator(alpha=0.5, substeps=8)
    states = physics.trajectories(count, 64, key)
    q, v = states[..., :3], states[..., 3:]
    observed_q, observed_v = add_noise(q, 0.09, key + 1), add_noise(v, 0.13, key + 2)
    if single:
        t = torch.randint(7, 65 - center - 4, (count, 1), generator=generator(key + 3))
    else:
        t = torch.arange(7, 65 - center - 4).expand(count, -1)
    track = torch.arange(count)[:, None].expand_as(t).reshape(-1)
    t = t.flatten()
    past = t[:, None] + torch.arange(-7, 1)
    start, end = t + center - 4, t + center + 4
    # Waiting for the two positions or integrating nine velocities gives the
    # same average speed up to the trapezoidal quadrature error.
    ix = start[:, None] + torch.arange(9)
    weights = torch.tensor([0.5, 1, 1, 1, 1, 1, 1, 1, 0.5], dtype=v.dtype) / 8
    return Passage(
        observed_q[track[:, None], past], observed_v[track[:, None], past],
        (observed_q[track, end] - observed_q[track, start]) / (8 * physics.dt),
        (observed_v[track[:, None], ix] * weights[:, None]).sum(1),
        observed_v[track, t + 8], (q[track, end] - q[track, start]) / (8 * physics.dt),
        v[track, t + 8], t,
    )


def recover(seed, cache):
    directory = cache / str(seed)
    original = "development/paired.json.gz" if seed in DEV else "lesson/parents.json.gz"
    archived = next(row for row in read(ANCESTOR / original) if row["seed"] == seed)
    if not directory.exists():
        replay = run_seed(seed, cache)
        assert {k: v for k, v in replay.items() if k != "seconds"} == {
            k: v for k, v in archived.items() if k != "seconds"
        }
    hashes = archived["state_sha256"]
    b = restore(directory, "b_after", 3, hashes).requires_grad_(False)
    later, _ = record(seed + 4000, "a", 32)
    xp, yp = examples(later)
    updates = batches(len(yp), 160, 10000 * seed + 970)
    models = {}
    for arm in HISTORIES:
        model = restore(directory, arm, 6, hashes)
        if arm == "trained":
            models["before_solo"] = copy.deepcopy(model).requires_grad_(False)
        teach(model, xp, yp, updates)
        models[arm] = model.requires_grad_(False)
    return b, models, hashes


def linear(x, y, test, penalty):
    # Per-sample L2 regularization and an unpenalized intercept. All features
    # in a fit have fixed physical or whitened units, no exam normalization.
    center, offset = x.mean(0), y.mean(0)
    design = x - center
    gram = design.T @ design + len(x) * penalty * torch.eye(x.shape[-1], dtype=x.dtype)
    return (test - center) @ torch.linalg.solve(gram, design.T @ (y - offset)) + offset


@torch.no_grad()
def messages(models, b, lessons, rehearsal, exam):
    both_q = torch.cat([rehearsal.q, exam.q])
    joint = {}
    for arm, model in models.items():
        joint[arm] = fit_readout(model.encode(lessons.q), lessons.displacement, model.encode(both_q))
    joint["position_teacher"] = fit_readout(
        level_and_trend(lessons.q), lessons.displacement, level_and_trend(both_q)
    )
    joint["raw_position"] = both_q[:, -1]
    both_v = torch.cat([rehearsal.v, exam.v])
    joint["echo"] = b(both_v)
    n = len(rehearsal.v)
    joint["echo_calibrated"] = linear(joint["echo"][:n], joint["trained"][:n], joint["echo"], 1e-6)
    train = {arm: values[:n] for arm, values in joint.items()}
    train["shuffled"] = train["trained"].reshape(16, -1, 3).roll(1, 0).reshape(-1, 3)
    train["own_labels"] = rehearsal.velocity
    return train, {arm: values[n:] for arm, values in joint.items()}


class ReturnedB(nn.Module):
    """The original native path and three trainable return coordinates on its shared trunk."""

    def __init__(self, b):
        super().__init__()
        self.b = copy.deepcopy(b).requires_grad_(True)
        self.return_head = nn.Linear(32, 3, dtype=torch.float64)
        nn.init.zeros_(self.return_head.weight)
        nn.init.zeros_(self.return_head.bias)

    def forward(self, history):
        m = self.b
        x = ((m.basis @ history).flatten(-2) - m.center) / m.scale
        hidden = m.encoder[:2](x)
        return m.readout(m.encoder[2](hidden)), self.return_head(hidden)


def rehearse(student, tracks, indices, target):
    optim = torch.optim.Adam(student.parameters(), lr=0.003)
    lesson = None if target is None else whiten(target)
    for ix in indices:
        native, code = student(tracks.v[ix])
        loss = (native - tracks.native[ix]).square().mean()
        if lesson is not None:
            loss = loss + 0.35 * (code - lesson[ix]).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()


@torch.no_grad()
def audition(student, b, lessons, exam):
    sx = torch.cat(student(lessons.v), -1)
    native, code = student(exam.v)
    ex = torch.cat([native, code], -1)
    return learn_curve(sx, ex, b, lessons, exam), native


def learn_curve(sx, ex, b, lessons, exam):
    # Begin every solo learner at exactly the same old eight-beat forecast.
    base, start = b(lessons.v), b(exam.v)
    predictions = {"0": start}
    for n in COUNTS[1:]:
        predictions[str(n)] = start + linear(sx[:n], lessons.velocity[:n] - base[:n], ex, 0.01)
    return predictions


def errors(pred, truth):
    return (pred - truth).square().mean(-1).detach().tolist()


def seed_result(seed, cache, center):
    b, models, hashes = recover(seed, cache)
    a = bank(seed, "a_lessons", 24, center, True)
    meet = bank(seed, "reunion", 16, center, False)
    solo = bank(seed, "b_solo", 32, center, False)
    lessons = bank(seed, "b_lessons", 96, center, True)
    exam = bank(seed, "exam", 128, center, True)
    targets, held = messages(models, b, a, meet, exam)
    result = {
        "seed": seed, "parent_hashes": hashes, "later_a_hashes": {k: digest(v) for k,v in models.items()},
        "b_start": digest(b), "message_mse": {k: errors(v, exam.truth) for k,v in held.items()},
        "exam_origins": exam.t.tolist(), "lesson_origins": lessons.t.tolist(),
        "native_before": errors(b(exam.v), exam.native_truth), "arms": {},
    }
    # Labels and position histories are never arguments to the musician at audition.
    frozen = {}
    for arm, target in {**targets, "no_exchange": None}.items():
        student = ReturnedB(b)
        rehearse(student, meet, batches(len(meet.t), 80, 10000 * seed + 980), target)
        result["arms"][arm] = {}
        for step in (0, 160):
            if step:
                rehearse(student, solo, batches(len(solo.t), step, 10000 * seed + 981), None)
            curves, native = audition(student, b, lessons, exam)
            result["arms"][arm][str(step)] = {
                "curve": {k: errors(v, exam.truth) for k, v in curves.items()},
                "native": errors(native, exam.native_truth), "state": digest(student),
            }
        frozen[arm] = curves["24"]
    with torch.no_grad():
        ordinary = learn_curve(level_and_trend(lessons.v), level_and_trend(exam.v), b, lessons, exam)
        result["velocity_delay"] = {k: errors(v, exam.truth) for k,v in ordinary.items()}
        # Equivalent regularization after converting trend from per sample to per unit time.
        scale = torch.tensor([1,1,1,10,10,10])
        trend = learn_curve(level_and_trend(lessons.v)*scale, level_and_trend(exam.v)*scale, b, lessons, exam)
        result["velocity_trend"] = {k: errors(v, exam.truth) for k,v in trend.items()}
        result["witness_data"] = {
            "old_b": held["echo"].tolist(), "target": exam.truth.tolist(),
            "a": {k:v.tolist() for k,v in held.items()}, "b": {k:v.tolist() for k,v in frozen.items()},
        }
    return result


def summarize(rows):
    out = {"seeds": [r["seed"] for r in rows], "messages": {}, "checkpoints": {}}
    for name in rows[0]["message_mse"]:
        out["messages"][name] = mean(mean(r["message_mse"][name]) for r in rows)
    for step in ("0", "160"):
        out["checkpoints"][step] = {}
        for metric in ("native", *map(str, COUNTS)):
            panel = {}
            for arm in rows[0]["arms"]:
                cells = [r["arms"][arm][step] for r in rows]
                panel[arm] = [mean(c["native"] if metric=="native" else c["curve"][metric]) for c in cells]
            if metric != "native":
                for ctrl in ("velocity_delay","velocity_trend"):
                    panel[ctrl] = [mean(r[ctrl][metric]) for r in rows]
            else:
                panel["before"] = [mean(r["native_before"]) for r in rows]
            out["checkpoints"][step][metric] = {
                "mse": {arm:mean(x) for arm,x in panel.items()},
                "trained_vs": {arm:comparison(panel["trained"], x) for arm,x in panel.items() if arm!="trained"},
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("development", "reunion"))
    parser.add_argument("center", type=int)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=False)
    setup()
    started = time.monotonic()
    rows = []
    for seed in DEV if args.panel=="development" else RESERVE:
        rows.append(seed_result(seed, args.cache, args.center))
        print(seed, flush=True)
    save_json(args.output / "paired.json.gz", rows)
    save_json(args.output / "summary.json", summarize(rows))
    save_json(args.output / "environment.json", {"seconds":time.monotonic()-started,"python":sys.version,"torch":str(torch.__version__),"platform":platform.platform(),"center":args.center})

if __name__ == "__main__":
    main()
