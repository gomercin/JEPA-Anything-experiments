"""Sensor timing, removal, component identity and the independent private readout."""

from dataclasses import replace

import torch

from experiments.coupled_oscillators.noise_data import add_noise
from experiments.coupled_oscillators.nonlinear import DuffingSimulator
from experiments.developing_perspectives.musicians import Musician

from experiments.returning_perspectives.reunion import (
    HISTORIES,
    ReturnedB,
    bank,
    messages,
)


def test_two_private_sensors_and_time_alignment():
    seed = 103
    key = 1000000000 + 10000 * seed
    p = bank(seed, "a_lessons", 24, 12, True)
    states = DuffingSimulator(alpha=0.5, substeps=8).trajectories(24, 64, key)
    q = add_noise(states[:, :, :3], 0.09, key + 1)
    v = add_noise(states[:, :, 3:], 0.13, key + 2)
    for i, t in enumerate(p.t.tolist()):
        assert torch.equal(p.q[i], q[i, t - 7 : t + 1])
        assert torch.equal(p.v[i], v[i, t - 7 : t + 1])
        assert torch.equal(p.native[i], v[i, t + 8])
        assert torch.equal(p.displacement[i], (q[i, t + 16] - q[i, t + 8]) / 0.8)
        assert torch.allclose(
            p.velocity[i], torch.trapezoid(v[i, t + 8 : t + 17], dim=0) / 8
        )
        direct = torch.trapezoid(states[i, t + 8 : t + 17, 3:], dim=0) / 8
        assert torch.max(abs(p.truth[i] - direct)) < 0.02


def test_exam_poison_and_return_component_identity():
    a = bank(101, "a_lessons", 24, 12, True)
    meet = bank(101, "reunion", 16, 12, False)
    ex = bank(101, "exam", 12, 12, True)
    models = {k: Musician(a.q, 6, i) for i, k in enumerate(HISTORIES)}
    b = Musician(a.v, 3, 111)
    base, _ = messages(models, b, a, meet, ex)
    poison = replace(
        ex,
        **{
            k: torch.full_like(v, float("nan")) for k, v in vars(ex).items() if k != "t"
        },
    )
    amended, _ = messages(models, b, a, meet, poison)
    for k in base:
        assert torch.equal(amended[k], base[k])
    assert torch.allclose(
        base["trained_residual"] + base["trained_projection"],
        base["trained"] + base["untrained"],
    )
    student = ReturnedB(b)
    native, initial = student(ex.v)
    assert torch.equal(native, b(ex.v))
    assert torch.equal(initial, torch.zeros_like(initial))
    del a, meet, models, b
    assert torch.equal(student(ex.v)[0], native)
