"""Counterexamples to accidental future access, cached partners and basis-sensitive probes."""

import copy

import torch

from experiments.developing_perspectives.encounter import setup
from experiments.developing_perspectives.forecast_lesson import forecast_lesson
from experiments.developing_perspectives.musicians import (
    Musician,
    audition,
    digest,
    track,
)
from experiments.developing_perspectives.second_piece import changes, fit_readout


def test_native_and_displacement_clocks():
    time = torch.arange(65, dtype=torch.float64)
    values = (time**2).repeat(2, 3, 1).transpose(1, 2)
    values[1] += 10000
    noisy = values + 3
    sample = track(noisy, values)
    assert torch.equal(sample.observed[:, :, -1], noisy[:, 7:57])
    assert torch.equal(sample.future, noisy[:, 15:65])
    assert torch.equal(sample.truth, values[:, 15:65])
    xs, ys, truths = changes(sample)
    assert torch.equal(xs[:, :, -1], noisy[:, 11:53])
    assert torch.equal(ys, noisy[:, 23:65] - noisy[:, 15:57])
    assert torch.equal(truths, values[:, 23:65] - values[:, 15:57])
    # Poison every observation after t=24; only the future labels may change.
    poisoned = noisy.clone()
    poisoned[:, 25:] += 1e5
    later = track(poisoned, values)
    assert torch.equal(sample.observed[:, 17], later.observed[:, 17])
    assert not torch.equal(sample.future[:, 17], later.future[:, 17])


def test_native_solo_state_and_forecast_registration():
    setup()
    xs = torch.randn(
        64, 8, 3, generator=torch.Generator().manual_seed(7), dtype=torch.float64
    )
    a, b = Musician(xs, 6, 8), Musician(xs, 3, 9)
    target_hash = digest(b)
    _, restored, geometry = forecast_lesson(b, xs)
    assert geometry["max_target_error"] < 1e-10
    assert not restored.requires_grad
    assert digest(b) == target_hash
    native = audition(a, xs)
    saved = copy.deepcopy(a.state_dict())
    del b, a, restored
    # Fresh instance with only A weights; evaluation of one trajectory in isolation.
    solo = Musician(torch.zeros_like(xs), 6, 10)
    solo.load_state_dict(saved)
    torch.testing.assert_close(
        audition(solo, xs[20:21]), native[20:21], rtol=0, atol=1e-13
    )


def test_equal_readout_survives_change_of_code_coordinates():
    gen = torch.Generator().manual_seed(12)
    z = torch.randn(32, 6, generator=gen, dtype=torch.float64)
    y = torch.randn(32, 3, generator=gen, dtype=torch.float64)
    ex = torch.randn(12, 6, generator=gen, dtype=torch.float64)
    matrix = torch.eye(6, dtype=z.dtype) + 0.1 * torch.randn(
        6, 6, generator=gen, dtype=z.dtype
    )
    torch.testing.assert_close(
        fit_readout(z, y, ex), fit_readout(z @ matrix + 31, y, ex @ matrix + 31)
    )
