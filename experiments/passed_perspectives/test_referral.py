from dataclasses import replace

import numpy as np
import torch

from experiments.scoped_perspectives.scopes import rotation

from . import community
from .audit import lasting
from .rehearsal import Day, Entry, choose, take


def test_registration_uses_only_paired_observations_and_handles_reflection():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(8, 3))
    f = np.diag([1, 1, -1]) @ rotation(3, 3)
    np.testing.assert_allclose(community.register(a, a @ f), f, atol=1e-12)


def test_scoped_lesson_ignores_other_teacher_and_auditor():
    rng = np.random.default_rng(47)
    b = rng.normal(size=(176, 3))
    z = np.zeros((7, 3))
    d = Day(
        torch.zeros(176, 8, 3),
        rng.normal(size=(176, 7)),
        rng.normal(size=(176, 3)),
        rng.normal(size=(176, 3)),
        rng.normal(size=(176, 2, 3)),
        b,
        b,
    )
    axes = np.eye(3)[:2]
    first = take(d, b, z, axes, [0], 5)
    alt = d.offers.copy()
    alt[:, 1] = np.nan
    alt[:, 0, 1:] += 400
    np.testing.assert_array_equal(
        take(replace(d, truth=np.full_like(b, np.nan), offers=alt), b, z, axes, [0], 5),
        first,
    )
    assert not np.array_equal(take(d, b, z, axes, [0], 11), first)


def test_scope_can_outlive_its_finders_own_need():
    rng = np.random.default_rng(9)
    own = rng.normal(size=(10, 3))
    t = own + rng.normal(size=(10, 3)) * [0.2, 1, 1]
    obs = Entry.from_encounter(0, t, own, own, np.eye(3))
    assert obs.personal_gain < 0
    assert choose(obs.axis[None, :], np.array([obs.error]), np.eye(3)) == 0
    assert choose(obs.axis[None, :], np.array([obs.error]), np.zeros((3, 3))) == -1


def test_payback_can_reverse():
    assert lasting([1, -2, 3, 2]) == 3
    assert lasting([1, -2, 0]) is None


def test_shared_note_index_survives_two_different_reporting_frames():
    basis = np.eye(3)
    a = rotation(192, 3)
    b = rotation(318, 3)
    card = community.Card(0, -a[2], 0.01, 1, 1, np.eye(3))
    decoded, sent = community.exemplars({0: card}, basis @ a, basis @ b)
    assert sent == {0: 2}
    np.testing.assert_allclose(decoded[0].axis, b[2], atol=1e-12)
