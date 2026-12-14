from functools import partial

import numpy as np

from experiments.scoped_perspectives.composition import visit
from experiments.scoped_perspectives.invitations import scoped, transmit
from experiments.scoped_perspectives.scopes import masks, rotation
from experiments.seeking_perspectives.workshop import Music, fresh_state


def field():
    g = np.random.default_rng(413)
    return Music(
        g.normal(size=(8, 176, 7)),
        g.normal(size=(8, 176, 3, 2, 3)),
        g.normal(size=(8, 176, 2, 3)),
        g.normal(size=(8, 176, 2, 3)),
        g.normal(size=(8, 176, 5, 3)),
        "demo",
    )


def test_direction_discovery_respects_change_of_reporting_frame():
    g = np.random.default_rng(7404)
    y = g.normal(size=(32, 3))
    b = y + 0.3 * g.normal(size=y.shape)
    t = y + g.normal(size=y.shape) * np.array([0.04, 0.5, 0.75])
    q = rotation(783, 3)
    direct = masks(b, t, y)
    mixed = masks(b @ q, t @ q, y @ q)
    for name in ("relative", "accuracy", "conditional_accuracy", "ridge_blend"):
        assert np.allclose(direct[name], q @ mixed[name] @ q.T)


def test_scoped_invitation_reads_only_the_requested_scalar_and_preserves_null_space():
    m = field()
    state = fresh_state()
    dirs = rotation(24, 3)[:2]
    calls = []

    def sender(k, n, u):
        assert u is not None
        value = transmit(m.offers[0, :, k], n, u)
        calls.append(value.size + u.size)
        return value

    def unavailable(*_):
        raise AssertionError("Uninvited source contacted")

    z = scoped(
        m, 0, 2, state, dirs, [0], senders=[partial(sender, 3), unavailable], fill=False
    )
    assert calls == [19]
    assert np.allclose((z[0] - state[0]) @ (np.eye(3) - np.outer(dirs[0], dirs[0])), 0)
    assert np.array_equal(z[1], state[1])
    calls.clear()
    cut = scoped(
        m,
        0,
        2,
        state,
        dirs,
        [0, 1],
        senders=[partial(sender, 3), partial(sender, 0)],
        fill=False,
        discard=(0, 1),
    )
    assert calls == [19, 19] and np.array_equal(cut, state)


def test_missing_lesson_and_hidden_audition_labels_cannot_reach_private_translator():
    m = field()
    q = rotation(815, 6)
    rots = [rotation(i, 3) for i in range(4)]
    before = visit(m, 0, 2, fresh_state(), "both", q, rots)[0]["drop_both"]
    m.offers[:] = np.nan
    # Compare only the ablated private decoder with both message streams poisoned.
    after = visit(m, 0, 2, fresh_state(), "both", q, rots)[0]["drop_both"]
    assert before == after
