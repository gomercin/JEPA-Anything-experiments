import copy

import numpy as np

from experiments.seeking_perspectives.workshop import Music, fresh_state
from experiments.shared_rehearsal_room.overlap import listen
from experiments.shared_rehearsal_room.room import (
    attention_check,
    hear,
    observe,
    practice,
)


def dummy():
    rng = np.random.default_rng(907)
    return Music(
        rng.normal(size=(1, 80, 7)),
        rng.normal(size=(1, 80, 3, 2, 3)),
        rng.normal(size=(1, 80, 2, 3)),
        rng.normal(size=(1, 80, 2, 3)),
        rng.normal(size=(1, 80, 5, 3)),
        "synthetic",
    )


def test_no_audit_future_or_teacher_message_in_microphone():
    m = dummy()
    original = observe(m, 0, True, 0)
    changed = copy.deepcopy(m)
    changed.clean[:] = np.nan
    changed.offers[:, :16] = np.nan
    changed.offers[:, 20:] = 1000
    changed.personal[:, :16] = np.nan
    changed.personal[:, 20:] = np.nan
    new = observe(changed, 0, True, 0)
    assert all(np.array_equal(a, b) for a, b in zip(original, new, strict=True))
    assert hear(*observe(m, 0, True, 4)) == hear(*original)


def test_listening_really_loses_the_four_private_recordings():
    m = dummy()
    changed = copy.deepcopy(m)
    changed.personal[:, 16:20] += 1000
    state = fresh_state()
    assert np.array_equal(
        attention_check(m, 0, state, True), attention_check(changed, 0, state, True)
    )
    for arm in (7, 8, 9):
        assert np.array_equal(
            practice(m, 0, state, arm, True, 17, True),
            practice(changed, 0, state, arm, True, 17, True),
        )
        assert not np.array_equal(
            practice(m, 0, state, arm, True, 17, False),
            practice(changed, 0, state, arm, True, 17, False),
        )


def test_overlap_alias_and_unassigned_silence():
    voices = np.array([[4, 0], [4, 0], [-4, 0], [-4, 0]])
    backing = voices[:, 0]
    all_in = np.ones_like(voices, dtype=bool)
    absent = np.zeros_like(voices, dtype=bool)
    assert listen(voices, backing, all_in, 0.25) == listen(
        voices[:, ::-1], backing, all_in, 0.25
    )
    assert listen(voices, backing, absent, 0.25)[:2] == ([0.25, 0.25], 0.25)
    alone = all_in.copy()
    alone[:2, 1] = False
    alone[2:, 0] = False
    assert np.argmin(listen(voices, backing, alone, 0.25)[0]) == 0
    assert np.argmin(listen(voices[:, ::-1], backing, alone, 0.25)[0]) == 1
