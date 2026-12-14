"""Private observations, paid answers, delayed labels and evaluator-only data."""

import numpy as np

from experiments.seeking_perspectives.selection import experience
from experiments.seeking_perspectives.workshop import (
    CHECK,
    EXAM,
    ORACLE,
    Music,
    N,
    fresh_state,
    lesson,
    perform,
    soundcheck,
)


def fixture(days=5):
    rng = np.random.default_rng(945)

    def draw(*dimensions):
        return rng.normal(size=(days, N, *dimensions))

    return Music(draw(7), draw(3, 2, 3), draw(2, 3), draw(2, 3), draw(5, 3), "fixture")


def test_two_clocks_and_late_private_replay():
    m = fixture()
    s = fresh_state()
    for arm, n in ((1, 10), (2, 2), (4, 16), (7, 16), (8, 16), (9, 16), (0, 0)):
        _, _, used = lesson(m, 0, 1, s, arm, True, 17)
        assert used == n
    before = lesson(m, 0, 1, s, 2, True, 17)[0]
    m.personal[0, 2:16, 1] = 1e8
    assert np.array_equal(before, lesson(m, 0, 1, s, 2, True, 17)[0])
    assert np.array_equal(s, fresh_state())
    replay = lesson(m, 0, 1, s, 8, True, 17)[0]
    m.personal[0, CHECK, 1] += 3
    assert not np.array_equal(replay, lesson(m, 0, 1, s, 8, True, 17)[0])


def test_unsought_advice_and_hidden_development():
    m = fixture()
    state = fresh_state()
    result = lesson(m, 0, 2, state, 3, False, 23)
    m.offers[:, :, [1, 2, 3, 4]] = np.nan
    updated, grade, n = lesson(m, 0, 2, state, 3, True, 23)
    assert np.array_equal(updated, result[0]) and grade == result[1] and n == result[2]
    remembered = perform(m, 0, 2, updated)[0]
    m.offers[:] = np.nan
    assert np.array_equal(remembered, perform(m, 0, 2, updated)[0])


def test_oracle_and_clean_truth_cannot_train_the_seeker():
    m = fixture()
    before = experience(101, m, 1, 4).ledger
    personal = soundcheck(m, 1, 0, fresh_state())
    m.clean[:] = np.nan
    m.personal[:, ORACLE] = np.nan
    m.offers[:, EXAM] = np.nan
    m.offers[:, ORACLE] = np.nan
    assert before == experience(101, m, 1, 4).ledger
    assert np.array_equal(personal, soundcheck(m, 1, 0, fresh_state()))
