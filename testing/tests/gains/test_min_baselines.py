"""Tests for per-term min_baselines flagging (ratt-ru/QuartiCal#461)."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from quartical.gains.general.flagging import (
    init_flags,
    init_flags_min_baselines,
    apply_flags_to_flag_col,
    init_term_flags,
)


def make_data(n_ant, n_time, n_chan, include=None, t_int=1, f_int=1):
    """Build row/mapping arrays for an n_ant array (no autocorrelations).

    include is an optional predicate (a1, a2, t) -> bool selecting which
    baselines have unflagged data at time t.
    """
    a1, a2 = np.triu_indices(n_ant, 1)
    n_bl = a1.size
    ant1 = np.tile(a1, n_time).astype(np.int32)
    ant2 = np.tile(a2, n_time).astype(np.int32)
    times = np.repeat(np.arange(n_time), n_bl)

    flag = np.ones((ant1.size, n_chan), dtype=np.int8)
    for r in range(ant1.size):
        if include is None or include(ant1[r], ant2[r], times[r]):
            flag[r, :] = 0

    time_map = (times // t_int).astype(np.int32)
    freq_map = (np.arange(n_chan) // f_int).astype(np.int32)
    n_tint = time_map.max() + 1
    n_fint = freq_map.max() + 1
    shape = (n_tint, n_fint, n_ant, 1, 2)

    return shape, time_map, freq_map, flag, ant1, ant2


def reference_flags(shape, time_map, freq_map, flag, ant1, ant2, min_bl):
    """Slow, dense, obviously correct implementation."""
    n_tint, n_fint, n_ant, n_dir, _ = shape
    seen = np.zeros((n_tint, n_fint, n_ant, n_ant), dtype=bool)
    for r in range(ant1.size):
        for f in range(freq_map.size):
            if not flag[r, f]:
                seen[time_map[r], freq_map[f], ant1[r], ant2[r]] = True
                seen[time_map[r], freq_map[f], ant2[r], ant1[r]] = True
    aflag = np.zeros((n_tint, n_fint, n_ant), dtype=bool)
    while True:
        ok = ~aflag[..., :, None] & ~aflag[..., None, :]
        counts = (seen & ok).sum(axis=-1)
        new = aflag | (counts < min_bl)
        if (new == aflag).all():
            break
        aflag = new
    return np.repeat(aflag[..., None], n_dir, axis=-1).astype(np.int8)


def call(args, min_bl):
    return init_flags_min_baselines(*args, None, min_bl)


def test_single_baseline_antenna_flagged():
    """Antenna 3 only has baseline 0-3 - flagged at 2, kept at 1."""
    def include(a1, a2, t):
        return 3 not in (a1, a2) or (a1, a2) == (0, 3)

    data = make_data(6, 2, 4, include)
    flags = call(data, 2)

    assert flags[..., 3, :].all()
    assert not np.delete(flags, 3, axis=2).any()
    assert not call(data, 1).any()


def test_cascade():
    """Flagging antenna 4 (one baseline, to 3) drops 3 below threshold."""
    def include(a1, a2, t):
        if 4 in (a1, a2):
            return (a1, a2) == (3, 4)
        if 3 in (a1, a2):
            return (a1, a2) == (0, 3) or (a1, a2) == (3, 4)
        return True

    data = make_data(7, 1, 2, include)

    # 3 has baselines to 0 and 4: at min 2, only 4 goes on the first pass
    # (it has one baseline), then 3 loses 4 and falls to one.
    flags = call(data, 2)
    assert flags[:, :, 3].all() and flags[:, :, 4].all()
    assert not flags[:, :, [0, 1, 2, 5, 6]].any()

    # Raising the threshold must not unflag anything.
    assert (call(data, 3) >= flags).all()


def test_matches_reference_random():
    rng = np.random.default_rng(0)
    for t_int, f_int in [(1, 1), (2, 3), (4, 8)]:
        shape, tm, fm, flag, a1, a2 = make_data(
            8, 4, 8, t_int=t_int, f_int=f_int
        )
        flag[:] = rng.random(flag.shape) < 0.93
        data = (shape, tm, fm, flag, a1, a2)
        for min_bl in (2, 3, 4, 5):
            assert_array_equal(
                call(data, min_bl),
                reference_flags(*data, min_bl)
            )


def test_min_baselines_one_equals_init_flags():
    rng = np.random.default_rng(1)
    shape, tm, fm, flag, a1, a2 = make_data(6, 4, 6, t_int=2, f_int=2)
    flag[:] = rng.random(flag.shape) < 0.8
    # Fully flag an antenna to exercise the empty case.
    flag[(a1 == 2) | (a2 == 2)] = 1
    shape = shape[:3] + (3,) + shape[4:]  # Several directions.

    expected = init_flags(shape, tm, fm, flag, a1, a2, None)
    ms_kwargs = {
        "FLAG": flag.copy(), "ANTENNA1": a1, "ANTENNA2": a2, "ROW_MAP": None
    }
    for min_bl in (0, 1):
        got = init_term_flags(shape, tm, fm, ms_kwargs, min_bl)
        assert got.dtype == expected.dtype
        assert_array_equal(got, expected)
        assert_array_equal(ms_kwargs["FLAG"], flag)  # Untouched.

    # The new routine agrees at 1 too.
    assert_array_equal(
        init_flags_min_baselines(shape, tm, fm, flag, a1, a2, None, 1),
        expected
    )


def test_flag_propagation():
    def include(a1, a2, t):
        return 3 not in (a1, a2) or (a1, a2) == (0, 3)

    shape, tm, fm, flag, a1, a2 = make_data(6, 2, 4, include)
    orig = flag.copy()
    ms_kwargs = {
        "FLAG": flag.copy(), "ANTENNA1": a1, "ANTENNA2": a2, "ROW_MAP": None
    }
    flags = init_term_flags(shape, tm, fm, ms_kwargs, 2)
    assert flags[..., 3, :].all()

    touched = (a1 == 3) | (a2 == 3)
    assert ms_kwargs["FLAG"][touched].all()  # Includes the 0-3 rows.
    assert_array_equal(ms_kwargs["FLAG"][~touched], orig[~touched])


def test_flag_propagation_respects_intervals():
    """Only the intervals in which an antenna is flagged lose their rows."""
    def include(a1, a2, t):
        # Antenna 3 has one baseline at t == 0, but is fully connected later.
        return t > 0 or 3 not in (a1, a2) or (a1, a2) == (0, 3)

    shape, tm, fm, flag, a1, a2 = make_data(6, 3, 2, include)
    ms_kwargs = {
        "FLAG": flag.copy(), "ANTENNA1": a1, "ANTENNA2": a2, "ROW_MAP": None
    }
    flags = init_term_flags(shape, tm, fm, ms_kwargs, 2)
    assert flags[0, :, 3].all() and not flags[1:, :, 3].any()

    times = tm  # One time per interval here.
    touched = ((a1 == 3) | (a2 == 3)) & (times == 0)
    assert ms_kwargs["FLAG"][touched].all()
    assert not ms_kwargs["FLAG"][~touched].any()


def test_bda_row_map():
    """With a row map, rows are indexed through it (as in init_flags)."""
    shape, tm, fm, flag, a1, a2 = make_data(5, 2, 3)
    perm = np.random.default_rng(2).permutation(a1.size).astype(np.int32)
    # Row_ind i is backed by data row perm[i]; mappings follow row_ind.
    flag[:] = 0
    flag[(a1 == 1) | (a2 == 1)] = 1
    flag[(a1 == 1) & (a2 == 4)] = 0  # One surviving baseline on antenna 1.

    time_map = tm[perm]
    flags = init_flags_min_baselines(
        shape, time_map, fm, flag, a1, a2, perm, 2
    )
    assert flags[..., 1, :].all()
    assert not np.delete(flags, 1, axis=2).any()

    flag_copy = flag.copy()
    apply_flags_to_flag_col(
        flags, time_map, fm, flag_copy, a1, a2, perm
    )
    assert flag_copy[(a1 == 1) | (a2 == 1)].all()
    assert not flag_copy[(a1 != 1) & (a2 != 1)].any()


@pytest.mark.parametrize("min_bl", [2, 4])
def test_no_flagging_when_fully_connected(min_bl):
    data = make_data(8, 3, 3)
    assert not call(data, min_bl).any()


def test_autocorrelations_do_not_count_as_baselines():
    """An antenna whose only unflagged data are its autocorrelation and one
    cross baseline has one baseline, not two."""
    ant1 = np.array([0, 0, 0, 1, 1, 2, 3], dtype=np.int32)
    ant2 = np.array([1, 2, 3, 2, 3, 3, 3], dtype=np.int32)  # last row: 3-3 auto
    n_row = ant1.size
    time_map = np.zeros(n_row, dtype=np.int32)
    freq_map = np.zeros(1, dtype=np.int32)
    flag_col = np.zeros((n_row, 1), dtype=np.int8)
    flag_col[[2, 4], 0] = 1  # 0-3 and 1-3 flagged: 3 keeps 2-3 and its auto
    flags = init_flags_min_baselines(
        (1, 1, 4, 1, 1), time_map, freq_map, flag_col, ant1, ant2, None, 2
    )
    assert flags[0, 0, 3, 0] == 1
    assert flags[0, 0, :3, 0].sum() == 0
