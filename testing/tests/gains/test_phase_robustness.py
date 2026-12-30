"""Phase solves must not depend on per-visibility SNR or amplitude scale.

A phase term is often solved on noisy visibilities, and on data whose
amplitudes do not yet match the model. Neither may slow the solver down or bias
it: the noise must average out over the solution interval, and an amplitude
error must cancel in the update.

The solver is driven directly on simulated visibilities, over one solution
interval, starting from zero phase.
"""
import numpy as np
import pytest

from quartical.calibration.solver import meta_args_nt
from quartical.gains import TERM_TYPES

N_ANT = 16
N_TIME = 16
N_CHAN = 32
MAX_ITER = 50

ANT1, ANT2 = np.triu_indices(N_ANT, k=1)


def solve_phase(n_corr, n_dir=1, snr=np.inf, scale=1.0):
    """Solve for random antenna phases.

    Args:
        n_corr: Number of correlations.
        n_dir: Number of directions, solved for independently.
        snr: Amplitude over noise standard deviation of one visibility.
        scale: Amplitude of the data relative to the model.

    Returns:
        A tuple of the number of iterations, the largest gain flag and the rms
        error, in degrees, of the baseline phases.
    """

    term_class = TERM_TYPES["phase"]
    rng = np.random.default_rng(465)

    ant1 = np.tile(ANT1, N_TIME).astype(np.int32)
    ant2 = np.tile(ANT2, N_TIME).astype(np.int32)
    n_row = ant1.size

    # Correlations which a phase term constrains, i.e. the parallel hands.
    hands = {1: [0], 2: [0, 1], 4: [0, 3]}[n_corr]
    n_param = len(hands)

    true_phase = rng.uniform(-np.pi, np.pi, size=(N_ANT, n_dir, n_param))
    true_gain = np.exp(1j * true_phase)

    # Random model phases decorrelate the directions.
    model = np.zeros((n_row, N_CHAN, n_dir, n_corr), dtype=np.complex128)
    model_phase = rng.uniform(-np.pi, np.pi, size=(n_row, N_CHAN, n_dir, 1))
    model[..., hands] = np.exp(1j * model_phase)

    data = np.zeros((n_row, N_CHAN, n_corr), dtype=np.complex128)
    data[..., hands] = np.sum(
        (true_gain[ant1] * true_gain[ant2].conj())[:, None] *
        model[..., hands],
        axis=2
    )
    noise = rng.normal(size=data.shape + (2,)) @ [1, 1j] / np.sqrt(2)
    data = scale * (data + noise / snr)

    ms_inputs = term_class.ms_inputs(
        MODEL_DATA=model,
        DATA=data,
        ANTENNA1=ant1,
        ANTENNA2=ant2,
        WEIGHT=np.ones(data.shape),
        FLAG=np.zeros(data.shape[:2], dtype=np.int8),
        ROW_MAP=None,
        ROW_WEIGHTS=None,
        TIME=np.repeat(np.arange(N_TIME, dtype=np.float64), ANT1.size)
    )

    time_bins = np.zeros(N_TIME, dtype=np.int32)
    time_map = np.zeros(n_row, dtype=np.int32)
    freq_map = np.zeros(N_CHAN, dtype=np.int32)

    mapping_inputs = term_class.mapping_inputs(
        time_bins=(time_bins,),
        time_maps=(time_map,),
        freq_maps=(freq_map,),
        dir_maps=(np.arange(n_dir, dtype=np.int32),),
        param_time_bins=(time_bins,),
        param_time_maps=(time_map,),
        param_freq_maps=(freq_map,)
    )

    gains = np.zeros((1, 1, N_ANT, n_dir, n_corr), dtype=np.complex128)
    gains[..., hands] = 1
    gain_flags = np.zeros(gains.shape[:-1], dtype=np.int8)

    chain_inputs = term_class.chain_inputs(
        gains=(gains,),
        gain_flags=(gain_flags,),
        params=(np.zeros((1, 1, N_ANT, n_dir, n_param)),),
        param_flags=(np.zeros(gains.shape[:-1], dtype=np.int8),)
    )

    meta_inputs = meta_args_nt(
        iters=MAX_ITER,
        active_term=0,
        stop_frac=1.0,
        stop_crit=1e-6,
        threads=1,
        robust=False,
        reference_antenna=0,
        scalar=False,
        dd_term=n_dir > 1,
        pinned_directions=(),
        solve_per="antenna",
        referenced=True
    )

    _, n_iter, _ = term_class.solver(
        ms_inputs, mapping_inputs, chain_inputs, meta_inputs, n_corr
    )

    solved_gain = gains[0, 0][..., hands]
    error = np.angle(
        solved_gain[ANT1] * solved_gain[ANT2].conj() *
        (true_gain[ANT1] * true_gain[ANT2].conj()).conj()
    )

    return n_iter, gain_flags.max(), np.rad2deg(np.sqrt(np.mean(error**2)))


@pytest.fixture(params=[1, 2, 4], scope="module")
def n_corr(request):
    return request.param


@pytest.mark.parametrize("scale", [0.1, 1, 10])
def test_low_snr(n_corr, scale):
    """A noisy solve must converge, at the accuracy which the noise allows."""

    snr = 0.1

    n_iter, max_flag, error = solve_phase(n_corr, snr=snr, scale=scale)

    # The phase noise of one antenna, given perfect knowledge of the others. A
    # baseline phase combines two of these.
    n_vis = (N_ANT - 1) * N_TIME * N_CHAN
    expected = np.rad2deg(np.sqrt(2) / (snr * np.sqrt(2 * n_vis)))

    assert n_iter < 20
    assert max_flag == 0
    assert error < 1.5 * expected


@pytest.mark.parametrize("scale", [0.1, 1, 10])
def test_amplitude_scale(n_corr, scale):
    """The amplitude scale of noise-free data must not affect the solution."""

    n_iter, max_flag, error = solve_phase(n_corr, scale=scale)

    assert n_iter < 20
    assert max_flag == 0
    np.testing.assert_allclose(error, 0, atol=1e-3)


def test_direction_dependent(n_corr):
    """Every direction must converge to its own phases."""

    n_iter, max_flag, error = solve_phase(n_corr, n_dir=3)

    assert n_iter < 20
    assert max_flag == 0
    np.testing.assert_allclose(error, 0, atol=1e-3)
