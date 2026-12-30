from copy import deepcopy

import dask
import numpy as np
import pytest
from loguru import logger

from quartical.calibration.calibrate import add_calibration_graph
from quartical.config.internal import gains_to_chain
from quartical.statistics.logging import log_unconverged

LIMIT_MSG = "Stopped at the iteration limit"


@pytest.fixture(scope="module")
def opts(base_opts):

    _opts = deepcopy(base_opts)

    _opts.input_model.apply_p_jones = False
    _opts.solver.terms = ["G", "B"]
    _opts.solver.threads = 2
    # Large intervals keep the solves small.
    _opts.G.time_interval = _opts.B.time_interval = 0
    _opts.G.freq_interval = _opts.B.freq_interval = 0

    return _opts


@pytest.fixture(scope="module")
def raw_xds_list(read_xds_list_output):
    # Only use the first xds. This overloads the global fixture.
    return read_xds_list_output[0][:1]


@pytest.fixture
def messages():
    logged = []
    sink = logger.add(lambda m: logged.append(m.record["message"]))
    yield logged
    logger.remove(sink)


def solve(opts, data_xds_list, stats_xds_list, **solver_kwargs):

    opts = deepcopy(opts)

    for key, value in solver_kwargs.items():
        setattr(opts.solver, key, value)

    outputs = add_calibration_graph(
        data_xds_list,
        stats_xds_list,
        opts.solver,
        gains_to_chain(opts),
        opts.output
    )

    return dask.compute(outputs[0])[0][0]


def test_terms_at_limit_are_named(
    opts, predicted_xds_list, stats_xds_list, messages
):
    """Only the term which ran out of iterations is reported."""

    gains = solve(opts, predicted_xds_list, stats_xds_list,
                  iter_recipe=[2, 0])

    assert gains["G"].conv_iter.item() == 2

    (msg,) = [m for m in messages if LIMIT_MSG in m]

    assert "G: 0.0% of unflagged gains converged after 2 iterations" in msg
    assert "B:" not in msg


@pytest.mark.parametrize("solver_kwargs", [
    {"iter_recipe": [0, 0]},
    {"iter_recipe": [20, 0], "convergence_criteria": 1e-1},
    # The first solve of G stops at the limit but the second converges.
    {"iter_recipe": [1, 0, 20, 0], "convergence_criteria": 1e-1}
])
def test_no_message(
    opts, predicted_xds_list, stats_xds_list, messages, solver_kwargs
):
    solve(opts, predicted_xds_list, stats_xds_list, **solver_kwargs)

    assert not [m for m in messages if LIMIT_MSG in m]


def test_all_flagged_is_not_reported(
    opts, predicted_xds_list, stats_xds_list, messages
):
    flagged = [
        xds.assign({"FLAG": (xds.FLAG.dims, xds.FLAG.data | np.int8(1))})
        for xds in predicted_xds_list
    ]

    solve(opts, flagged, stats_xds_list, iter_recipe=[2, 0])

    assert not [m for m in messages if LIMIT_MSG in m]


def test_percentage_never_rounds_up_to_threshold(messages):

    log_unconverged({"G": (25, 0.98996)}, {}, (0, 0, 0))

    assert "G: 98.9% " in messages[-1]
