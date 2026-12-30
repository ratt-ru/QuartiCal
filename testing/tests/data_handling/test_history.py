import shutil
import time
from copy import deepcopy

import pytest
from casacore.tables import table

from quartical.data_handling.history import write_history

ARGV = ["goquartical", "input_ms.path=my data.ms", "solver.terms=[G]"]


@pytest.fixture
def opts(base_opts, ms_name, tmp_path):

    path = tmp_path / "copy.ms"
    shutil.copytree(ms_name, path)

    _opts = deepcopy(base_opts)
    _opts.input_ms.path = str(path)
    _opts.output.products = ["corrected_data"]
    _opts.output.columns = ["CORRECTED_DATA"]
    _opts.output.flags = True

    return _opts


def read_history(opts):
    with table(f"{opts.input_ms.path}::HISTORY", ack=False) as history:
        return [history[i] for i in range(history.nrows())]


@pytest.mark.data_handling
def test_row_appended(opts):

    before = read_history(opts)
    write_history(opts, ARGV)
    after = read_history(opts)

    assert after[:-1] == before

    row = after[-1]

    assert row["ORIGIN"] == "QuartiCal"
    assert row["MESSAGE"].endswith("wrote FLAG, FLAG_ROW, CORRECTED_DATA")
    assert row["CLI_COMMAND"] == [
        "goquartical 'input_ms.path=my data.ms' 'solver.terms=[G]'"
    ]
    assert f"input_ms.path={opts.input_ms.path}" in row["APP_PARAMS"]
    assert "output.products=['corrected_data']" in row["APP_PARAMS"]
    assert abs(row["TIME"] - 40587 * 86400 - time.time()) < 60


@pytest.mark.data_handling
@pytest.mark.parametrize("history, products, flags, n_new", [
    (True, None, True, 1),
    (True, ["corrected_data"], False, 1),
    (True, None, False, 0),
    (False, ["corrected_data"], True, 0)
])
def test_row_only_when_ms_written(opts, history, products, flags, n_new):

    opts.output.history = history
    opts.output.products = products
    opts.output.columns = ["CORRECTED_DATA"] if products else None
    opts.output.flags = flags

    n_row = len(read_history(opts))
    write_history(opts, ARGV)

    assert len(read_history(opts)) == n_row + n_new


@pytest.mark.data_handling
def test_row_appended_when_open_with_user_locking(opts):

    path = f"{opts.input_ms.path}::HISTORY"

    # This is how dask-ms holds its tables open.
    with table(path, lockoptions="user", ack=False):
        write_history(opts, ARGV)

    assert read_history(opts)[-1]["ORIGIN"] == "QuartiCal"


@pytest.mark.data_handling
def test_missing_history_does_not_raise(opts):

    with table(opts.input_ms.path, readonly=False, ack=False) as ms:
        ms.removekeyword("HISTORY")

    write_history(opts, ARGV)
