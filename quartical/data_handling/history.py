# -*- coding: utf-8 -*-
import shlex
import sys
import time
from importlib.metadata import version
from casacore.tables import table
from daskms.fsspec_store import DaskMSStore
from loguru import logger
from omegaconf import OmegaConf as oc


# Modified Julian Date of the Unix epoch, in seconds.
UNIX_EPOCH_MJD_SECONDS = 40587 * 86400


def config_to_params(opts):
    """Flattens a config object into a list of section.option=value strings.

    Args:
        opts: A FinalConfig object.

    Returns:
        A list of strings, one per option.
    """

    return [
        f"{section}.{key}={value}"
        for section, options in oc.structured(opts).items()
        for key, value in options.items()
    ]


def write_history(opts, argv=None):
    """Appends a row describing this run to the MS HISTORY subtable.

    Does nothing if output.history is disabled or if the run writes neither
    products nor flags to the measurement set. A failure to write the row is
    logged as a warning, as the calibration outputs are already on disk.

    Args:
        opts: A FinalConfig object.
        argv: A list of command line arguments. Defaults to sys.argv.
    """

    output_opts = opts.output

    if not output_opts.history:
        return

    if not (output_opts.products or output_opts.flags):
        return  # The measurement set is unchanged.

    store = DaskMSStore(opts.input_ms.path)

    if store.type() != "casa":
        logger.info("HISTORY is only recorded for CASA measurement sets.")
        return

    columns = [*(("FLAG", "FLAG_ROW") if output_opts.flags else ()),
               *(output_opts.columns or ())]

    row = {
        "TIME": time.time() + UNIX_EPOCH_MJD_SECONDS,
        "OBSERVATION_ID": -1,  # Not associated with a single observation.
        "OBJECT_ID": -1,
        "APPLICATION": "goquartical",
        "ORIGIN": "QuartiCal",
        "PRIORITY": "INFO",
        "MESSAGE": f"QuartiCal {version('quartical')} wrote "
                   f"{', '.join(columns)}",
        "CLI_COMMAND": [shlex.join(sys.argv if argv is None else argv)],
        "APP_PARAMS": config_to_params(opts)
    }

    try:
        with table(f"{store.full_path}::HISTORY", readonly=False,
                   ack=False) as history:
            # dask-ms may hold the subtable open with user locking, which this
            # table then shares, so the lock has to be taken explicitly.
            history.lock(write=True)
            try:
                history.addrows(1)
                history[history.nrows() - 1] = row
            finally:
                history.unlock()
    except RuntimeError as err:
        logger.warning(f"Could not append to the HISTORY subtable: {err}")
        return

    logger.info("Recorded this run in the HISTORY subtable.")
