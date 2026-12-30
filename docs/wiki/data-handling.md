---
type: stub
title: Data Handling
description: "Measurement Set I/O, chunking, selection, and derived quantities."
timestamp: 2026-12-30
last_verified_commit: 47bcf2c
---

# Data Handling

**STUB** — the predict and HISTORY sections below are verified; the rest of the scope
is still pending. Fill in when working in this subsystem (see maintenance rule in CLAUDE.md).
Do not fabricate content to fill this page; document only what you have verified in
source.

## Intended scope

- `read_xds_list`/`write_xds_list` in `quartical/data_handling/ms_handler.py`; dask-ms
  usage.
- Chunking strategy: how config chunk specs become dask chunks.
- Selection (field/ddid/scan), weight/flag preprocessing.
- Parallactic angle machinery and BDA support.

## HISTORY (`quartical/data_handling/history.py`)

`write_history` appends one row to the HISTORY subtable, from the client process, after the
end-to-end compute returns. It does so when `output.history` is set (the default) and the
run writes products or flags.

- `MESSAGE` holds the version and the columns written, `CLI_COMMAND` the shell-quoted
  command line, and `APP_PARAMS` one `section.option=value` string per option, so values
  which come from a config file or a default are recorded too.
- The row goes through python-casacore rather than dask-ms, so it is skipped for
  measurement sets which are not CASA tables.
- The lock is taken explicitly: dask-ms holds tables open with user locking, and casacore
  shares the open table within a process.
- Failure to write the row is a warning, because the calibration outputs are already on
  disk by then.

## Predict (`quartical/data_handling/predict.py`)

`predict` builds model visibilities from Tigger sky models using africanus' fused RIME
(`africanus.experimental.rime.fused`). The shape of a predict is:

- `parse_sky_models` reads the LSM into per-model, per-tag-cluster dictionaries of source
  parameters; `daskify_sky_model_dict` turns each into an `xarray.Dataset` of dask arrays
  chunked over `source` (`input_model.source_chunks`).
- `get_support_tables` reads ANTENNA, DATA_DESCRIPTION, FIELD, SPECTRAL_WINDOW,
  POLARIZATION and FEED. Only ANTENNA stays lazy. FEED is joined across its partitions,
  computed and held as a single dask chunk, because predict clones it for every dataset
  and one chunk per partition would clone a read per FEED row. The rest are computed
  eagerly, so their variables hold numpy arrays and can be inspected while the graph is
  built.
- `build_rime_spec` assembles the RIME string per source type — `Kpq`/`Bpq` always,
  `Cpq` for gaussians, `Lp`/`Lq` for parallactic-angle feed rotation
  (`input_model.apply_p_jones`), `Ep`/`Eq` for the beam — and returns a
  `RimeSpecification`.
- The per-dataset `extras` dict supplies everything that is not per-source: `phase_dir`,
  `chan_freq`, `antenna_position`, `receptor_angle`, the `convention`
  (`input_model.invert_uvw` selects casa over fourier) and, with a beam, the beam cube.
  Inputs reach a term by *name*, whether they come from the `extras` dict or from a
  Dataset variable — africanus' `consolidate_args` flattens both into one mapping.

### Directions: phase centre versus pointing

`phase_dir` has three consumers inside the fused RIME, which is why it cannot simply be
repointed:

- `LMTransformer` turns `radec` + `phase_dir` into `lm`, consumed by the `Phase` term.
  This must be `FIELD.PHASE_DIR`, since it is what the MS uvw coordinates are referenced
  to.
- `ParallacticTransformer` uses it for `feed_parangle`/`beam_parangle`.
- `BeamCubeDDE` samples the beam cube at the *same* `lm`.

The beam and the parallactic angles belong at the pointing, not the phase centre, and the
two differ on a rephased MS. `pointing.py:get_pointing_dir` picks the first populated
column of `POINTING_DIR_COLUMNS` (`REFERENCE_DIR` -> `DELAY_DIR` -> `PHASE_DIR`, skipping
absent or non-finite ones). `predict` logs its separation from the phase centre
(astropy's `angular_separation`) so that a rephased MS is visible in the output.

`predict` then supplies both lm arrays itself, as variables on the sky model Dataset:
`lm` about `PHASE_DIR` for the fringe, and `beam_lm` about the pointing for
`PointedBeamCubeDDE` (a `BeamCubeDDE` subclass registered via
`RimeSpecification(terms=...)`). A transformer only runs for arguments that are missing,
so supplying `lm` stops `LMTransformer` running and leaves `phase_dir` reaching only
`ParallacticTransformer` — which is why `extras["phase_dir"]` holds the *pointing*.

`angles.py:assign_parangle_data` uses the same selection for `FIELD_CENTRE`, the one
direction QuartiCal's own parallactic angle machinery reads. `make_parangle_xds_list`
computes `PARALLACTIC_ANGLES` about it, which `apply_parangles` uses for model columns under
`input_model.apply_p_jones` and for `output.apply_p_jones_inv`. The `parallactic_angle`
gain term computes its angles about it too, via `meta["FIELD_CENTRE"]`. Both call
`_make_parangles`, which uses the same casacore measures chain as the africanus
`casa_parallactic_angles` behind the predict's P-Jones, so all three P-Jones paths agree.
The test MS's FIELD directions all coincide, so no integration test can tell the pointing
from the phase centre. `test_angles.py` therefore pins the agreement on a synthetic
rephased FIELD table. See the design-decisions entry "The pointing, not the phase centre,
drives the beam and the parallactic angles" for the rejected alternatives and the africanus
internals this leans on.

`assign_parangle_data` also gives each dataset its `RECEPTOR_ANGLE`, one row per antenna
ordered by `ANTENNA_ID`, from the FEED rows for its spectral window, or from the global
`SPECTRAL_WINDOW_ID == -1` rows when it has none. FEED is read without `group_cols` and its
partitions are joined, because the zarr reader ignores `group_cols` and `dask-ms convert`
writes FEED with one row per partition; `predict` joins them the same way. Joining needs
every feed to have the same `NUM_RECEPTORS`, so a table that mixes receptor counts raises
before the join. `make_parangle_xds_list` does not read FEED; it takes `FEED_TYPE` and the
receptor count from these datasets. See the design-decisions entry "FEED rows are selected
by QuartiCal, not grouped by dask-ms".

### Beams

`load_beams` expands a MeqTrees-style filename schema
(`input_model.beam`, e.g. `beam_$(corr)_$(reim).fits`) into one real/imaginary FITS pair
per correlation, checks that all headers agree, and returns the stacked cube, its lm
extents and its frequency grid. `input_model.beam_l_axis`/`beam_m_axis` set the axis
orientation (`~` stands in for `-`). Files are opened through a small wrapper so the FITS
handles are closed when the last reference is dropped, and the reads are `dask.delayed`.
