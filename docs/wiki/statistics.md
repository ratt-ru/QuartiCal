---
type: stub
title: Statistics
description: "Per-chunk chi-squared tracking and post-solve statistics logging."
timestamp: 2026-12-30
last_verified_commit: 47bcf2c
---

# Statistics

**STUB** — the iteration limit section is verified; the rest of the scope is pending. Fill in when working in this subsystem
(see maintenance rule in CLAUDE.md). Do not fabricate content to fill this page;
document only what you have verified in source.

## Intended scope

- What `quartical/statistics/` computes, per chunk and aggregated.
- Where statistics tasks attach to the graph and how results are logged.

## Terms which stop at the iteration limit

`solver_wrapper` passes `log_unconverged` (`quartical/statistics/logging.py`) the terms whose
last solve in the recipe ended below `solver.convergence_fraction`, along with the iterations
used and the converged fraction. It logs one message per affected chunk and nothing
otherwise.

- The fraction is `conv_perc`, i.e. it is over unflagged gains (time, frequency, antenna and
  direction), not over solution intervals. The kernels return no per-interval count.
- Nothing is logged for a term with zero iterations or for a chunk whose gains are all
  flagged.
