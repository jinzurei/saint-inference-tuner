#!/usr/bin/env python3
"""Step 33 looped-model storage A/B, many-pair live variant.

Identical protocol, arms, gates and analysis to run_ab.py (see PLAN.md in
this directory); only the pair count differs: the Dec 15 four-pair run was
inconclusive, so this run goes straight to 18 pairs (~40 minutes at the
measured ~2.2 minutes per pair) with the same interleaved AB/BA order.
The first-pairs-clean extension gate is disabled because the pair count is
fixed up front; an arm abort still stops the run and is reported.

Deletes nothing, writes only into a NEW bench/ab_step33/out-* directory.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_ab  # noqa: E402

run_ab.MAX_PAIRS = 18
run_ab.INITIAL_PAIRS = 18  # fixed pair count; no extension checkpoint

if __name__ == "__main__":
    sys.exit(run_ab.main())
