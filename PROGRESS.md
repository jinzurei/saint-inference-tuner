# PROGRESS (ladder worktree, Dec 15 2026)
- Verified: the 7 recorded ladder issues were already fixed in P12 (FIXES-P12.md, tests/test_ladder_live_p12.py). Roofline CLI is wired (cli.py roofline, roofline_cmd.py, measured_hardware source else 'no measured bandwidth' note).
- Changed: oslayer.py (cuda_server_engines feature, engine_gate, engine_notes), engine_recommender.py (os_sensor param, os_notes, gating, catalog os_notes), roofline_cmd.py (os_notes), cli.py (roofline and bench-engines --list pass OS notes), bench/ladder_live/run_live.py (passes os_sensor), tests/test_engine_os_notes.py, UPDATE-2-NOTES.md lines for ladder, 40, 41, catalog.
- Left: full suite run, commit.
