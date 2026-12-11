# FIXES-P12: the 7 bugs from the live ladder run out-20261211-004919

All fixes are in src/saint_observer/ plus bench/ladder_live/run_live.py; the
regression tests are in tests/test_ladder_live_p12.py (two stale assertions
in tests/test_speed_ladder.py and tests/test_engines.py were updated to the
corrected behavior). No GPU, no server, no network anywhere in the tests.

1. Q4_K_M model labeled Q8_K
   Cause: general.file_type (the GGUF llama_ftype enum, where 15 is
   MOSTLY_Q4_K_M) was mapped through GGML_TYPE_NAME, the per-tensor GGML
   enum, where 15 is Q8_K.
   Fix: gguf_bytes gains GGUF_FILE_TYPE_NAME for the file_type enum plus a
   whole-token filename fallback (quant_from_name / quant_label);
   engine_recommender.model_facts_from_gguf uses quant_label.
   Test: TestQuantLabel.test_q4_k_m_file_type_and_filename_label_as_q4_k_m

2. Running llama.cpp setup marked "does not fit" (model 34329 MiB)
   Cause: the fit check ran a static model-bytes vs VRAM+RAM comparison even
   for the setup Saint had just measured running (mmap paging of CPU experts
   is not modeled), and the size came from the unique-byte sum instead of the
   real on-disk file bytes.
   Fix: engine_recommender._fit_for prefers file_size (real file bytes, each
   file counted once, never the mapped size or a doubled count); _engine_row
   overrides the fit to "yes, observed running on this machine" for the
   measured current engine.
   Tests: TestRunningSetupFits.test_observed_running_engine_is_never_marked_as_not_fitting,
   TestRunningSetupFits.test_fit_uses_real_file_bytes_not_a_doubled_count

3. Expert cache row failed fit on a stale free-VRAM sample (1422 MiB)
   Cause: free VRAM was sampled while the model server held the card.
   Fix: speed_ladder.memory_fit picks a VRAM basis in order: free VRAM plus
   server_vram_bytes (memory the server Saint would replace holds), then
   total_vram_bytes minus a 512 MiB reserve, then the free figure; the
   detail names the basis, and render_text prints the memory line for every
   checked row so the basis is visible even on a "yes". run_live.py now
   passes total_vram_bytes.
   Tests: TestVramFitBasis.test_total_vram_minus_reserve_basis_is_used_and_labeled,
   TestVramFitBasis.test_server_held_vram_basis_is_used_and_labeled,
   TestVramFitBasis.test_free_only_basis_still_applies_and_is_labeled

4. ngram-mod row claimed a 1.5x prompt speedup
   Cause: ladder_defaults carried a factor_prompt for the draft rows; the
   sweep's prefill spread is not a drafting effect.
   Fix: factor_prompt dropped from ngram-mod and ngram-mod-mtp-stack;
   drafting rows change decode only and the prompt estimate stays the
   current row's (the row note says "prompt assumed unchanged").
   Test: TestDraftRowsLeavePromptAlone.test_ngram_mod_changes_decode_only

5. Stacked row showed no estimate
   Cause: _stacked_row counted only factor-carrying upgrades, so the
   measured expert-cache row never joined and one factor row was "fewer
   than two".
   Fix: _stacked_row derives implied factors (componentwise vs the current
   row) for stackable rows that carry absolute numbers; decode factors
   multiply, prefill moves only when a component carries a prefill figure.
   Every ladder level now shows an estimate.
   Test: TestStackedRowEstimate.test_stacked_row_multiplies_factor_and_absolute_components

6. Crossover timing plan missed the expert cache flags
   Cause: engines.build_argv("llama.cpp-crossover") ran the shared llama.cpp
   builder with the stock spec defaults, so --moe-cache-mib /
   --moe-cache-cpu-share were omitted.
   Fix: the crossover builder dispatches with spec=CROSSOVER, and the
   crossover spec defaults to the expert cache level
   (CROSSOVER_MOE_CACHE_MIB 3072, CROSSOVER_MOE_CACHE_CPU_SHARE 0);
   build_argv gained the moe_cache_cpu_share flag (present in both ref help
   files).
   Test: TestCrossoverTimingPlanFlags.test_crossover_plan_includes_the_expert_cache_flags

7. Detected engine records had no name field
   Cause: engines.base.detect() returned "engine" but no "name", so callers
   printing d.get("name") got None.
   Fix: detect() now returns "name": spec.name alongside "engine".
   Test: TestDetectedEnginesCarryNames.test_every_detected_engine_record_has_a_name
