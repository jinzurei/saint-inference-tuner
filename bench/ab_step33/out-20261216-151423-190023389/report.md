# Step 33 A/B result

verdict: inconclusive
reason: decode interval does not support a verdict
pairs completed: 18
output identity across arms: identical

Per-run results (decode tok/s, long-prefill prompt tok/s):
- run-001-A: 50.04 decode, 846.7 prompt
- run-001-B: 50.59 decode, 851.3 prompt
- run-002-B: 50.57 decode, 852.8 prompt
- run-002-A: 50.14 decode, 844.5 prompt
- run-003-A: 50.01 decode, 846.6 prompt
- run-003-B: 50.59 decode, 849.7 prompt
- run-004-B: 50.54 decode, 854.1 prompt
- run-004-A: 50.39 decode, 847.8 prompt
- run-005-A: 50.33 decode, 847.0 prompt
- run-005-B: 50.60 decode, 850.0 prompt
- run-006-B: 50.58 decode, 850.2 prompt
- run-006-A: 50.22 decode, 845.3 prompt
- run-007-A: 50.34 decode, 847.9 prompt
- run-007-B: 49.27 decode, 846.0 prompt
- run-008-B: 50.55 decode, 849.3 prompt
- run-008-A: 50.47 decode, 844.2 prompt
- run-009-A: 50.33 decode, 845.6 prompt
- run-009-B: 50.01 decode, 847.7 prompt
- run-010-B: 50.64 decode, 851.5 prompt
- run-010-A: 50.37 decode, 845.6 prompt
- run-011-A: 50.29 decode, 848.0 prompt
- run-011-B: 50.62 decode, 851.0 prompt
- run-012-B: 50.68 decode, 849.7 prompt
- run-012-A: 50.11 decode, 844.8 prompt
- run-013-A: 50.17 decode, 845.8 prompt
- run-013-B: 50.60 decode, 852.7 prompt
- run-014-B: 50.62 decode, 853.8 prompt
- run-014-A: 49.35 decode, 846.3 prompt
- run-015-A: 50.38 decode, 847.4 prompt
- run-015-B: 50.58 decode, 851.4 prompt
- run-016-B: 50.60 decode, 852.1 prompt
- run-016-A: 50.29 decode, 847.1 prompt
- run-017-A: 50.28 decode, 846.6 prompt
- run-017-B: 49.50 decode, 834.0 prompt
- run-018-B: 50.54 decode, 853.1 prompt
- run-018-A: 50.34 decode, 846.6 prompt

Median relative difference of B vs A:
- decode tok/s: +0.6%
- prompt tok/s (long prefill): +0.6%

95% anytime-valid intervals:
- decode: -5.5% to +6.1% (n=18)
- prompt: -5.5% to +6.1% (n=18)
