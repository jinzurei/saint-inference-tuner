# Replay recorded cache workloads

Use `bench/cache_replay.py` from a Saint checkout to compare local MLX traces. It reads files and prints normalized JSON. It never contacts an engine or applies the winner.

Keep the traces and converter output private. Generated token IDs can reconstruct text. Use opaque turn IDs and run names. Pipe the normalized rows directly to the scorer and share only aggregate measurements.

## Record comparable turns

Start each run with the same cache state. Keep the prompts, turn order, model, tokenizer, greedy decoding settings, output budget and timing boundaries fixed. A shared turn ID is your assertion that the requests match. Token counts alone cannot prove that. Use a distinct ID for each occurrence, including exact repeats.

A manifest names the workload at each turn, independently of how many tokens a candidate actually reused. For example, save this as `turns.json`.

```json
{"a":"cold","b":"append","c":"repeat","d":"branch","e":"edit","f":"tool"}
```

Here the first prompt starts empty, the second adds a message, and the third repeats the second. Turn d continues from a different point in the conversation. Turn e edits an earlier message. Turn f tests a tool continuation.

Save one JSON object keyed by run name, then by turn ID. Keep the turn IDs in manifest order in every run. Changing the order changes the cache state. Avoid JSON tools that sort keys. Each row records total prompt tokens (`n`), actual cache hits (`cached`), seconds to first token (`ttft`) and nonempty generated token IDs (`tokens`). For tool turns include `tool_ok`, a boolean from an independent check of the expected tool behavior. A missing tool result disqualifies the candidate. The baseline needs successful tool results. If a turn also has a tool check, a failed check stays in the evidence regardless of turn kind.

This synthetic example shows a tool turn in isolation. To try it as `traces.json`, use `{"f":"tool"}` as the entire manifest. The quicker candidate fails the tool check.

```json
{
  "cache": {"f":{"n":30,"cached":20,"ttft":0.08,"tokens":[1,2],"tool_ok":true}},
  "trial": {"f":{"n":30,"cached":29,"ttft":0.03,"tokens":[1,2],"tool_ok":false}}
}
```

## Compare

With the checkout's Saint CLI installed, run from the repository root.

```sh
python3 bench/cache_replay.py traces.json --manifest turns.json --baseline cache |
  saint-tuner prompt-cache --replay - --json
```

The converter turns seconds into milliseconds and drops free text and unrelated measurements. Use `--manifest -` to supply manifest JSON on stdin. A missing or empty token trace cannot establish exact agreement. Keep timeouts and transport failures separate and rerun the complete paired workload before ranking incomplete traces.

## Ranking a set of candidates

The CLI also accepts a file via `--replay PATH`. Each normalized file has a `baseline` run name and a `runs` map from names to ordered lists. Each row has a unique string `id`, a `kind`, positive `prompt_tokens`, `cached_tokens` between zero and the prompt length, positive `ttft_ms`, generated `tokens` and any `tool_ok` flag. A cold turn must have zero hits. A check present on a baseline turn must also succeed on the corresponding candidate turn.

One invocation ranks one set of measured alternatives. The lowest total time to first token among eligible runs wins. Every generated token has to match the baseline. Totals within a relative tolerance of `1e-15` of the minimum count as ties to absorb floating-point conversion error. Ties favor the baseline, then the alphabetically first run. This tolerance does not account for measurement noise. Inspect the breakdown by turn kind, the failed tool IDs and the first mismatch (zero-based token index) before benchmarking the next set around the winner. This ranking describes the supplied workload only. Repeat the measurement before relying on small time differences.
