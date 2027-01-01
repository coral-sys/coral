# OpenAI `/v1/completions` benchmark recipes (Scenarios 1 to 10)

One client drives any OpenAI-compatible server over server-sent events (SSE, the `stream: true` response), so Coral's
`coral serve` and tuned vLLM get byte-identical requests and their numbers compare directly. Python 3 standard
library only; no GPU on the client side.

These are benchmark recipes, not a gate: of what is here, only the CPU tests (`test_*.py`) run in CI. It is not a crate,
and no member glob of the workspace's `Cargo.toml` matches it.

| File | What it is |
|---|---|
| `bench_openai.py` | Workload generator and trace loader (`gen`), load runner (`run`) and comparison tables (`compare`) |
| [`repro/`](repro/README.md) | Coral beside vLLM on recorded coding sessions, 1 to 32 users, by one command a deployment: the curves of tokens a second for one user against tokens a second a GPU |
| `scenarios.json` | Scenarios 1 to 10: workload shape, seed, prompt mode, and per-config model, hardware, TP and concurrencies |
| `run_scenario.sh` | Runs one config at each of its concurrencies against one server, then prints the table |
| `draft_model/run_vllm.sh` | Scenario 10 against a vLLM it starts: target alone and with the draft, greedy and seeded sampling, plus vLLM's acceptance counters |
| `draft_model/natural_trace.py` | A natural-text trace (ShareGPT-style JSON or chat JSON Lines, first user turn per row) for scenario 10's headline runs (`TRACE=`) |
| `test_bench.py` | CPU self-test against a local mock SSE server (about 3 s) |
| `harness_selftest.py` | CPU dry run of `abba.py` over `bench_openai.py` on mock servers, with two controls (an empty and a malformed stream) that must fail |
| `decode_speed.py` | Decode speed and returned token ids in one pass, the same requests to vLLM and to `coral serve`: IDS file prompts as token ids (the 21 short prompts of `reference/llama31_hf21_fp32.ids`), greedy, exactly `--max-tokens` tokens with `ignore_eos`, streamed with `return_token_ids`, at each of `--conc` (default 1 and 32) with a warm-up round first. Writes per c the per-token time (median, p10, p90, p99; every gap saved per request), the steady step (all c rows decoding), TTFT (median, p99), tok/s and wall time, cached over prompt tokens, the server's `/metrics` histograms and every request's token ids, after a `settings` block (URL, model, ids file sha256, request body, `--server-args`, `--label`, the script's sha256). Exits 1 on an HTTP error, a short reply, a stream that ends without `[DONE]`, a chunk with text and no `token_ids` field (a chunk with an empty list, such as held-back text at the end, is no token) or a chunk with more than one id. |
| `test_decode_speed.py` | CPU test of `decode_speed.py`: its `--selftest` against a stand-in server (vLLM's and Coral's chunk shapes; planted refusals: a short reply, text without token ids, a stream without `[DONE]`, an HTTP 400, two ids in one chunk) and the 21 prompts (about 1 s) |
| `crowd_check.py` | A request's tokens must not depend on what runs beside it: each prompt alone (the 21 short prompts, edge lengths 1, 15, 16, 17, 63, 64, 65 and 4,000 cut from the long reference, a pair sharing a 2,048-id prefix), then a seeded crowd (staggered arrivals, random lengths, more requests than request slots and pages, about 10% cancelled mid-stream, the shared pair together and its prefix again after it is gone), then alone again and a full burst of request slots. Every stream must end as due (all ids and `[DONE]`, or exactly the count a cancel closes it at: an empty or early `[DONE]` fails), and each reply must equal its alone run; a difference passes as `token-compare free`'s tie against an fp32 reference (`--ref`) and fails as its fail; one it cannot judge (both runs off the reference's path, or no reference) is UNJUDGED and its shared prefix and picks go to `pending.json` for an fp32 prefix job. No token for `--stall` s fails a request. One line per request; exit 0, 1 on any failure, 3 when only unjudged cases are left; `--id-mod`/`--max-len` fit a tiny model |
| `test_crowd_check.py` | CPU test of `crowd_check.py`: its `--selftest` (stand-in servers; planted batch-size dependence, crowd-only short reply, a reference the alone runs fail, cancelled places never given back) and the prompt pool (about 13 s) |
| `text_compare.py` | Text through two servers (vLLM and `coral serve`), compared request by request: `record` sends a prompt set (plain completions, chats, long and edge-length logbook prompts, a shared-prefix pair) one at a time, temperature 0, 64 tokens with `ignore_eos` and `return_token_ids`, and writes each reply's prompt ids, output ids and text after a `settings` block; `compare` reads two such files: prompt ids that differ (tokenizer or chat template) or equal output ids with other text (detokenizer) FAIL; output ids that differ are judged by `token-compare free` (`tools/offline/token-compare`) against an fp32 reference (`--ref`); one it cannot judge, or any without a reference, is UNJUDGED (exit 3) and goes to `pending.json` for an fp32 prefix job; `ids` writes the prompt ids for a reference job |
| `test_text_compare.py` | CPU test of `text_compare.py`: its `--selftest` (two stand-in servers; planted differences and refusals) and the prompt sets (about 3 s) |
| `prompts/text_compare.json` | The text comparison's prompts for Llama 3.1 8B; logbook cases state their exact length in ids (4,000, and 2,048 and 2,049 at the 64-row record and 16-row page edge) |
| `prompts/text_compare_tiny.json` | The same prompt shapes for the CPU tiny model (serve_tiny), for a dry run |
| `prompts/llama31_chat_template.jinja` | A Llama 3 format chat template (project-written): Meta-Llama-3.1-8B ships none, so the text comparison stages it as the model directory's `chat_template.jinja` for both servers |
| `abba.py` | Cold ABBA parity runs on one GPU: a fresh server per arm and concurrency, A B B A blocks, one `bench_openai.py run` each, and the verdict (median pair ratio at least 1.00 on the four bar metrics, each engine's own arms identical in tokens at c=1; self-divergence at c>1 and each engine's cached over prompt tokens reported, not judged) |
| `test_abba.py` | CPU test of `abba.py`: the slot order, planted verdicts (a Coral arm with other tokens fails), and a dry run against mock servers (about 10 s) |
| `ttft_gate.py` | TTFT gate: a candidate's result directory against a baseline's (both `bench_openai.py run` files, coral and vLLM per cell); exits 1 when coral TTFT p50 or p99, or the coral/vLLM TTFT ratio, is more than 5% worse in any (model, workload, concurrency) cell, a cell is missing or errored, or prefix reuse is gone. |
| `test_ttft_gate.py` | CPU test of `ttft_gate.py` on synthetic run files: an equal candidate passes; each regression fails, including the negative control, a candidate with prefix reuse off (about 0.1 s) |
| `stress_diff.py` | Randomized differential stress: `run` replays one seed of the simulator's stress dump (submits, cancels, steps) against one server over `/v1/completions` with token-id prompts, greedy, with a 30 s no-token watchdog and a check that the server is healthy and its running/waiting gauges are back to 0; `diff` compares a coral run with a vLLM run of the same seed token by token: at the first divergence, a drop in vLLM's log-probability from its top-1 token to coral's token of at most `--bound` nats is a NOTE; a larger drop, or coral's token outside vLLM's recorded top log-probabilities, is a FAIL; exits 1 on FAIL |
| `test_stress_diff.py` | CPU test of `stress_diff.py` against a mock SSE server: a replay with cancels passes, near-ties (coral's token the reference's second, within the bound) are NOTEs, larger drops and tokens outside the reference's top-2 FAILs, byte tokens with equal text stay distinct in the top-2, and the watchdog catches a stalled server (about 16 s) |
| `tripwire/qwen36_s8.json` | Qwen3.6 output tripwire: vLLM's top 20 log-probabilities at 8 positions and the bound X (see [Output tripwire](#output-tripwire)) |
| `tripwire/qwen36_real64.json` | Qwen3.6 real64 tripwire against vLLM 0.34.0 plain: 59 positions, X = 1.25 nats, r63 excluded (a repetition loop where vLLM's decode and prefill disagree by 11.5 nats); report only until Qwen3.6's real64 spread is measured |
| `tripwire/deepseek_v2_lite_real64.json` | DeepSeek-V2-Lite real64 tripwire against vLLM 0.34.0 plain: 44 positions, X = 0.25 nats (vLLM's own 0.25, coral's 0.13); report only until DeepSeek's real64 spread is measured |
| `tripwire/gemma3_27b_real64.json` | Gemma 3 27B real64 tripwire against vLLM 0.34.0 default: 35 positions, X = 0.25 nats, nothing excluded; a pass/fail gate (bf16 vs fp32 spread 0.25 nats, at most 0.5) |
| `tripwire/llama31_8b_tp2_mi210_real64.json` | Llama 3.1 8B on two MI210s (TP2): the real64 gate file, pass/fail (see [The gate prompts](#the-gate-prompts-real64)) |
| `tripwire/gemma3_27b_tp2_mi210_real64.json` | Gemma 3 27B on two MI210s (TP2): the real64 gate file, pass/fail (Gemma's bf16-vs-fp32 spread 0.25 nats) |
| `prompts/real64.jsonl` | The tripwire's gate prompts: 64 project-written natural-text prompts (sent with the tokenizer's BOS), 128 output tokens each |
| `tripwire/conditioning.py` | How well-conditioned a prompt set is: Hugging Face bf16 against fp32, the gap of fp32's token below bf16's top-1 |

**Staging.** `bench_openai.py` reads `scenarios.json` from its own directory, so copy the whole
`tests/hardware/bench` directory to a node as one unit. Every command refuses to start without them, naming the
missing file, and `python3 bench_openai.py preflight` (exit 0, or 2 with that line) checks the same; the wrapper
scripts here run it before they boot a server, and node scripts should too.

## What is measured

Definitions match vLLM's `benchmark_serving`:

- **TTFT** (time to first token): from sending the request to the first SSE event that carries a token. p50, p95, p99.
- **TPOT** (time per output token): `(latency - TTFT) / (output tokens - 1)` per request. p50, p90, p95, p99.
- **ITL** (inter-token latency): the gap between consecutive token-carrying events. **E2E**: send to end of stream.
- **Output tok/s**: the output tokens of the run's good requests divided by its wall time.
- Every token-carrying event is timestamped; run files keep them per request as `events_ms` (`[ms after send,
  tokens in the event]`; drop them with `--no-events`). A server that packs several tokens into one event shows
  fewer events than tokens; TPOT is unaffected, ITL is then per event.
- **Prefix hits**: requests whose prompt began with positions the server served from its prefix cache, and cached
  over prompt positions, read from the final `usage` event's `prompt_tokens_details.cached_tokens`. **Both servers say it only
  when they are started for it:** `coral serve <target> ... --enable-prompt-tokens-details on`, and vLLM with
  `--enable-prompt-tokens-details` (add it to `VLLM_ARGS`). Start both so, or the two hit rates cannot be compared. Coral and
  vLLM 0.34 then report it for every request, a 0 too. An older vLLM may leave it out for a request with no hit, so a request
  with no field counts as a miss. `-` means that no request of the run reported the field.
- **Exact token parity**: every request's token ids (or text, with `--no-token-ids`) compared position by position
  with a reference run; reports exact requests, equal positions and the first mismatch. Coral never claims tokens
  equal to vLLM's (`docs/guarantee/05g-what-is-not-claimed.md`), so a mismatch is a measurement to read, not a failure by itself, unless you
  pass `--strict`.
- Errors: a refusal (HTTP status other than 200), a streamed `error` event, a stream that ends without
  `data: [DONE]`, a timeout or a connection failure counts as an error and is kept in the run file, never dropped.
  The summary counts each kind (`error_kinds`: http, stream, incomplete, timeout, transport), streams the server
  ended with `finish_reason` abort or cancelled (`cancelled`), and good streams shorter than `max_tokens`
  (`short_outputs`; with `ignore_eos` there should be none).

Output tokens come from the final `usage` event (`stream_options.include_usage`), else from the streamed
`token_ids`, else from the count of non-empty text events. Each request is sent with `temperature: 0`,
`ignore_eos: true` and `return_token_ids: true` (turn the last two off with `--no-ignore-eos`, `--no-token-ids`).

Coral's servers write each token as its own server-sent event the step it is decoded, so TTFT and TPOT here are
per token, as for vLLM.

## Workloads

A workload is JSON Lines, one request per line: `id`, `session`, `turn`, `prompt` (text or a list of token ids),
`max_tokens`, and optionally `arrival_s` (the session's start, seconds), `delay_s` (wait before this turn, after the
previous one finishes), `model` and `extra` (merged into the body). `gen` writes one; `run_scenario.sh` writes it
once per output directory, so every server replays the same file.

**Synthetic, text** (`multi_turn`, scenarios 1 to 5): multi-turn sessions from the scenario's seed. Turn k's prompt
is turn k-1's prompt, a fixed synthetic assistant reply, and new user text; all sessions share a system-prompt
prefix. Scenario 1 is 48 sessions and 297 rounds, the shape of the pinned chat file below (48 sessions, 303 rounds).

**Synthetic, coding agent** (`coding_agent`, scenarios 6 and 7): length plans shaped like request-factory's: a
shared system prompt (2,048 or 4,096 tokens), a large first turn (repository context), short later turns (diffs,
tool output) that reuse the whole previous context, a think time before each later turn, Poisson session arrivals,
and sessions that end before passing the context limit (16,384 or 32,768 tokens).

**Traces** (`--trace FILE`, or `TRACE=` / `RF_CMD=` to `run_scenario.sh`):

| Source | Format | Read as |
|---|---|---|
| request-factory | `text-generation-session-execution-v2` CSV, its `plan.json` | lengths, session arrival (`arrival_time_ms`), tool wait |
| request-factory | `session-rounds-v2` CSV (also TraceLab's CSV export) | lengths and tool wait; no arrivals |
| request-factory | `text-generation-independent` CSV (`id,arrival_time,input_len,output_len`, ms) | one-turn sessions with arrivals |
| TraceLab | round JSONL (`prefix_tokens`, `newly_append_tokens`, `output_tokens`, `tools`) | lengths; tool wait = summed `tool_wall_latency_ms` after the round |
| ours | JSON Lines above | as written |

`tool_wait_after_ms` becomes the next turn's `delay_s`. TraceLab records no arrival timeline, so its sessions have
no arrival unless you pass `--tracelab-arrivals` (each session's recorded start) or `--arrival-rate`.
`--max-context-tokens N` ends a session before its first turn whose prompt plus `max_tokens` exceeds N.

**The chat file that the evaluation replays** is made up, not recorded: request-factory's `examples/multi_session_large.csv`, which names no
source and whose lengths and waits are spread evenly. It was taken for a sample of TraceLab, and the names of the pin and of the variables
still say so. It is pinned, not committed: `traces/tracelab.pin.json` records its sha256, size and
counts (48 sessions, 303 rounds, 58,678 output tokens, 939,365 of 1,150,397 prompt tokens a reusable prefix: 81.7%),
plus the sha256 of the text pool request-factory's `session_runner` reads with it. Stage the file and pass its path:

```
python3 bench_openai.py pin --pin traces/tracelab.pin.json --trace "$TRACELAB_TRACE" [--corpus "$TRACELAB_CORPUS"]
python3 bench_openai.py run --trace "$TRACELAB_TRACE" --trace-pin traces/tracelab.pin.json --base-url URL \
  --label coral --model M -c 8 --strict --out r.json
```

`pin` prints the trace's counts and exits 0 only for the pinned files, else 2 naming the first difference.
`gen` and `run` with `--trace-pin` refuse the same way before sending a request, refuse `--limit` and any
`--max-context-tokens` that would drop a request, and record the pin in the run file (`trace`). Every session arrives
at t = 0 and holds one of the c slots across its rounds, as `session_runner --max-concurrency c` does.

### Prompts: text or token ids

`--prompt-mode auto|text|token_ids`. Traces and coding-agent scenarios give lengths, not text. `gen` builds the
prompts once: per session, a turn's prompt is the first `prefix_len` units of the session's context followed by
`input_len` fresh units, and the context then grows by `max_tokens` fresh units standing in for the reply. A round-0
prefix comes from one stream all sessions share, the way a coding agent's system prompt and tool definitions are
shared. In `token_ids` mode (the default for lengths) a unit is a token id drawn from `--token-range` (1000 to
30000, below every target model's vocabulary size) or walked from `--token-pool` (a JSON list, e.g. a tokenized
corpus), so lengths are exact and every server gets identical ids. In `text` mode a unit is a common English word
that most tokenizers read as one token, so lengths are close but not exact.

Two differences from request-factory: the stand-in reply is synthetic, not the server's real output, so prompts
never depend on which server ran (that keeps token parity per request and the comparison fair); and the units are
not drawn from a text corpus unless you pass `--token-pool`.

A text workload (scenarios 1 to 5) can be sent as token ids with `--prompt-mode token_ids --tokenize-url URL`,
which tokenizes each prompt once through a vLLM server's `/tokenize` (with special tokens, as `/v1/completions`
does for text). Use it when Coral takes token ids only, or to give both servers identical ids. Token-id prompts
cannot be sent in `text` mode; the client refuses rather than guessing a detokenization.

### Arrivals

Without arrival times, a run is closed loop: `c` workers, each takes the next session and sends its turns in order.
With arrival times (from the trace or the scenario, or `--arrival-rate R` Poisson sessions per second), a run is
open loop: each session starts at its arrival time and holds one of `c` slots (`-c 0` = unlimited) across all its
turns and waits, as request-factory does. A session that finds no free slot waits; that wait is `admit_wait_s` on
its first turn and `admit_wait_ms` in the summary, and is not part of TTFT. `--time-scale 0.1` replays arrivals and
waits 10x faster; `--saturate` ignores arrival times.

Every run file records the workload's digest; `compare` warns when runs used different workloads.

## Scenarios

| Id | What | Configs (concurrency) | Coral today |
|---|---|---|---|
| `s1-agent-prefix` | Coding-agent multi-turn trace, shared prefixes | DeepSeek-V2-Lite, Gemma 3 27B on H100 (1, 8, 32) | served |
| `s2-qwen36-fp8-mtp` | Qwen3.6-35B-A3B FP8, MTP k = 0 vs k = 3 | H100 (1, 4, 8) | served |
| `s3-cross-vendor` | Gemma 3 27B on H100 and 2x MI210 TP2; Llama 3.1 8B on MI210 TP1/TP2 | (1, 8) | served |
| `s4-pd-offload` | Disaggregated prefill/decode; tiered KV offload (long prompts, think time) | 1P1D, CPU KV tier (1, 8, 32) | not yet: vLLM baseline only |
| `s5-lora-json` | Four LoRA adapters (one per session); JSON-schema constrained output | Llama 3.1 8B on H100 (1, 8, 32) | not yet: vLLM baseline only |
| `s6-tracelab-coding-agent` | Synthetic coding agent shaped like TraceLab (not the trace; see above), token-id prompts, 0.5 sessions/s, shared 2k prefix, up to 16k context | DeepSeek-V2-Lite, Qwen3.6 FP8 k = 0 / 3 on H100 (8, 32) | served models; over-limit requests count as errors |
| `s7-long-context-32k` | Coding agent, shared 4k prefix, up to 32k context | Qwen3.6 FP8 on H100 (4, 16) | depends on each engine's context limit |
| `s8-inferencex-256` | Fixed lengths, 256 prompt + 256 output tokens, closed loop | DeepSeek-V2-Lite, Qwen3.6 FP8 k = 0 / 3, Gemma 3 27B on H100 (1 to 32) | served |
| `s9-coding-agent-1k` | Coding agent within 1k context, shared 256-token prefix, Poisson arrivals | Gemma 3 27B on H100 (8, 32) | served |
| `s10-draft-model` | Draft-model speculative decoding, k = 0 vs k = 4, greedy and seeded sampling: Llama 3.1 8B with a 3.2 1B draft; Gemma 3 27B with a Gemma 3 4B draft (`draft_model/run_vllm.sh`) | H100 (1, 16) | not yet: vLLM baseline only; [results](results/draft-model-h100.md) |

Server-side settings (MTP flags, LoRA modules, the scenario 5 JSON constraint) are in each scenario's notes in
`scenarios.json`. For P/D, point `BASE_URL` at the router; the client does not change.

## Running

```
# vLLM first: its runs become the parity reference for the Coral runs that follow in the same directory.
bash run_scenario.sh s6-tracelab-coding-agent qwen36-fp8-h100-k0 vllm  http://127.0.0.1:8001 out/s6
bash run_scenario.sh s6-tracelab-coding-agent qwen36-fp8-h100-k0 coral http://127.0.0.1:8000 out/s6
# -> out/s6/qwen36-fp8-h100-k0.md: one row per server and c, then per c a side-by-side table
#    (tok/s, req/s, TTFT and TPOT p50/p95/p99, E2E, errors, cancelled, short outputs, token parity; ratio to vLLM)

TRACE=session_execution_v2.csv TIME_SCALE=0.1 bash run_scenario.sh s6-tracelab-coding-agent ...  # another trace
TRACE=round_trace.jsonl ARRIVAL_RATE=0.5 MAX_CONTEXT=32768 bash run_scenario.sh ...              # TraceLab rounds
PROMPT_MODE=token_ids TOKENIZE_URL=http://127.0.0.1:8001 bash run_scenario.sh s1-agent-prefix ... # text -> ids
LIMIT=8 bash run_scenario.sh ...                       # smoke run: first 8 requests
python3 bench_openai.py gen --scenario s7-long-context-32k --out w.jsonl
python3 bench_openai.py run --trace w.jsonl --base-url URL --label coral -c 16 --out r.json
python3 bench_openai.py compare out/s6/*.json --md table.md
python3 -m unittest tests/hardware/bench/test_bench.py   # self-test, from the repo root
# Package smoke, before serving Gemma 3 27B or DeepSeek-V2-Lite: their tokenizer and chat-template goldens, whose
# upstream files are not committed (licenses), against the snapshots the packages were imported from.
CORAL_HF_GEMMA3_DIR=<snapshot> CORAL_HF_DEEPSEEK_V2_LITE_DIR=<snapshot> cargo test -p coral-openai-goldens --test text -- --ignored
```

### One server per concurrency

The levels of a scenario send the same requests. On one server with a prefix cache, a level then finds an earlier
level's prompts cached and skips their prefill. So a comparison starts a fresh server for each concurrency:
`repro/` and `abba.py` do. `run_scenario.sh`
uses the one server it is given (`CS=8 bash run_scenario.sh ...` runs one level). The
result table's `cached / prompt tokens` column shows any reuse, if the server was started to report it ("Prefix hits", above).

### Warm-up

Before measuring, `run` sends a discarded warm-up pass at the measured concurrency. By default it is two requests per slot; `--warmup N` sets the count and `--warmup 0` turns it off.
- **Shapes.** Each warm-up request has a measured request's prompt length and `max_tokens`. So a server that compiles
  kernels per batch shape (vLLM JIT-compiles `fused_moe` per shape) compiles during the warm-up, not inside the
  measured window. A one-at-a-time warm-up warms only single-request shapes, and at c=2..32 vLLM's compiles then
  landed in the measured TTFT.
- **Prompts.** The prompts come from a seeded generator (`--warmup-seed`), never from the measured workload: token ids,
  or words of random letters for a text prompt. A warm-up that shares a prefix of 16 or more tokens (words, for text) with a
  measured request is refused, naming the pair. Warming up with the measured trace's own first requests
  (`--limit 4`) leaves their prompt KV cached, in vLLM's prefix cache or in Coral's.
  The measured requests with those prompts then run with no prefill in their TTFT, and their tokens depend on the
  warm-up's timing and batching.
- **Record.** The run file records the warm-up under `warmup` (count, concurrency, seed, longest shared prefix), and
  the output header states it.

### Output tripwire

Coral's tokens are not claimed equal to vLLM's, but a numeric regression shows up first where vLLM is sure of its
token. The tripwire is a cheap check of that, one token per position:

- `tripwire-ref` runs against a vLLM server. For each request it finds the first position where vLLM's greedy output
  and a Coral run file differ. There it records the context (prompt plus vLLM's own prefix), vLLM's top 20
  candidates with their log-probabilities (plus Coral's token and vLLM's own greedy token when outside them), the
  margin of vLLM's top-1 over its second, and how far below vLLM's top-1 Coral's token and vLLM's own token were.
  X is the larger of the largest Coral gap and the largest gap of vLLM's own token over the positions not excluded,
  rounded up to 0.01 nats: vLLM must pass its own tripwire, so where vLLM generated a token below its own top-1, X
  rises to cover it rather than dropping the position. The file records both parts (`x_run_nats`, `x_ref_nats`). A
  position is excluded only by name, with its reason recorded in the file, and is then never checked by `tripwire`;
  keep exclusions for genuine cases such as a repetition loop where vLLM's decode and prefill disagree by many nats.
  It refuses when the run file was made from another workload, when a run or vLLM token's logprob is missing, when
  X is over the cap (`--max-x`, default 1.25 nats; the message names the part and the position that set X, so a
  reference position where vLLM disagrees with itself by many nats is excluded by name instead of loosening every
  check), and when the 20 candidates kept do not reach X below top-1 (so every token within X is in the file).
- `tripwire` runs against any server: at each position not excluded it sends the context with `max_tokens` 1 and,
  for a gate file, fails (exit 1) unless the greedy token is within X nats of vLLM's top-1 there (a report-only file
  prints the same table and exits 0; see [The gate prompts](#the-gate-prompts-real64)).

`tripwire/qwen36_s8.json` covers the first 8 requests of scenario `s8-inferencex-256` (256-token prompts, 256
output tokens, c=1; workload digest `e494b3ae1067f0d0`) against vLLM 0.34.0 on the official
`Qwen/Qwen3.6-35B-A3B-FP8` checkpoint. X is 1.25 nats. Two positions are excluded, each with its reason in the file:
both sit inside a long repetition of one token, where vLLM's own decode at one of them generated a token 16 nats
below its prefill top-1. Against a Qwen3.6 server on one H100:

```
python3 bench_openai.py tripwire --ref tripwire/qwen36_s8.json --base-url http://127.0.0.1:8000
```

To regenerate the file, run Coral on the same workload (`run --scenario s8-inferencex-256 --limit 8 --out
coral.json ...`), start vLLM with `--max-logprobs 20`, and run `tripwire-ref --scenario s8-inferencex-256 --limit 8
--run coral.json --base-url VLLM_URL --model Qwen3.6-35B-A3B-FP8 --exclude ID=reason --out tripwire/qwen36_s8.json`.

#### The gate prompts: real64

The tripwire is a pass/fail gate only where the model is sure of its next token; elsewhere precision alone moves the
answer by more than X. The s8 prompts are random token ids with no BOS, which leave some models unsure (over s8's
first 16 requests HF's bf16 Gemma 3 27B puts its fp32 copy's greedy token up to 6.75 nats below its own top-1; on
real64, at most 0.25). So the gate runs on `prompts/real64.jsonl`: 64
natural-text prompts written for this project (the 21 of the `hf21` set, `tests/hardware/bench/reference`, plus 43 more: prose, code, math,
dialogue, lists, and French, German, Spanish and Japanese text), so no license question. They go out as token ids
through the reference vLLM's `/tokenize` with special tokens, so every server gets the same ids, each starting with
BOS. One tripwire file per model, `tripwire/<model>_real64.json`:

```
python3 bench_openai.py run --trace prompts/real64.jsonl --prompt-mode token_ids --tokenize-url VLLM_URL \
    --model MODEL --base-url CORAL_URL --label coral --no-events --out coral-real64.json
python3 tripwire/conditioning.py --model HF_DIR --trace prompts/real64.jsonl --out spread.json   # fp32 + bf16 copies
python3 bench_openai.py tripwire-ref --trace prompts/real64.jsonl --prompt-mode token_ids --tokenize-url VLLM_URL \
    --run coral-real64.json --base-url VLLM_URL --model MODEL --engine "vLLM X.Y" --conditioning spread.json \
    --out tripwire/MODEL_real64.json
python3 bench_openai.py tripwire --ref tripwire/MODEL_real64.json --base-url SERVER_URL   # the gate: exit 1 fails
```

The MI210 files were made against vLLM 0.35.0 (ROCm image) at TP2 on two MI210s, with the checked run from the
MI210 programs' legacy harness at main 3c254affa9fe (then coral-serve's kernels, and coral-serve's tokens equalled its
tokens on s8, 64 of 64): Llama 3.1 8B, X = 0.50 nats over 47 positions, none excluded, a gate (spread 0.125 nats); Gemma 3 27B,
X = 0.25 over 35, none excluded, a gate (Gemma's spread 0.25 nats, measured with HF transformers on H100: the spread is
the model's on these prompts, so it holds for every device).

vLLM runs with `--max-logprobs 20`. **Gate status is per model, from evidence.** `tripwire-ref --conditioning
spread.json` takes `tripwire/conditioning.py`'s output for that model on the same prompts; the file is a pass/fail
gate (`"gate": true`) only when the largest bf16-vs-fp32 gap at a first difference is at most 0.5 nats
(`MAX_GATE_SPREAD`). Past that, or without the evidence, the file records why and `tripwire` checks it report only:
the same table, exit 0. A file with no status (the s8 one) is report only too.
`tripwire --report-only` forces that for any file.

How well-conditioned the set is, measured with `tripwire/conditioning.py` (the fp32 model writes each greedy
continuation, end-of-sequence included as vLLM's `ignore_eos` writes it; the bf16 model reads it; per request the gap
below bf16's top-1 of fp32's token at the first position where they differ):

| Model (HF transformers, MI210) | Prompts | bf16 top-1 differs somewhere | Largest gap at the first difference | Largest gap anywhere |
|---|---|---|---|---|
| Llama 3.1 8B | real64, 64 requests x 128 tokens | 41 of 64 | 0.125 nats | 0.125 nats |
| Llama 3.1 8B | s8, first 16 requests x 128 tokens | 2 of 16 | 0.031 nats | 0.031 nats |

On real64 every difference is a near tie (0.125 nats is one step of a bf16 logit near 20), far under the 1.25-nat cap.
Llama is a proxy: it is also calm on s8, so the s8 problem is model-dependent (Gemma 3's 6.75 nats above); the larger
models' real64 spread is measured the same way (one model at a time; `--fp32-device 0,1 --bf16-device 0,1` splits a
large one over two GPUs: fp32 Gemma 3 27B is about 108 GB), and each model's file is a gate only once its own spread is
in.

The workload file is reused when it exists: delete `OUTDIR/workload*.jsonl` after changing the scenario or the
trace settings. Long-context scenarios write large files (scenario 6: about 16 MB of token ids).

Start vLLM with `--host 127.0.0.1` (without `--host`, it binds every interface). For remote clients, keep it on
`127.0.0.1` and tunnel from the client: `ssh -L 8001:127.0.0.1:8001 SERVER_MACHINE` (8001 is the port of
`draft_model/run_vllm.sh` unless `PORT` names another). vLLM's `--api-key` does not protect every path and does not
replace binding to `127.0.0.1`. The pinned vLLM 0.34.0 packages match the published results and include known
vulnerabilities; never run `transformers serve` from that environment.

`OPENAI_API_KEY`, if set, is sent as a bearer token. Run files hold per-request records (TTFT, TPOT, inter-token
gaps, token ids, usage, errors), the summary and the parity report; keep them with the results, not in git.
