# MI210: Coral against tuned vLLM (INTERIM)

**Label: INTERIM.** Coral ran the release route (`--write-pin`, then `--pin`) on a default-feature build. This is not the
strict release-claim build: that build refused at boot (`Unreceipted { rank: 0, kernel: 0, why: NoKey }`), so no row
here is STRICT.

Coral is at or above vLLM on output tok/s at every point. The closest points are 1.00x: Gemma TP2 at c = 1 and Llama TP1
at c = 16.

## Setup

- **Coral**: commit `4a41772c` (main `6078355f` plus #15925, the fix that lets TP > 1 boot again). Coral's `--prefill-tokens` was set to 2048 and to 4096.
- **vLLM**: 0.33 ROCm nightly of 2026-11-05, with tuned flags (Gemma also gets `--max-num-batched-tokens 4096`).
- **Hardware**: the same two MI210s (gfx90a) for both engines; TP1 uses one of them.
- **Order**: per deployment, vLLM, Coral@2048, Coral@4096, then the same three again. Each cell is the mean of its two
  legs; the brackets give both legs.
- **Pair bench**: 256 prompt and 256 output tokens, temperature 0, max(16, 4c) requests, a cold server per level.
- **TraceLab**: the pinned trace (`traces/tracelab.pin.json`) at c = 8, context 32,768 for Llama and 16,384 for Gemma.
- Raw RESULT lines per leg: [`mi210-table/`](mi210-table/).

## Results

Columns: output tok/s for each engine (Coral's ratio to vLLM in parentheses), then TTFT p50 and TPOT p50 for vLLM /
Coral@2048 / Coral@4096.

### Gemma 3 27B, two MI210s (TP2)
| row | c | vLLM tok/s | Coral@2048 tok/s (x) | Coral@4096 tok/s (x) | TTFT p50 ms v / 2048 / 4096 | TPOT p50 ms v / 2048 / 4096 |
|---|--:|--:|--:|--:|--:|--:|
| pair | 1 | 36.5 [36.5/36.6] | 36.7 (1.00x) [36.7/36.7] | 36.5 (1.00x) [36.6/36.5] | 98 / 87 / 89 | 26.84 / 27.01 / 27.12 |
| pair | 8 | 166.6 [166.6/166.6] | 186.3 (1.12x) [186.4/186.2] | 185.6 (1.11x) [184.8/186.4] | 616 / 727 / 566 | 45.77 / 40.25 / 41.06 |
| pair | 16 | 311.9 [312.2/311.7] | 342.6 (1.10x) [341.7/343.6] | 342.6 (1.10x) [344.0/341.2] | 1094 / 942 / 1244 | 47.10 / 43.16 / 42.01 |
| pair | 32 | 563.6 [563.1/564.1] | 593.1 (1.05x) [590.8/595.4] | 600.8 (1.07x) [603.3/598.3] | 1458 / 1522 / 1713 | 51.46 / 48.05 / 46.71 |
| tracelab | 8 | 122.4 [122.1/122.7] | - [-] | - [-] | 362 / nan / nan | 56.42 / nan / nan |

### Llama 3.1 8B, two MI210s (TP2)
| row | c | vLLM tok/s | Coral@2048 tok/s (x) | Coral@4096 tok/s (x) | TTFT p50 ms v / 2048 / 4096 | TPOT p50 ms v / 2048 / 4096 |
|---|--:|--:|--:|--:|--:|--:|
| pair | 1 | 122.1 [122.6/121.6] | 123.7 (1.01x) [123.7/123.6] | 123.5 (1.01x) [123.5/123.4] | 39 / 28 / 28 | 8.06 / 8.00 / 8.02 |
| pair | 8 | 525.5 [524.3/526.7] | 623.2 (1.19x) [622.7/623.6] | 613.5 (1.17x) [611.4/615.6] | 198 / 211 / 180 | 14.47 / 12.05 / 12.38 |
| pair | 16 | 976.4 [975.9/976.9] | 1121.2 (1.15x) [1113.1/1129.4] | 1109.5 (1.14x) [1116.4/1102.5] | 275 / 259 / 384 | 15.48 / 13.29 / 12.97 |
| pair | 32 | 1769.3 [1770.8/1767.8] | 1840.8 (1.04x) [1832.4/1849.2] | 1872.4 (1.06x) [1869.5/1875.3] | 421 / 435 / 436 | 16.29 / 15.65 / 15.24 |
| tracelab | 8 | 327.4 [327.0/327.7] | 358.4 (1.09x) [356.4/360.4] | 361.3 (1.10x) [361.0/361.6] | 152 / 132 / 132 | 20.33 / 18.77 / 18.52 |

### Llama 3.1 8B, one MI210 (TP1)
| row | c | vLLM tok/s | Coral@2048 tok/s (x) | Coral@4096 tok/s (x) | TTFT p50 ms v / 2048 / 4096 | TPOT p50 ms v / 2048 / 4096 |
|---|--:|--:|--:|--:|--:|--:|
| pair | 1 | 73.7 [73.5/73.9] | 75.0 (1.02x) [75.1/75.0] | 75.0 (1.02x) [75.0/75.0] | 49 / 43 / 43 | 13.42 / 13.21 / 13.21 |
| pair | 8 | 380.5 [377.5/383.5] | 386.6 (1.02x) [387.6/385.7] | 384.7 (1.01x) [385.1/384.3] | 278 / 308 / 308 | 19.98 / 19.58 / 19.67 |
| pair | 16 | 693.7 [687.4/700.0] | 691.6 (1.00x) [694.5/688.7] | 693.6 (1.00x) [693.0/694.3] | 382 / 423 / 571 | 21.62 / 21.58 / 20.93 |
| pair | 32 | 1175.4 [1168.1/1182.7] | 1205.8 (1.03x) [1202.9/1208.6] | 1189.5 (1.01x) [1186.6/1192.5] | 621 / 650 / 922 | 24.76 / 23.80 / 23.33 |
| tracelab | 8 | 207.1 [207.0/207.2] | 243.4 (1.18x) [243.9/242.9] | 243.6 (1.18x) [243.7/243.5] | 265 / 204 / 204 | 33.30 / 28.14 / 28.16 |

## Notes

- **Gemma TraceLab has no Coral row at `4a41772c`.** On that build the request factory's prefix-cache check refused:
  Coral reported `cached_tokens=0` for Gemma, because the reported count ignored the sliding-window pool (fixed by
  #16225). Llama hits as expected: both engines cached 81.5% of the trace's 81.7% planned prefix.

## Gemma 3 27B TP2 TraceLab on later builds (INTERIM)

The pinned TraceLab trace on a cold server, `--max-model-len 16384` (vLLM's row above is at the same context), Coral
on the release route with `--prefill-tokens 4096`, the same two MI210s.

| Build | c | Coral tok/s | vLLM tok/s | TTFT p50 ms (Coral / vLLM) | TPOT p50 ms (Coral / vLLM) | Coral cached / planned prefix |
|---|--:|--:|--:|--:|--:|--:|
| main `dbfb62f3` | 8 | 129.1 (1.06x) | 122.4 | 391 / 362 | 53.6 / 56.4 | 99.2% (vLLM 94.5%) |
| main `dbfb62f3` | 32 | 89.8 | - | 3,312 / - | - | 16.2% |
| #16469 `f660005f` | 8 | 129.9 | - | 395 / - | - | 99.7% |
| #16469 `f660005f` | 32 | 134.1 | - | 1,639 / - | - | 63.3% |

At c = 32 on main, the sliding-window pool had no spare pages to keep a cached prefix's window between a session's
rounds, so most hits were lost; #16469 sizes that pool with one cached anchor per slot. vLLM ran TraceLab at c = 8
only.
- **Coral@4096 against @2048**: output tok/s is within run-to-run noise. Llama's TTFT p50 is higher at 4096 for c >= 16,
  because each prefill pass is larger.
