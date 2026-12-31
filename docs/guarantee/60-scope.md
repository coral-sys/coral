## 6. Out of scope

Each item is outside the statement by requirement, not by omission.

| Not claimed | Why |
| --- | --- |
| Progress, completion, fairness, latency, throughput, deadlock freedom | Safety only (requirement 3). An engine that never answers satisfies the claim; speed is measured (below). |
| Numerical closeness to any evaluation (exact, FP32, BF16, another engine) | Numerics enter only through `ρ` (requirement 1, 2.5). No kernel has to be tested before it is served; the page of each served target says whether its model as a whole was compared with a reference of higher precision, on test builds, and whether it passed ([What is not claimed](05g-what-is-not-claimed.md)). |
| Bit equality with any run; determinism; batch invariance; reproducibility across runs | Excluded by requirement 1. Two runs may stream different tokens, each claimed. |
| Fidelity of the reference graph to its authors' implementation | Trusted (REF), not proved. A comparison made before the present graph was written is not repeated on it yet (5.1). |
| Text: tokenization, detokenization, text stop strings, stripping stop tokens, chat templates, wire framing | Outside the boundary (requirement 3); the adapter that frames the bytes is trusted under IO (5.1). A front end applying them is a transform of the claimed token stream, trusted like tokenization. The OpenAI frontend (`coral-frontend-openai`, plain Rust, covered by tests only) does this: it leaves the text of a stop token out of the reply unless the request sets `include_stop_str_in_output`. It looks for the request's stop strings in the text. A match ends the reply at once with `finish_reason` `stop` and names the string, whatever end the engine gives the request later; tokens after the match are not sent. A stop string that the text held back at the end completes is named too, if the request ended as `Done` (`server/frontends/openai/src/render/finish.rs`). A stop string is named only if its index is inside the request's stop list, else `null` (`push_fin`, tested by `a_stop_string_finish_names_the_string_inside_the_list_only`). The claim's request carries no stop strings, so the claim says nothing about them. |
| Which allowed token a sampled request gets, and how likely each is | The rule says which tokens are allowed (2.3). That the pick follows the seed, and that the random bits are good enough, is not claimed. |
| Silent data corruption and kernels that violate their relations while reporting success | A wrong finite result of a call that kept to its bytes takes the claim from the tokens computed from it (5.2). Any other falsifies K or T-observe, and the claim says nothing about such a run (5.1). |
| Timing and other side channels between requests; confidentiality | Requirement 2 gives value isolation (each token is explained by its own history), not information-flow security. |
| Behaviour under a malicious operator or a compromised platform | Outside the trust base. |
| Which request is served when, or that a request is served | Scheduling is invisible (requirement 1); no ordering or priority is claimed. |

**Measured, not claimed: speed.** No part of the guarantee rests on speed. Served builds were run against vLLM 0.34.0 on MI210s on 26 and 29 December 2026. The rows of 29 December are of recorded coding sessions with the words of public software agents; no server was told an answer's length, and both guess tokens. Those of 26 December are of one made-up chat file, an example of the load generator request-factory, **every request told both servers how long its answer would be**, which real clients do not, and vLLM did not guess. A ratio over 1 means that Coral is better, and *judged* means pairs of passes by a rule fixed before them:

| Model, MI210s, requests at once | Tokens a second | Time a token | First token | |
| --- | --- | --- | --- | --- |
| Llama 3.1 8B, two, 1, 3, 8, 12, 24 and 32; 29 December | 1.145, 1.290, 1.344, 1.407, 1.488, 1.485 | 1.385, 1.786, 1.649, 1.713, 1.720, 1.707 | 1.521, 1.551, 1.413, 1.487, 1.417, 1.327 | main at 396f680f judged faster at each against saved runs of vLLM. At 1 user at least 1.02. Nine of ten first tokens are there after 5.7 s at 24 and 8.4 at 32, vLLM's after 4.4 and 5.5; 95 of 100 after 12.4 and 16.5, vLLM's after 16.4 and 20.0. vLLM had not its best settings: worth 1.046 to it at 32, not compared at 1, 8 and 24 |
| Llama 3.1 8B, one, 32 | 1.013 | 1.024 | 1.161 | judged ahead of the graph sizes that vLLM chooses by itself; another start line gives it 1.9 % more tokens a second there, and nothing says that Coral is ahead of that |
| Llama 3.1 8B, one, 8 | 1.012 | 1.003 | 1.118 | judged, **not passed**: the time a token scatters too much to say that it is level |
| Gemma 3 27B, text, two, 12 with 24 chats; 29 December | 1.228 | 1.222 | 1.110 | main at 34212dd1 **not shown**: more short questions of ours waited over 3 s than of vLLM's. The test moved Coral's memory away from the cards, which the server does not do by itself |
| Gemma 3 27B, text, two, 1, 3, 8, 12, 24 and 32; 29 December | 1.140, 1.158, 1.232, 1.237, 1.271, 1.312 | 1.135, 1.145, 1.288, 1.172, 1.054, 1.174 | 1.199, 1.215, 1.247, 1.476, 1.635, 2.627 | main at 34212dd1 judged faster at each, up to 24 users against saved runs of vLLM. The time a token is not shown at 3 and 24, and at 12 only to be at most 5 % slower. In the rows of 29 December the first token is counted to the same one on both sides, in the other rows by each server's first packet |

**The answers behind the rows of 26 December are no real text:** one made-up line of code that repeats; the weights are those of the base model, which was not trained to answer. vLLM 0.34.0 can guess the next tokens from text that repeats (`ngram`, `suffix`), for any model, and is much faster there with it. Those rows compare two servers that do not guess.
The two servers did not run on the same ROCm: Coral on its pinned files of ROCm 10.2.0 and, on two MI210s, RCCL of ROCm 7.2.0; vLLM on the ROCm 10.0 of its
official image. The spread, the builds and the jobs are in `engines/llama31/mi210/SPEED.md` and `engines/gemma3/mi210/SPEED.md`.

An instance may cover less than the specification expresses (for example only
greedy decoding, refusing other settings at receive). That narrows the
admitted requests `Adm`, not the statement.
