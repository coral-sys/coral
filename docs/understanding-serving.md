# Understanding Coral's serving specification

This page explains Coral's serving specification for systems engineers, as a companion to the formal definitions in [serving-specification.md](serving-specification.md).

## Why output equality is neither necessary nor sufficient for a faithful server

Checking an LLM server by comparing its output against a reference run fails in both directions:

- **Not necessary.** A faithful server can legally emit different tokens when a reduction is split across GPUs, batch size changes, floating-point rounding tips a near-tie between top tokens, or sampling uses another RNG seed.
- **Not sufficient.** A broken server with a wrong KV-cache page mapping, a dropped prompt segment, or leaked state from another request can still emit a token sequence that the model could have produced on the full input. That stream is permitted; the server is still wrong.

Faithful serving therefore needs two things:

1. **A stream specification**, answering: *is there a valid explanation of what the client received under the server's fixed model, rewrite, decode rule, and this request's own inputs and seed?*
2. **An execution proof**, answering: *did the server actually compute those outputs by running that rewritten graph on this request's own inputs and retained state?*

## How the specification works

### 1. Session and request bindings

When a session opens, the server fixes the reference model, the decode rules, and **one** rewrite of the model shared by all clients. Two deployments running different rewrites of the same model may produce different valid outputs, but answers across one session that no single rewrite of the model allows together (or an answer of another model that this model cannot produce) are excluded.

For each request, the decode rule checks admission and binds the response to the request's own inputs and **one** RNG seed across all outputs. If the request pins a seed, every output must be explained under that seed; if unpinned, the server may choose one seed, and any response that no single seed explains is excluded. Under continuous batching, these bindings stay attached to the request even as its row moves across batch slots between steps or reuses KV-cache state from a shared prefix.

Formally: `admits`, `seed`, and `explains` in [serving-specification.md](serving-specification.md#interface); the rewrite is part of the interpretation they are read in, fixed when the server opens. The optional model-only corollary states the single-rewrite property across a session without naming the deployment ([optional corollary](serving-specification.md#an-optional-corollary-a-sessions-answers-by-the-model-alone)).

### 2. Outputs, chunks, and stream states

The specification separates three layers: the sequence of logical model outputs (each well-formed and explained under the request's seed), the full logical response (how the decode rule cuts those outputs into chunks and sets a `done` flag), and the observed client stream (chunks plus at most one final end event carrying `done: true` or `done: false`).

What the client has read so far must be a prefix of an allowed full response (matching each chunk in every field). A stream counts as answered as soon as it contains at least one chunk (even one with no tokens) or `done: true`. Under Coral's token rule, every output token (including a stop token) is emitted with none after a stop token and no more than requested, and `done: true` holds exactly when the last emitted token is a stop token or the requested token limit is reached.

Rows with chunks assume an admitted request and chunks cut from explained outputs, else the stream is excluded; what is complete is said by Coral's token rule.

| Observed stream state | Permitted? | Reason |
| --- | --- | --- |
| Nothing read yet | Permitted (always) | Valid empty prefix; unanswered (permitted even if the request is not admitted). |
| Interrupted end (`done: false`), no chunks | Permitted (always) | Unanswered (permitted even if not admitted). |
| Chunks, no end yet | Permitted (always, if the chunks begin an allowed response) | Valid prefix of an allowed response while streaming. |
| Partial chunks, then interrupted end (`done: false`) | Permitted (token rule) | Answered (request admitted, chunks explained); unfinished because neither a stop token nor the token limit was reached (e.g., stream cut off or cancelled). |
| Complete chunks (stop token or token limit reached), then finished end (`done: true`) | Permitted (token rule) | Matches the token rule's cut and completion condition. |
| Complete chunks, then interrupted end (`done: false`) | Excluded (token rule) | Under Coral's token rule, a complete response must end with `done: true`. |
| Partial chunks, then finished end (`done: true`) | Excluded (token rule) | Under Coral's token rule, claims completion before a stop token or the token limit. |
| Finished end (`done: true`), no chunks | Excluded (token rule) | Counts as answered; Coral's token rule excludes zero-chunk completion (other rules may permit it if admitted). |
| Any event after an end event | Excluded (always) | Violates the stream prefix guard regardless of admission. |

Formally: `Event`, `Response`, `prefix`, `answered`, and `answer_allowed` in [serving-specification.md](serving-specification.md#interface).

### 3. Token order and hidden outputs

Every emitted token position in the response must map to an in-bounds token position in the model outputs with the same token ID, in strictly increasing order (by output index, then token offset). Reversed, duplicated-position, or invented tokens are excluded whenever no explained sequence of model outputs contains those tokens in that order.

In speculative decoding, a refused draft is not a model output at all and appears nowhere; each accepted token is an ordinary output. Hidden outputs arise with a block decode rule that refines a block of tokens across rounds, emits whole blocks in round order and may omit intermediate rounds, and sets `done: true` when the final round's block is sent. Which rounds may be omitted is fixed solely by the decode rule; every output, shown or hidden, must still be explained under the request's seed.

Formally: `ordered_tokens` and `allowed_by` in [serving-specification.md](serving-specification.md#interface).

## Engineering contrast: rounding near a tie vs. a wrong page mapping

Consider two causes of a changed output token under continuous batching: (a) a floating-point rounding shift near a top-token tie caused by a two-GPU reduction or a different batch size, and (b) a page table bug that maps the wrong KV-cache page for a request.

- **External view:** both can look identical from the client's stream, and either can still produce fluent text.
- **Why (a) is permitted:** as long as the rounded operator results stay within the reader's rounding limit for the session's fixed rewrite, the resulting token is an explained output of the model on this request's own inputs.
- **What excludes (b):** the stream specification excludes (b) only where the model could not have given that text for this request. In every other case Coral's execution proof does: each retained KV-cache entry that a step is given as an input was written by a step that took in the same tokens at the same places, of this request or, for a shared prefix, of another one.
- **Assumptions relied on:** (a) relies on the operator's numerical contract under the chosen rounding limit; (b) is ruled out by the proof about the host's page tables, which assumes the kernels' memory contracts, that a kernel keeps the items of one batch apart, and the GPU, driver, and host assumptions.

## Implications

- **Comparison testing is incomplete.** Matching a reference run does not clear a server of internal state or routing bugs, and differing from a reference run does not by itself prove a bug.
- **What is proved are two facts.** First, the rewrite preserves the reference model's values under exact arithmetic, independent of any run. Second, under the kernel contracts and the stated GPU, driver, and host assumptions, the server runs that rewritten graph faithfully on each request's own inputs. Neither fact states a numeric error bound between rounded and exact numbers ([What it proves](serving-specification.md#what-it-proves)).
- **Rounding limits are reader-supplied.** Coral's operator library sets no numeric limit on rounding (any result of the right length passes by the library alone). The claim holds for every stricter limit that fits the session, and then an output counts only where no kernel missed that limit, which no part of the server can see.
- **Per-output vs. whole-response coverage.** Coral's execution claim is output by output: if a kernel faults (missing or non-finite value) or misses its contract, outputs computed from it are tainted while clean outputs keep their explanations. The whole-response statement is proved only where **no** output of the response is tainted, including hidden rounds and outputs after what the client has read so far; clean chunks do not prove a hidden output was untainted ([What it does not claim](serving-specification.md#what-it-does-not-claim)).
- **No determinism or liveness guarantee.** Two runs are not promised to give equal numbers. Two rewrites, such as those for one GPU and for two, are not even promised to permit the same answers. Because empty and interrupted-empty streams are always permitted, there is no promise that an answer arrives or arrives on time.
