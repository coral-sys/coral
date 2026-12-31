# Development and contributor guide

Build, verify, and test Coral on any Linux amd64 CPU machine with Docker, or natively with the pinned Rust (`rust-toolchain.toml`) and Verus (`Cargo.toml`) toolchains. No GPU is required to build host crates, run unit tests, or verify Verus proofs.

For serving on GPUs, see [getting-started.md](getting-started.md). For how to run the Verus verification checks across the served roots, see [verification.md](verification.md).

## Development container

`.devcontainer/` defines a Linux amd64 image containing everything needed to build, lint, and verify Coral without a GPU: pinned Rust, pinned Verus with its solver, lint tools, and a C compiler. You need Docker 23 or newer, a checkout of this repository, and an internet connection for the first run.

Run this command in the checkout to build the image, install the lint tools, and verify `coral-collections`:

```sh
docker run --rm --user "$(id -u):$(id -g)" --env-file .devcontainer/caches.env \
  -v "$PWD:/workspaces/coral" -w /workspaces/coral \
  -v tools-of-coral:/cache/tools -v "target-of-coral-$(pwd | cksum | cut -d' ' -f1):/cache/target" \
  "$(docker build -q -f .devcontainer/Dockerfile .)" \
  .devcontainer/setup.sh cargo verus verify -p coral-collections
```

`docker build -q` prints nothing while it works. A fresh run ends with two lines `verification results:: N verified, 0 errors` (N above zero): the first is Verus's own library `vstd`, the second the crate. Asked again with nothing changed, Cargo proves nothing anew and prints no such line.

The first time took 6 and 10 minutes on two servers, the first with 16 processors. The image alone, with nothing cached, took 1 minute on one and 10 on the other. Programs took up to 2.0 GB of memory with 16 processors and 4.2 GB with 224, since more run at once. On disk are 1.5 GB of image, 0.5 GB of caches, and 0.2 GB of checkout; verifying more crates takes more of the caches. Fewer processors were not tried.

Replace the last line to run other checks:

- `cargo test -p coral-collections`
- `cargo clippy -p coral-collections --all-targets -- -D warnings`
- `tools/fmt_check.sh --all` (to format edited `.rs` files including code inside `verus!`, run `python3 tools/rust_form.py --write FILE...`)
- `tools/lint.sh --no-base --only strata,ast` (crate-layer and source-level lint rules)
- `bash` (with `docker run -it`) for a shell

In VS Code, install the **Dev Containers** extension, open the checkout, and choose **Dev Containers: Reopen in Container**. It builds the same image, installs the lint tools, and starts `rust-analyzer`.

- `.devcontainer/setup.sh` runs first each time. It writes `Cargo.lock` from `outside.lock` where there is none (git-ignored) and installs each lint tool once. It prints where they are: they are not on `PATH`, since `tools/lint.sh` and `tools/fmt_check.sh` find them directly.
- Files the container writes in the checkout belong to you. Caches live in two named volumes: `tools-of-coral` for every checkout, and one `target-of-coral-..` per checkout (`docker volume rm` deletes them). If you replace a checkout with files that have older timestamps, delete its `target-of-coral-..` volume too, since Cargo goes by file times.
- After a change to `rust-toolchain.toml`, the Verus release, or the Dockerfile, run the command again or choose **Rebuild Container**.
- The image is for amd64 alone. On an ARM computer (such as a Mac with Apple Silicon), Docker emulates amd64: that is slower, and nobody has tested it.
- After the first time, the container needs no network for a crate whose dependencies are downloaded (`docker run --network none`).
- It has no GPU, no CUDA, and no ROCm: it checks proofs, types, and CPU tests. No kernel runs in it, so it says nothing of a kernel's numbers or speed.
- Rust, Verus, the lint tools, and the base image are pinned. Ubuntu's own packages (the C compiler, git, Python) are those of the build date.
- The image has the Docker CLI for Coral's build machines. It gets no Docker socket, and nothing here needs one.

## Extending Coral with plugins

Coral separates its small verified core (`core/`, `graph/`, `plan/`, `runtime/`) from reusable plugins (`std/<kind>/`) and per-target applications (`engines/<model>/<device>/`). Models, operator families, algebraic rewrites, kernel catalogs, hardware backends, decode rules, weight formats, cache policies, and frontends plug in without editing Core or the Serving Engine (see [known defects](architecture.d/21-platform-and-ecosystem.md#11-platform-and-ecosystem) for the six current exceptions on `main`):

- Use [`coral-sdk`](../sdk/README.md) to build models, operators, plans, devices, or sessions outside this workspace.
- Use [`coral-std`](../std/README.md) for ready-made reference models, operators, split laws, number formats, and GPU drivers.
- See [`tests/external/README.md`](../tests/external/README.md) for standalone third-party plugin examples.

Before designing a new interface or plugin, check:

1. [Architecture and design rules](architecture.d/README.md), including [6.1 Naming](architecture.d/62-naming.md) and [7. Review guidance](architecture.d/70-review.md).
2. [6.2 Serving-path interfaces](architecture.d/63-serving-interfaces.md) (five zero-ceiling interface principles).
3. The [Plugin scenarios](#plugin-scenarios) checklist below.

## How a performance change is judged

End-to-end A/B pairs on H100 spread by 2 to 6 percentage points, so they cannot resolve a change under 1%. A change passes when:

- it costs at most 0.5% of step time in low-noise component measures per shape class (device step time by CUDA events, and host time per step);
- the decode step is no slower than `main`;
- end to end stays at or above 1.00x live vLLM on all four metrics of [the performance bar](#the-performance-bar), over at least four ABBA pairs (a guard, not the decider; run by turns with `main` while vLLM is not run anew).

Run the cheapest checks first: host time per step on CPU, a device microbenchmark, component measures, then the end-to-end guard. Any change to request scheduling order must also check who waits longer for it, with and without pauses, using `tests/hardware/bench/repro/lib/harm.py`.

### The performance bar

On the same hardware, model, and workload, Coral is to serve at or above **1.00x live tuned vLLM 0.34.0** on four metrics: output tokens per second, time to first token (p50), and time per output token (p50 and p90). The bar counts as met only over the full range of loads: 1 to 32 concurrent users, short and long prompts, closed loop (each user asks again as soon as the previous answer ends), and open loop (requests arrive at their own times). "Tuned" means vLLM 0.34.0 with the settings and kernels that make it fastest on that card and load, with its prefix cache on and the faster of its attention modes, run live in the same job as Coral. This bar is a target for judging changes, not a claim that current builds meet it on every load.

## Kernel onboarding logs

A kernel's onboarding may leave a per-kernel cost log (`<entry>.toml`) under `tools/kernel-onboarding/` (format in [`tools/kernel-onboarding/README.md`](../tools/kernel-onboarding/README.md)), recording time, hand-written lines, faults, and tooling friction. Run `python3 tools/onboarding_report.py` to summarize all logs; it exits 1 while any logged issue still needs a repair before the next kernel.

## Plugin scenarios

This is the list of concrete future plugins every design and review checks its types against: naming real models, kernels, and backends keeps a plugin type from being shaped around the one instance in the tree. A design passes the openness check when each scenario below needs no framework edit, or the design records the scenario as a limit with the reason it is load-bearing. A framework edit counts as nonzero marginal cost however small ("adding a case only edits three functions" is a framework edit). The list is not a roadmap: a scenario stays here whether or not anyone plans to build it, and new scenarios are added when a design discussion names one.

Terms. A *plugin* is code in a plugin crate that registers data, proves its own lemmas, and edits no framework crate. A *closed set* is an enum, a fixed-arity identity, a fixed partition, or a constant in a framework type that a plugin would have to edit to extend. A *level* is one of these, and each names where a change belongs (the first three are the [three graphs](architecture.d/10-three-graphs.md#from-the-model-to-the-gpu-three-graphs)):

| Level | What it is |
| --- | --- |
| Model graph | the reference model graph (G1): operators, how far back along the step graph an input reads, number formats. A model that rounds on purpose, such as a quantized one, has the rounding as an operator here |
| Optimized graph | the graph that the plans compute (G2): a certificate and the laws behind it, each exact over the reals |
| Execution plan | a plan (G3): units, streams, sync edges, what holds in memory at entry and exit |
| Kernel | a kernel's declaration: its contract, its launches and the sizes for which it is right |
| Stores | what a request keeps between plan invocations: pages, states, outputs kept on the GPU (`StoreSpec`), and who owns each |
| Backend | what a device can do: memory, copies, streams, captured graphs, collectives (`Backend`) |
| Decode rule | how a request advances and which outputs it may be given (`StepRule`) |
| Session | the running engine: plan invocations, submissions, what goes to a client |
| Policy | what runs next, in plain Rust (`Controller`), and the cache's tree (`PageReusePolicy`) |

Each row: what the plugin needs, by level. Levels not named need nothing new.

### Served today

These scenarios have an instance that `coral serve` runs, so a design is checked against running code there. The rest of the row still holds for the next instance.

| Scenario | What serves it | What it does not do |
| --- | --- | --- |
| Sliding window | Gemma 3 on two MI210s (`mi210-gemma3`): the window is part of the attention operator, and the kernel's mask leaves out what lies before it. The layers with a window have a store of pages of their own, and a page of it goes back once no later step reads it | a conversation whose pages there went to others starts again after the last shared beginning whose window is still there, or at its first token |
| Recurrent state | Qwen3.6 on one H100 (`h100-qwen36-fp8-mtp`): a recurrent state is one unit of a request slot (`RecurrentStatePool`) | on one GPU only |
| Prefix caching for KV | every target, unless it is started with `--prefix-cache off`: whole pages of equal beginnings, found by a tree (`std/policies/prefix-cache`) and read beside other requests | a page that is not full is not shared; nothing is copied on write |
| Prefix caching for recurrent state | `h100-qwen36-fp8-mtp`: the state at the end of a prompt's page may stay for later requests (`BatchExecutor::keep_recurrent_state`) | |
| Stochastic sampling | every target: temperature, top-k, top-p and min-p, picked by a kernel on the GPU (`Sample`, `std/ops/dense`) | nothing is claimed of how likely a token is |
| Mixture of experts on one GPU | `h100-qwen36-fp8-mtp`, `h100-deepseek-v2` | over several GPUs: `h100-deepseek4-drafts` has its experts cut over four; no served target uses the law in `std/rewrites/experts` |
| Tensor parallelism over two GPUs | Llama 3.1 and Gemma 3 on two MI210s, with collectives inside captured graphs | no other number of GPUs |
| Chunked prefill; fused prefill and decode in one kernel | every target: one batch holds prompt pieces beside single tokens | |
| Step budgets | `Mix` and `ByTimes` (`server/scheduling-policy`) | each target turns on what was measured with it; some have neither |
| Async scheduling | every target: the next plan invocation is made while the GPU computes, but for the tokens that are still to come | one plan invocation is in flight at a time |
| Request cancellation and streaming | every target | |
| Epilogue and form-chain fusion | a kernel's contract lists the operators that it computes as its body (`KernelContract::body`) | |
| CUDA backend | the two H100 targets, on `std/backends/gpu` as the MI210's | |

### Attention and masks

| Scenario | Needs |
| --- | --- |
| Tree speculation | Decode rule: several live branches per request in one plan invocation, accept one root-to-leaf path. Model graph: a tree mask selector whose reads stay within the reader's own branch. Stores: a cell for a tree node that is neither a position nor a pad. Kernel: a mask format for per-token ancestor sets. |
| Prefix-LM masks | Model graph: a selector that is bidirectional inside a request-declared prefix and causal after it; the prefix taken in as one unit. |
| Attention sinks | Model graph: a selector reading the first k positions plus a window. Stores: the sink's pages stay while the window moves on. |
| Position scaling, ALiBi and softcap | Model graph: scaling expressions over declared position and context inputs (YaRN, dynamic NTK), and what is computed again when a changing context makes old cached positions wrong; ALiBi as a score that reads aligned key and query ids; a softcap on attention scores. Kernel: attention contracts for each. |
| Sliding window | Model graph: a window selector. Stores: pages that go back once the window has passed them, with the proof that no later step reads them. Optimized graph: the same window on each half of the heads when they are split over GPUs. |
| Chunked local attention | Model graph: a selector reading only the current fixed-size chunk. Stores: freeing a chunk's cells at the chunk boundary. |
| Cross-attention | Model graph: a node reading rows of another sequence (an encoder output). Stores: cells of that sequence. Decode rule: the encoder's input as a request input that is not a history of tokens. |
| MLA (latent KV) | Model graph: a compressed KV node and its up-projection. Optimized graph: a law that absorbs the projection into a weight. Stores: a cell for each position whose width is the latent width, not heads times head dim. |

### Positions, outputs and per-request state

| Scenario | Needs |
| --- | --- |
| M-RoPE | Model graph: typed position-id fields with an axis count, source rule and section map that the model declares, over the ordinary table and rotation operators; the image grid and the offsets after an image as inputs. Kernel: ordinary contracts whose inputs are those fields. A new scheme should cost no framework case and no metadata kind of its own. |
| Recurrent state (Mamba, DeltaNet) | Model graph: a recurrence operator. Stores: a state for each request with no position, written anew by each plan invocation. Optimized graph: the state split over heads when a layer is split over GPUs. Stores: a state kept and given back for prefix reuse and rollback. |
| Non-sequence per-request state | Stores: a kind of state for a request that is not a token, read by the decode rule or the model (its instances are the scenarios that need it: a sampling stream, a grammar automaton, an adapter id). |
| Multi-LoRA | Model graph: weights selected per batch token by a request attribute. Kernel: a contract whose batch tokens are grouped by adapter. Stores: adapter weights that come and go. **Limit today:** auxiliary input that later steps of a request read has to be a kind of value of the rule's links, held by a step of its own ([architecture, section 1.1](architecture.d/21-platform-and-ecosystem.md#11-platform-and-ecosystem)); no model has an adapter so. |
| Stochastic sampling | Model graph: the sampler as an operator that says which tokens a logits row and the request's settings allow. Decode rule: the settings and the random key as inputs of that node. A new filter or penalty is a new operator. |
| Constrained decoding | Model graph: a mask over the logits as an operator, before the sampler. Decode rule: a grammar automaton's state for each request, advanced by each token. A grammar provider outside the trust base proposes the mask. **Limit today:** a leaf by request that later steps read is refused ([architecture, section 1.1](architecture.d/21-platform-and-ecosystem.md#11-platform-and-ecosystem)). |
| Parallel sampling and beam search | Decode rule: a request that splits into several branches sharing prefix pages, each continued by its own rule (n > 1, best-of-n) or ranked by cumulative score (beam search). Session: several output streams for one request. **Limit today:** no call of the serving loop moves a request slot that has run a step to another slot's step, and the frontend refuses `n` above 1. |
| Diffusion and multi-position output commits | Decode rule: an output of several positions at once and an end that is judged over all of them (masked diffusion language models). Model graph: a bidirectional selector within the block. An answer of several blocks, each filled behind the ones before it, is one output of a fixed number of places that two operators open block by block (`tests/external/block-diffusion`). A model that keeps its prompt in pages has several requests in one plan invocation. **Limit today:** no prefix cache ([what the serving loop serves](architecture.d/21-platform-and-ecosystem.md)). Each round computes the places of the later blocks too. |
| Position-independent caching | Stores: sharing by equal inputs of what a cell was computed from, not by equal beginnings (CacheBlend, document reuse at a new offset). |

### Encoders and number formats

| Scenario | Needs |
| --- | --- |
| New multimodal encoders | Model graph: an encoder graph (images, audio, dynamic-resolution vision). Decode rule: an input that is placed among the tokens, of several kinds and sizes in one batch: a kind of value of the rule's links, which a step of its own computes and later batch tokens read ([architecture, section 1.1](architecture.d/21-platform-and-ecosystem.md#11-platform-and-ecosystem)). **Limit today:** one model has one (`Gemma3Pictures`, `std/models/gemma3`): pictures, all of one size. |
| Encoder-decoder models | Decode rule: an encoder input per request and a decoder start token. Model graph: cross-attention from decoder batch tokens to the encoder's output (as in cross-attention). |
| Encoder output caching and encoder disaggregation | Stores: encoder outputs as cells found by the input's content, reused across requests. Session: an encoder deployment that hands its rows to a decoder deployment (encode, prefill, decode split). |
| New number formats | Model graph: a format plugin with what its bytes mean (FP8 E4M3, MXFP4, INT4 with scales; `std/formats`). Kernel: contracts whose views have that format. |
| Quantized KV with groups crossing heads | Stores: a scale group whose lanes span several heads, so the smallest unit is the group, not the head, with cells for its scales. Kernel: contracts whose reads and writes include the scale cells. |
| Weight-only and FP8 GEMMs | Model graph: the quantized checkpoint's own weights (codes with scales), and a rounding operator wherever the model rounds an input. Optimized graph: a law that splits a rounded product over GPUs (`std/rewrites/quant`). Kernel: a contract for each format (FP8 block-scaled, INT4 group-scaled, MXFP4). |
| FP8 and INT4 KV | Model graph: a rounding operator on the cached keys and values, since a cache in a narrower format is another reference, not a rewrite. Stores: page sizes from the format's bytes, with scale cells per head or per group. Kernel: cache writes and attention that write and read the format. |

### Parallelism and placement

| Scenario | Needs |
| --- | --- |
| TP4 and TP8 | Backend: all-reduce, all-gather and all-to-all over R ranks. Optimized graph: partitions into R parts. Execution plan: plans for R ranks. Session: verified startup and a limit of plan invocations in flight for that number. |
| MoE expert parallelism | Optimized graph: a law that splits a sum over the experts by who holds them. Kernel: contracts whose batch tokens are picked by data. Backend: all-to-all, where batch tokens move to the experts. |
| Expert load balancing (redundant experts, placement changed at run time) | Optimized graph: an expert placement that is data and changes between plan invocations, with redundant copies of hot experts. Backend: weights that move between ranks. Kernel: batch tokens picked by the current placement. |
| Pipeline parallelism | Optimized graph: layers placed on stages. Execution plan: plans for each stage, with micro-batches. Backend: send and receive between stages. |
| Resharding between stages | Optimized graph: a change of split at a node boundary, proved as an equality. Stores: the same cell under two splits. |
| Two streams | Execution plan: units on two streams of a rank, with sync edges where the accesses of two units meet; `check_conflicts` refuses a plan that lacks one. Backend: waits between streams. Trust: the rows about devices speak of two streams a GPU, of which one carries nothing but the driver's copies (`device_safe`, `at_most_two_streams`); kernels on two streams need new words. |
| Context parallelism | Optimized graph: a law that splits positions across ranks and joins their attention parts by the online-softmax merge (row maxima and sums rescaled), exact over the reals. Execution plan: placement per rank by position ranges. Backend: ring send and receive or an all-gather of key and value blocks. Stores: each rank holds its position range of every request. |
| Ulysses sequence parallelism | Optimized graph: a split of positions across ranks for the token-local layers and of heads for attention, joined by an all-to-all on each side of attention. Backend: all-to-all. |
| Data-parallel attention with sharded experts | Execution plan: placement per rank by request range for attention, by expert or lane range for the MoE block. Optimized graph: an all-gather before and a reduce-scatter after the MoE block, proved equal to the unsplit graph. Stores: each rank holds only its requests' KV. |
| Disaggregated attention and FFN | Execution plan: attention and expert blocks on different sets of ranks, two micro-batches in turns. Backend: send and receive between sets of ranks. |
| Multi-node TP and EP | Session: sets of ranks that span processes on several hosts, one executor process for each host, and one log of what all of them were sent. Backend: collectives chosen for the topology (peer kernel within a host, network library across hosts), fixed for each communicator at the start; a remote rank's fault ends the step everywhere. |
| Compressed collectives | Model graph: the rounding of what is sent as an operator, since a rounded sum is another reference. Backend: the compressed collective, with its tests. |

### Memory tiers and deployments

| Scenario | Needs |
| --- | --- |
| CPU offload tier | Stores: units that move between device and host and back, each with one owner. Backend: copies in both directions while plan invocations run. |
| Remote and hierarchical KV tiers (host, SSD, network) | Stores: tiers beyond host memory (local SSD, a network KV service) and units that move to and from each. Backend: a transfer whose completion an agent reports. |
| Disaggregated prefill | Stores: KV produced by one deployment installed in another, with what each cell holds and what it was computed from. Decode rule: a request whose prefill happened elsewhere. |
| Per-group page sizes and layouts | Stores: page size and layout kind per store (HND, NHD, per-request layouts), not one per deployment. **Limit today: all stores of pages of a plan have pages of one size**, counted in cached positions (a store of states has none); plans with two sizes are refused when they are opened (`PlanPlacesFault::CellsDiffer`). No model here needs another: Gemma 3's layers with a window and those without have pages of 16 cached positions alike. Six places take the one size, and they are the work: `cells_alike` (engine-facts); `lemma_fact_rows` and `rows_alike` (engine); `page_sizes` (serving); the prefix cache's tree, where a kept page is one unit in each store and which is the most work; the batcher's `Knobs::page` and `Window::of`; `rows_per_page` of the plan builder and the boot. The engine's own memory has a size for each store already. |

### Submission, capture and overlap

| Scenario | Needs |
| --- | --- |
| Graph capture and replay at TP | Backend: captured graphs that hold collectives, one for each rank, each replay ordered as its launches are. Execution plan: a plan whose units can all be captured. A card has to compare the replay of the longest plan of each number of GPUs with its launches; no start asks for it. |
| Piecewise and multi-stream capture | Backend: a graph over a part of a plan (one kind of unit left uncaptured between two graphs) and over several streams. |
| Per-rank issue threads | Session: one thread for each rank that sends its rank's part of a plan invocation, the logs joined at the end, every refusal decided before the threads part. Backend: device handles that move between threads. |
| Async scheduling | Session: plan invocation `n+1` made while plan invocation `n` runs, with its tokens put in after the wait; or several plan invocations in flight, where the outcome of one is assumed and checked when it is back. Stores: units taken one plan invocation ahead, and none given back that a sent plan invocation still uses. |
| Device-side token feedback | Execution plan: a step's input token written on the GPU by the sampler of the step before and read there by the next embedding. Session: a token goes to its client only once the host has read it. Decode rule: decisions on tokens that are read one plan invocation late. |
| Async uploads and read-back | Backend: copies on a stream of their own, ordered by events. Execution plan: sync edges from a copy to the unit that reads it. Session: a staging slot for each plan invocation in flight. |
| Micro-batch overlap (two-batch overlap, nano-batching) | Execution plan: a plan invocation split into parts whose units take turns on the streams, each part with buffers of its own. Backend: two communicators for a set of ranks. Kernel: batch tokens picked by part. |
| Fused collective and compute (all-reduce with residual add and RMSNorm, GEMM with reduce-scatter or all-gather, async TP) | Kernel: one contract whose body is the collective and the compute, with a launch on each rank, tested as one. Backend: reduce-scatter as a collective; fused kernels that run on several GPUs together. |
| Persistent kernels and megakernels | Kernel: one contract over a whole block, whose body lists every operator in it. Backend: kernels that stay on the device at the same time. An engine whose kernel takes its own tasks from a queue on the device is another execution design, beside the serving blocks. |
| Direct launch without a container | A kernel is launched from its code object by its manifest, a matrix product of the vendor's library (BLASLt) by the manifest of its pick, and a collective by the vendor's library (NCCL, RCCL) or by kernels of our own. A new package form costs the kernel's plugin a reader, and the engine nothing. |

### Kernels and fusion

| Scenario | Needs |
| --- | --- |
| Kernel autotuning and per-shape choice | Kernel: several contracts for one operator. Execution plan: the plan builder picks one for each size of plan invocation, offline; a plan names its kernels, and nothing is tuned while serving. |
| Form-chain fusion | Kernel: one contract whose body is a chain of token-local operators. Nothing above it changes: the binding names the nodes. |
| Scan-chain fusion | Kernel: one contract over a recurrence with its token-local operators before and after, and the state it reads and writes. |
| Epilogue fusion across library GEMMs | Kernel: one contract whose body is the product followed by the epilogue (activation, scale, residual add, quantization) over the same row; if the epilogue also writes cells, they are outputs of the contract. |
| Fused projection and cache write | Kernel: a contract that computes keys and values and stores them into the pool's pages, so that no unit of its own writes the cache. |
| Fused prefill and decode attention in one kernel | Kernel: an attention contract over batch tokens of prompts and of answers in one call. |

### Batching and scheduling

| Scenario | Needs |
| --- | --- |
| Chunked prefill | Policy: how much of a prompt goes in with a plan invocation. Session: a batched request may make several steps, and only its last one gives a token. |
| Step budgets | Policy: a model of what a plan invocation costs, which sizes the prompt batch tokens beside running requests, measured for each target. |
| Preemption by recompute | Session: a request gives its pages back, waits, and is computed again from its prompt and the tokens that its client has (`BatchExecutor::set_aside`). Policy: who is preempted and who continues first. Limit: a decode rule that does not feed each step its token from the host, such as block refinement, is not preempted. |
| Priorities and deadlines | Policy: priority, deadline and arrival time in what the controller sees. Nothing is claimed of who is served when, so no proof changes. |
| Preemption by swap | Stores: a request's units moved to the host and back, with a proof that they keep what they held. Backend: copies between the two, and no plan invocation that reads a unit before it is back. |
| Fairness | Policy: any order that lets everybody go on. It is tested, not claimed. |
| Request cancellation and streaming | Session: a request that ends at any plan invocation, its units given back once no sent plan invocation uses them; tokens handed out one by one. |

### Caching and attention variants

| Scenario | Needs |
| --- | --- |
| Prefix caching for KV | Stores: pages that several requests read and none writes; sharing that ends inside a page, by copy on write. Policy: which pages stay. |
| Prefix caching for recurrent state | Stores: states kept at chosen positions, from which several requests go on, each in a unit of its own. Kernel: a recurrence that leaves the recurrent state after each step, where a later step may be dropped. |
| Cascade or shared-prefix attention | Kernel: an attention contract that reads a shared prefix once for all its requests, with a table that groups the batch tokens by prefix. As two kernels and a merge instead: the online-softmax merge law in the optimized graph, exact over the reals. |
| Sparse attention (NSA, DeepSeek sparse attention) | Model graph: a selector computed from data (a top-k indexer, block selection), which the reference model computes too; for NSA a compressed key and value branch with a store of its own in each layer. Kernel: attention that gathers the selected pages. |
| KV eviction and compression | Model graph: a selection by score is not the authors' model, so the selecting operator makes another reference. Stores: cells of a running request that go back early, with a proof that no later step reads them. |
| Cross-layer KV sharing | Model graph: a layer that reads another layer's keys and values. Execution plan: one stored value read by several units. |

### Speculative decoding

| Scenario | Needs |
| --- | --- |
| Draft model | Execution plan: plans for the draft model beside the target's, whose outputs are only proposed tokens. Decode rule: draft tokens from the draft plan, of which the right ones stay. Stores: the draft model's KV, and cached positions that go back when a draft token is refused. |
| EAGLE heads | As the draft model, plus a head outside the reference model that reads the target's hidden rows; what it gives feeds the draft tokens and never a token that a client is told. |
| MTP heads (DeepSeek-V3, Qwen3.5) | Execution plan: a plan that only proposes, for the checkpoint's MTP layer. Decode rule: draft tokens beside the token (a word of the token rule's row). Stores: cached positions that go back when a draft token is refused, and a recurrent state after each draft token. Kernel: contracts for several batch tokens of one request. |
| Draft and target in one graph with device acceptance | Model graph: an operator that accepts or refuses on the device. Backend: a unit that runs on a condition, whose meaning is the case split. |

### Backends

| Scenario | Needs |
| --- | --- |
| CUDA backend | Backend: a driver binding for the vendor, its startup, and tests for each call that is trusted. Kernel: the declarations of the device's kernels. |
| Metal backend | Backend: unified memory, so host and device ranges may be the same bytes; command buffers in place of streams and graphs. Kernel: code objects of another form. |

### Serving topology

| Scenario | Needs |
| --- | --- |
| Multi-model serving | Session: plans of several models on one device, each with its own tables, and one budget of memory split among them; requests that name a model, each model with the claim of its own deployment. |
| Data-parallel replicas behind a router | Serving topology: several engines, each with its own deployment and theorem, behind a router that may route by cached prefix. The router is above the engine. |
| Embedding and reward outputs | Decode rule: an output that is the value of a chosen node (pooled hidden state, score) rather than a token. |
| Live weight update | Stores: weights that are replaced between plan invocations. Session: a plan invocation boundary at which the served model changes, with requests either drained or started again. |
| Device and rank failure | Backend: a fault on any rank ends the step on every rank. Session: recovery that opens the deployment again and asks the requests again, outside the safety theorem. |
