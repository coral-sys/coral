# FlashInfer's gated delta rule for prompts on the H100 (sm_90a), CuTe-DSL

One kernel, `fi_gdn_prefill_rows_bf16`: Qwen3.6's gated delta rule over a prompt's rows, for up to 32 requests in one launch.
For each request and value head the state `S` (128 x 128, f32) goes from row to row as
`S = g S (I - beta k k^T) + beta v k^T`, with the output `o = scale S q`; `g` is the forget gate as a factor.
The contract is `gated_delta_prompt` in `src/contracts/rows/recurrent_runs.rs`.

`fi_gdn_prefill_rows_bf16_h8_hv16` is the same code object for half of the heads, 8 key heads and 16 value heads, what each of two GPUs has of a layer. The numbers of heads are
arguments of a launch, so nothing is compiled anew: its spec and manifest differ in those numbers and in the sizes and strides of the four tensor maps.

## Which FlashInfer

**The files are those of FlashInfer's pull request 10900 at commit `7eed401d3e417b6e00d714f4ce4e6a7aa5ab1168`, unchanged. It is not a
release.** Every other FlashInfer kernel of this project is of 0.7.3, the release that vLLM v0.34.0 pins.

- **Why this one is newer.** The kernel takes a request in blocks of 64 rows. 0.7.3 loads the last block whole, with the rows of the
  requests after it, and multiplies those by 0. A NaN or an infinity there times 0 is a NaN, so one bad request could end up to 31 others of
  its step. The pull request loads the keys and values of that block by tensor maps that end with the request, so the rows after it are zeros.
- **When a release has the same change, it takes this one's place.** If the compiled code changes with it, its runs are made again.
- `src/UPSTREAM.toml` has the repository, the commit, the license and the SHA-256 of each file, and its name in the commit's own tree. `tools/hygiene.py`
  refuses a file whose bytes are others, and the manifest's `provenance tree` line holds the whole folder.

The nine files are `delta_rule_sm90.py` and all that it imports of `flashinfer/gdn_kernels/delta_rule_dsl/`. vLLM v0.34.0 differs in two things:

- It gathers the states before the kernel and scatters them after it. Here the kernel's own argument `state_indices` names each
  request's row in the store of states.
- It leaves the choice of the program to FlashInfer. By `should_use_cp_host` in 0.7.3's `varlen_helper.py`, a step with one or two prompts
  (32 value heads each, on the 132 processors of an H100) runs another one, `delta_rule_cp_sm90.py`: four launches that cut a prompt into
  chunks and work on them side by side. This project does not have it, and runs the kernel here for any number of prompts.

## The build

- `specs/fi_gdn_prefill_rows_bf16.json`: the call that is compiled, with FlashInfer's own wrapper on stand-in tensors and no GPU.
- `include/flashinfer/`: this project's empty packages and a `flashinfer.utils` whose one function refuses to be called.
- `toolchains.json`: the compiler, nvidia-cutlass-dsl[cu13] 4.8.0 with all that it needs, each wheel by its SHA-256. vLLM v0.34.0 installs the same.
- `manifests/` and `structs/*.fields` are written by the builder, never by hand. `structs/*.roles` says what the kernel does through each
  pointer; the builder refuses it if a pointer that the compiled code writes through is not said to be written.

```
python3 -I tools/kbuild/cutedsl_venv.py std/kernels/h100/kernels/sm90-fi-gdn 4.8.0 /tmp/cv
python3 -I tools/kbuild/cuda_rebuild.py OUT --kernels std/kernels/h100/kernels/sm90-fi-gdn --cutedsl 4.8.0=/tmp/cv/bin/python
```

## What a launch gives

T is the number of rows, H = 16 the key heads, HV = 32 the value heads, N the requests. The grid is `(N x HV, 1, 1)`, a block has 512 threads.

| Argument | What it is |
| --- | --- |
| `g_alpha`, `g_beta` | f32 `[T, HV]`: the forget gate as a factor, and the write gate |
| `tma_atom_q`, `_k`, `_v`, `_o` | tensor maps of the queries, keys, values and outputs, bf16, each over its whole buffer |
| `g_state`, `g_init_state` | the store of states, f32 `[rows, HV, 128, 128]`; both are the one buffer here |
| `g_state_indices` | i32 `[N]`: each request's row of the store |
| `cu_seqlens` | i32 `[N + 1]`: the first row of each request, and the end of the last |
| `g_tensormaps` | scratch, 128 bytes a processor: the map of the outputs, ending with the request |
| `g_load_tensormaps` | scratch, 256 bytes a processor: such maps of the keys and of the values |
| `num_seqs` | one more than there are. For the last request the kernel would store its whole last block, after the live rows too |

**The two scratch buffers are indexed by the processor's number (`%smid`).** FlashInfer sizes them by `%nsmid`, which it reads on the card. The
contract gives room for 1,024 processors; that an H100 has no higher number is believed, as is that two blocks of this kernel do not run on one
processor at once, by the shared memory that each takes.
