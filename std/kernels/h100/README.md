# coral-kernel-h100

## Role
The H100 (sm_90a) kernel plugin. The crate (`src/`) exports the kernel catalog value: each kernel's contract, written with
`#[kernel_contract]`, with the digest of its launch. The applications on the H100 (`engines/<model>/h100`) make their plans from it, and `qualify` asks
each contract of those plans on a card (`tests/fake-driver/tests/graph_order/README.md`). Its builds, picks and pools are a crate below, `../h100-builds`, and its contracts several crates above that one, each `../h100-<name>` with a `src/contracts`. They build side by side, none uses another, and this one shows all under its own paths.

Its contracts are of one GPU and Llama 3.1 8B: the norm and the add and norm in one launch, the five products on cuBLASLt, the fed
token, the embedding, the cos and sin rows, the rotary turn, SwiGLU, the last rows, the sampler, the store of keys and values, and the
attention, FlashAttention-3 with one split a request, and in up to 32 for steps of one row a request, where a third launch joins them. DeepSeek-V2-Lite and Qwen3.6-35B-A3B have rows in the shared ones, vLLM's SiLU and
multiply, and for Qwen3.6 FlashInfer's CuTe norm and add and norm, by 1 more than the stored weight. Llama's catalog has none
of them (`on: UNSERVED` in a row says that); each model has a catalog of its own, and `SERVED` in `cli` says which are served.
For DeepSeek-V2-Lite vLLM's router of 64 experts, and the experts with the shared ones as numbers 64 and 65 of the same product: `halved_experts_live` for one row, five launches in
one, and `halved_sorted_experts_live` for two rows and more, in vLLM's order by expert, six launches. This project's `moe_pick8_live` writes the two numbers and weights after each row's
six, and gives a row without a request no expert. DeepSeek-V2-Lite's plans launch these. Its attention over latents is FlashAttention-3's too: up to 32 parts of a request's keys and the join in steps of up to 32 rows, one part above.
For Qwen3.6 vLLM's router of 256 experts, 8 a row, and the experts apart from the shared one: four launches in one for up to 8 rows.
Its `folded_experts` also takes the shared expert, as number 256, the 257th, of the same product: this project's `moe_pick9_kept` writes a row's
nine choices, then the same four launches run. `folded_sorted_experts` is that in vLLM's order by expert, for 8 rows and more, seven launches, after
`moe_pick9_live`. A row without a request gets the shared expert alone from the first and none from the second, so it costs no routed product. The 16-bit catalog has the first at 2 and 4 rows and the second at
8, 32, 512 and 2,048, where a plan takes it in the place of six other contracts. The FP8 catalog has contracts of its own for the same: `folded_experts_fp8` for up to 7 rows, `folded_sorted_experts_fp8` for 8 to 64 and `folded_many_experts_fp8` for more; `experts_in_two_fp8` runs the two products on two kernels of this project (`kernels/sm90-moe-fp8`), and the target with draft tokens takes it from 8,192 rows on.
The products of Qwen3.6 (1, 2, 4, 8, 32, 512 and 2,048 rows) and DeepSeek-V2-Lite (1 to 16,384 rows) on cuBLASLt stand beside Llama's, and in the
catalogs of their models. Qwen3.6's head has builds up to 128 rows, for the steps with draft tokens of `vocab_248320_fp8_speculative`. The drafter that makes the draft tokens
begins with `mtp_in_fc`: the join of the word's row and the hidden one, and the product behind it. DeepSeek's router has a build into bf16 and one into f32, which its catalog has.
Over pages of 64 positions, as Qwen3.6's plans have them: the store of a key that is joined from two nodes, vLLM's split attention for
one row a request, and for several rows FlashAttention-3 with one split.

The rest of this directory is data, read by the kernel tools (`tools/kbuild/`, `tools/offline/`):
- `kernels/`: the adopted kernel sources and their build specs and manifests. Vendored sources are never edited.
- `vendor/`: headers that several kernel sets read, once each; the sets hold links (`tools/kbuild/cuda_rebuild.py` mounts both).
- `scripts/`: hardware litmus scripts.
- `target.txt`: the target's facts.
- `LICENSES/`: the license texts the sources' `UPSTREAM.toml` entries name.

## Trust
Plain Rust, no Verus; no proof trusts it. A wrong contract is refused by the plan verifier or caught by the contract's
test on a card. The crate depends on the plan's data types, the contract attributes and the parts only.

## Entry points
- `catalog::catalog_for(devices, choice)`: the kernels for Llama's widths, for an application that has a plan for each step size of `choice` (`KernelChoice` of `plan/schema`). The application names the sizes, and which kernel runs at one where several are right (`engines/<model>/<card>`);
  `catalog::checked` checks that as it compiles. The attention alone has such a choice, of Llama, of DeepSeek-V2-Lite and of Qwen3.6's FP8 checkpoint; the other models give their step sizes. `catalog::by_vocab`: the catalogs of later models, `vocab_102400` (DeepSeek-V2-Lite, with steps for draft tokens) and
  `vocab_129280` (DeepSeek-V4-Flash on one of four H100s, which `coral serve h100-deepseek4-drafts` serves from). For one H100 `vocab_248320`, `_fp8` and `_fp8_speculative` have the entries of each contract of that model, at the place that the caller names; which of them a server has stands in `engines/qwen36/h100-kernels`. So have `mixing_of_four` and `joins_of_four` for DeepSeek-V4-Flash on several GPUs; at which steps each runs, and on how many GPUs, stands in `engines/deepseek4/h100-kernels`. `declared::table_digest_of(entry)`: the launch digest of a build.
- `contracts`: one file a contract, by group.
- `places`: at which steps the entries stand: what a contract admits, as a rule, and which kernels do one operation. `pools`: the pools of keys and
  values, and the most pages of one.
- `binaries`: what each build takes. `builds.txt` names the builds. `opened.txt` names those that a server opens for a model whose catalog is not Llama's
  (`catalog/by_vocab.rs`): their rows say `on: UNSERVED`, so `contract-scaffold sync` takes them from there into the lists of `std/devices/h100`.
  A call that all ranks make with kernels of this library is a build too: `calls.txt` beside the manifests says which it launches.

## A contract more
1. Add its build's entry to `builds.txt`, and the contract's file under `src/contracts/` of the crate `../h100-<name>` that its like are in.
2. Run `cargo run -p coral-contract-scaffold -- sync`. It writes `src/binaries/` and `src/picks.rs` of `../h100-builds`, `src/launch_digests.rs` and the `mod.rs` files of each `src/contracts/`, which are never edited by hand.
3. Add its line to `src/catalog.rs`, and what a plan gets for it to `tests/small.rs`, `tests/products.rs` or `tests/attention.rs`. One
   that says `on: UNSERVED` goes to its model's catalog in `src/catalog/by_vocab.rs`, and what it says to `tests/next_models.rs`.
   An entry for one of two GPUs goes to the list in `tests/two_gpus.rs` too.
