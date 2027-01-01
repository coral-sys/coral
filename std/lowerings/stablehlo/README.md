# coral-lowering-stablehlo

## Role

Turns one unit of an execution plan into one StableHLO text, which XLA compiles for a device that runs whole programs (a TPU). A *unit* is one launch of the plan: one operator, or many that were merged. Its *contract* says which operators it computes, over which arrays, and where the results are stored. `emit` reads the contract and writes plain
StableHLO that computes the same. A contract that it cannot read exactly it refuses, and says why. No model comes from Python or JAX, no partitioner of XLA takes part, and every chip runs the same text.

### One operator from the graph to the text: the gate of a Llama layer

`y = silu(gate) * up`, 14,336 numbers a row, on 8 chips 1,792 each.

| Step | What it is there | Where |
| --- | --- | --- |
| 1. Meaning | `silu(gate) * up` over the exact reals | `gated` in [activation.rs](../../ops/dense/src/activation.rs) |
| 2. Model graph (G1) | a gated-silu node of each layer | `silu_r` in [llama31](../../models/llama31/src/lib.rs) |
| 3. Cut graph (G2) | eight nodes, one a chip, each with its run of the columns; the split is proved to compute the same | [partition/gated.rs](../../rewrites/dense/src/partition/gated.rs) |
| 4. Contract | one unit with the eight nodes, their inputs `gate0..7`, `up0..7` and results `y0..7` | `gates` in [parts/heads.rs](../../kernels/tpu/src/contracts/ranks/parts/heads.rs), declared by `all_gate` in [ranks.rs](../../kernels/tpu/src/contracts/ranks.rs) |
| 5. Unit to values | the arrays of each port; which chip has which node; what is written down is chip 0's part, which each chip runs on its own arrays | [compose.rs](src/compose.rs), [compose/unit.rs](src/compose/unit.rs), [compose/ranks.rs](src/compose/ranks.rs) |
| 6. Operator to operations | the sigmoid, two products in f32, one rounding | `gated_silu` in [emit/dense/arithmetic.rs](src/emit/dense/arithmetic.rs) |
| 7. Text | the module below, whole in [llama_gate_32_rows.mlir](texts/llama_gate_32_rows.mlir); its SHA-256 is the name of the kernel that the plan launches | [text.rs](src/text.rs), its first lines [head.rs](src/head.rs), written by checked code ([program-head](../../../plan/program-head/README.md)) |

The text for a step of 32 rows, types left out:

    // takes slot 0 ui16 [32, 1792] on 0          (and so on: which array of the launch lies on which chip)
    %v2 = convert(bitcast_convert(%arg0))         the gate, bf16 to f32
    %v3 = convert(bitcast_convert(%arg1))         the other factor
    %v7 = add(1, exponential(negate(%v2)))
    %v8 = divide(1, %v7)                          the sigmoid, written out: a TPU's own `logistic` is too coarse near 0
    %v10 = multiply(multiply(%v2, %v8), %v3)
    return bitcast_convert(convert(%v10))         rounded to bf16 once

A result that joins the chips' parts (behind a product cut by its inputs, or in front of the sampler) is an explicit `all_reduce` or `all_gather`; a choice, such as a token, is made by chip 0 and given to all (`chosen_by_the_first_chip` in [emit.rs](src/emit.rs)). One choice is made otherwise: in DeepSeek-V4's step of 1,024 rows the chip that has a row chooses its experts for all, by its own copy of the scores, and that this copy has chip 0's bits is believed ([`xla-equal-copies`](../../../trust/assumptions/xla-program-contract.md)). For the tokens of a step the chips share the rows: each gets the whole logits of its own rows by an exchange (`all_to_all`) and chooses for those; the tokens are put together, and chip 0's go to all (`by_shared_rows` in [shared.rs](src/emit/dense/sample/shared.rs)).

## Trust

| | What | Where |
| --- | --- | --- |
| Proved | what each call of the builder adds to a module; a unit's statement from what its nodes, outputs and bytes owe; of the operators `add`, `rms-norm`, `rms-norm-plus-one`, `matmul`, `gated-silu`, `slice`, `repeat-slice`, `concat`, `lookup` and `rotate`, each as the exact value of the operands that a chip has; the sum over the chips as `add` of their parts, these one behind the other as `concat`, and the experts' sum over the chips as the contract's nodes; and the store of keys and values | [builder.rs](src/builder.rs), [proofs](src/proofs/README.md) |
| Proved of a text that the check took | that it does what its unit's contract says (`meets_unit`) with bytes, it writes nowhere but where its contract lets it write, what it only copies is exact, and the facts on whole numbers hold that the contract gives afterwards, and, over exact numbers, what it computes and which row's key or value lies at which of these places; of the numbers of nearly every step of several rows this last says nothing, whatever the weights are, since a run that leaves each exact number in two bytes does not exist there. All of it if the plan's tables mean what they are believed to mean and the pinned kernels do what is believed of them (`check_text`). A unit with an operator that the check does not know is refused. A test tool runs the check, no server does | [checked/unit/text.rs](src/checked/unit/text.rs); its operators, conditions and limits: [proofs](src/proofs/README.md) |
| Not proved | that `emit` writes only such texts. A text that no check took is believed | [meaning/unit.rs](src/meaning/unit.rs) has the statement |
| Checked, not proved | an array of integers that lies whole on several chips is the same on each: a token or a choice that each chip made of its own floats is refused, unless the first chip's is given to all. The builder keeps the marks; no proof says that a mark tells the truth. Of floats nothing is claimed but that no chip moved them by places of its own | [copies.rs](src/builder/copies.rs), its planted faults in [tests/copies.rs](src/tests/copies.rs) |
| Tested | each operator against the exact answer, run by XLA on simulated chips, with limits worked out beforehand; the programs that a server runs are pinned by the digests of their texts | [emit/dense/tests](src/emit/dense/tests/arithmetic.rs), [run_cases.py](tests/run/run_cases.py) |
| Proved refused | five wrong programs do not meet the statement, and a right one does, on a small unit | [proofs/cases.rs](src/proofs/cases.rs) |
| Tested | a merged unit over 8 ranks against the chain of its single programs, on made-up numbers. Equal bit for bit where the compiler keeps every rounding of the text (`xla_allow_excess_precision` false, simulated chips); by default it drops some, on real chips too, and then the difference is held to a limit derived from them. A row of NaN beside sound ones (a *sick row* in the tests) is run too, but not in units that begin with the embedding | [run_merged.py](tests/run/run_merged.py) |
| Checked, not proved | an attention through a window: the program is given the listed pages and how many positions stand on them, and works out a row's first position itself. That it is the contract's follows from six facts that the launch has to ask for; a unit without one is refused | `slid_facts` in [compose/pool.rs](src/compose/pool.rs), its refusals in [compose/tests/window.rs](src/compose/tests/window.rs) |
| Tested | the operators of a picture's encoder, and attention in which every place of an item sees every place: its keys are the unit's own values, no pool and no table, and it goes in runs of 128 MiB of scores | [emit/dense/picture](src/emit/dense/picture/tests.rs), [emit/together](src/emit/together/tests.rs), [compose/tests/together.rs](src/compose/tests/together.rs) |
| Planted faults | a window one position wider or narrower, the pages that have left not counted, another divisor, two key heads exchanged; two chips' parts exchanged, a neighbour's rows, chips that do not do the same, a number that is no number in another row | [compose/tests/window.rs](src/compose/tests/window.rs), [compose/tests/ranks.rs](src/compose/tests/ranks.rs), [compose/tests/refusals.rs](src/compose/tests/refusals.rs), [recurrent/tests/apart.rs](src/emit/recurrent/tests/apart.rs) |
| Believed for good | that compiler, library and chips keep to what the lines of a text say (`file_holds_lines`). That our module then says nothing else, and that a text in hand is the module's, is proved for each text that the check took, and believed of any other | [meaning/believed.rs](src/meaning/believed.rs) |

How numbers are rounded is never claimed. Simulated chips do not show how coarse a real chip's own functions are. So two functions are written out by plain operations: the sigmoid, and the cosine and sine of a position times a frequency, whose
whole turns are taken away in integers first ([turn.rs](src/emit/dense/turn.rs) has the limit and its derivation; [angles.py](tests/run/angles.py) holds a chip to it at all 163,840 positions).

## Entry points

- `emit`: a unit of a plan, the arrays in the plan's buffers, the mesh and the pinned kernels, to a `Module` or `EmitError`
- `Module::text` is what is compiled, as bytes. Its first lines say the module's own data (`Module::headed`, proved); `head::program_of` reads out of it what the program takes and gives
- `layout`: the arrays of a plan's buffers and how they lie on the chips; `calls`: kernels that are taken as they are, each behind a fixed signature and for one generation of chips
- Pools of pages: [pages.rs](src/emit/pages.rs) for keys and values, [latent.rs](src/emit/latent.rs) for DeepSeek's latents, whose positions have padding that no program writes or reads; where a pool's pages are dealt to the chips, [dealt.rs](src/emit/latent/dealt.rs) puts the chips' parts of the attention together with one maximum and one sum
