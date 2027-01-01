# How Llama 3.1 8B is split over eight TPU chips, and who checks it

The split is made by untrusted code and checked by Coral as the server starts. Below is the way from the model's graph to a launch on the chips, in five links.
[Serving on a device that runs compiled programs](compiled-steps.md) has the whole design. G2 is the second of [the three graphs](../architecture.d/10-three-graphs.md): the model's graph after its rewrites, here with a part for each chip.

The eight chips are ONE device of the plan. The plan has eight ranks on it, one a chip, so a split over chips is checked by the same code as a split over GPUs.

## The five links

| | Link | Who checks it | A planted fault that is refused |
| --- | --- | --- | --- |
| 1 | **The split of each operator.** The model's data say how an operator is cut, [`HALVES`](../../std/models/llama31/src/tp2.rs), with the lines used for two GPUs, here in eight parts; the [planner](../../std/planners/lm/README.md) cuts the matrix products to match. | [The certificate's check](../../graph/verifier/src/certificate.rs), and [the partition law](../../std/rewrites/dense/src/partition.rs): the parts together compute what the whole operator does. Verified code. | parts that are no split, wrong slices, parts joined in another order: [the law's tests](../../std/rewrites/dense/tests/partition.rs) |
| 2 | **The slice of each weight.** The planner says which bytes of the checkpoint go to which rank. | [The plan verifier](../../plan/verifier/src/verify.rs) for the plan, [`host_units`](../../runtime/runner/src/host_units.rs) for what the host's launch does. Verified code. | rank 3 loads slice 5; ranks 3 and 5 load each other's |
| 3 | **One launch for all ranks.** A kernel contract has the eight arrays of a role side by side, and the join of the parts where there is one: [the contracts](../../std/kernels/tpu/src/contracts/ranks.rs). | The plan verifier: each contract is the one that the target declares, and its body is these nodes of G2. Verified code. | two parts of a sum or of a row exchanged |
| 4 | **The chip of each array.** The program's data say it; the plan knows ranks and no chips. | [`compiled-fit`](../../std/backends/compiled-fit/src/chips.rs), at the start: a value is on the chip that has the arrays it is made of, and the parts of a join are one from each chip, in order. Verified code. The same code asks the number format of each array, that a program takes for good only what the contract says is written, and that a result lies over no other array of its launch. | two ranks' weights exchanged in one program's data |
| 5 | **The program's text** does on each chip what the contract says: [the emitter over ranks](../../std/lowerings/stablehlo/src/compose/ranks.rs). | Nobody at the start. **Trusted**, [`xla-program-contract`](../../trust/assumptions/xla-program-contract.md), and tested by numbers. | none: see "What is trusted" |

The faults of links 2, 3 and 4 are in [`ranks_faults.rs`](../../tests/tpu-sim/tests/ranks_faults.rs): a small Llama on eight simulated chips, one lie each, and the server does not start. The honest plan is taken by the same hands.

On the merged plan of the real Llama 3.1 8B, [`wrong_slices.rs`](../../tests/plans/tests/mesh/wrong_slices.rs) plants faults in the split, and each is refused for its own reason: most by the plan's rules, some by the comparison with the declared kernels, a few by `host_units` alone. Many of them would have given a launch other numbers. The others lie to the checks alone, or take another rank's copy of the same number, and break a rule all the same.

**Why link 4 is needed.** With two ranks' weights exchanged in a program's data, plan and contract are both right, and only the numbers are wrong. Nor would words show it: [`ranks_places.rs`](../../tests/tpu-sim/tests/ranks_places.rs) exchanges two parts of the head, and every word can stay right.

## Where to start reading
1. [`engines/llama31/tpu`](../../engines/llama31/tpu/src/lib.rs): the target. Its plan is eight parts by Llama's lines, and nothing else about the split is said there.
2. [`tests/plans/tests/mesh/start.rs`](../../tests/plans/tests/mesh/start.rs): the start takes the plans of the real Llama, with real sizes, and refuses a wrong join.
3. [`wrong_slices.rs`](../../tests/plans/tests/mesh/wrong_slices.rs): the wrong splits of the real plans.

## What is trusted
- **The text of a program.** If it handed chip 5's value to chip 3 where data and contract are right, no check of the start would see it. The numbers of each program show it, if the ranks' inputs differ from each other.
- **The compiler, the runtime library and the chips**, as for any program: [pjrt.md](../../trust/assumptions/std/drivers/pjrt.md).

## What is open
- **A right word does not show where the weights lie.** With two ranks' weights exchanged behind the start's checks, on real chips, a server still gave the same word. On v5e chips each weight was read back once, for an earlier build, and had its rank's bytes: a measurement, not a proof. On v6e chips nobody has read them back.
- What a step costs more with a split plan than without, and why, is not known.
