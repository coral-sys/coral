# Coral on TPUs: a walk through the code

XLA, the TPU's compiler, turns a text into a program. Coral treats that program as a kernel: one unit of an execution plan is one launch, and that is one call of one compiled program on eight chips. The server, the session and the plan verifier are those of the GPUs.

Two targets serve Llama 3.1 8B: [`tpu`](../guarantee/05k-target-tpu.md) on v5e chips and [`tpu-v6e`](../guarantee/05k-target-tpu-v6e.md) on v6e chips. **Neither is claimed yet of the server that this tree builds, since no TPU has run it.** Each page says what earlier builds showed, and what nobody has shown.

| | |
| --- | --- |
| **Proved** | from what is believed below: what holds of every served target, down to one call of the vendor's library |
| **Believed** | that a program's text does what its contract says; that a compiled file is of its text; that the library and the chips do what the text and the calls say; that a pinned kernel keeps the requests of a step apart |
| **Not served, for tests alone** | [Gemma 3 27B](../guarantee/05k-target-tpu-gemma3.md), [the same with pictures](../guarantee/05k-target-tpu-gemma3-pictures.md), [DeepSeek-V2-Lite](../guarantee/05k-target-tpu-deepseek2.md) and [DeepSeek-V4](../guarantee/05k-target-tpu-deepseek4.md), on v6e chips. Only a build for tests starts them |

**In a hurry?** Open [the targets](../../engines/llama31/tpu/src/lib.rs), [one launch](../../std/backends/compiled/src/seam/memory/launch.rs) and [one program's text](../../std/lowerings/stablehlo/texts/llama_gate_32_rows.mlir). The reasons are in [the design](compiled-steps.md), and [the split over the chips](split-over-chips.md) has a page of its own.

**Words used here.** **G2** is the model's graph after it was cut and optimized; Coral checks it against the model. A **unit** is one step of an execution plan. A **contract** says which bytes a unit reads and writes and which operators it computes. A program takes an array **donated** when it may write its result into the same memory.

## Follow one step

A step of Llama, from a request to the chips and back. The first five links are the code of every Coral server.

| | What happens | Where |
| --- | --- | --- |
| 1 | A request comes in | `POST /v1/completions`, [server/frontends/openai](../../server/frontends/openai/src/transport/mod.rs) |
| 2 | The server's loop picks a batch and hands it to the checked session | `submit_batch`, [active_requests.rs](../../runtime/session/src/execution_state/checked_execution/active_requests.rs) |
| 3 | The session writes the step's tables and sends the plan | `submit`, [submit.rs](../../runtime/execution/src/session/path/submit.rs) |
| 4 | For each unit of the plan the runner makes one launch | [events.rs](../../runtime/runner/src/runner/record/events.rs) |
| 5 | The device has no graphs and no communicators, so a small wrapper makes a whole backend of it | `EagerBackend`, [eager.rs](../../runtime/plugin/src/plugin/eager.rs) |
| 6 | The backend finds the program by the digest of its text. The start has held its data to the launch's contract by then | [submits.rs](../../std/backends/compiled/src/seam/submits.rs); `check_plans`, [plans.rs](../../std/backends/compiled-fit/src/plans.rs) |
| 7 | The launch points at ranges of memory; the backend finds the whole array on each | [launch.rs](../../std/backends/compiled/src/seam/memory/launch.rs) |
| 8 | It gives the pages away for good and lends the rest | `execute`, [steps.rs](../../std/backends/compiled/src/own/calls/steps.rs) |
| 9 | The driver compares every argument with what the program takes | `execute`, [driver.rs](../../std/backends/pjrt/src/objects/driver.rs) |
| 10 | One call of the vendor's library runs the program on all eight chips. Of the crates written for this device it alone has `unsafe`, and what it promises is believed | [exec.rs](../../std/drivers/pjrt/src/exec.rs), [library.rs](../../std/drivers/pjrt/src/library.rs) |
| 11 | The new arrays are laid over their ranges, and the pages are back in place | [after.rs](../../std/backends/compiled/src/seam/memory/settle/after.rs) |
| 12 | The token is read back, and counts once every earlier call has ended well. The session then delivers it | [copies.rs](../../std/backends/compiled/src/seam/memory/copies.rs), [ends.rs](../../std/backends/compiled/src/seam/ends.rs), [checked_execution.rs](../../runtime/session/src/execution_state/checked_execution.rs) |

## Six things to look at

### (a) One backend for compiled programs
It gives a program whole arrays, and takes pages of keys and values back in place, as whole numbers so that every bit stays.
- **Look at** [the whole backend](../../std/backends/compiled/src/seam.rs).
- **Proved,** over what a driver promises ([driver.rs](../../std/backends/compiled-driver/src/driver.rs)). The [TPU driver](../../std/backends/pjrt/src/objects/driver.rs) keeps those promises if the library keeps its word.
- **A planted fault:** pages given back as floats ([tests.rs](../../std/backends/compiled/src/seam/tests.rs)). The start refuses them.

### (b) The split over eight chips is checked
The plan has a rank a chip, and Coral checks each slice of a weight and each join against G2, as for several GPUs.
- **Look at** [the start's plan check](../../plan/verifier/src/verify.rs), and at which chip an array lies on, asked by [checked code](../../std/backends/compiled-fit/src/plans.rs) too.
- **Planted faults:** [wrong slices of the real Llama](../../tests/plans/tests/mesh/wrong_slices.rs), and through a small server [a rank that loads another rank's slice](../../tests/tpu-sim/tests/ranks_faults.rs). Each is refused for its own reason.
- **Right words do not show a right split.** With two ranks' parts of one weight exchanged on the chips a server still gave the same word.

### (c) Merged units
A pass joins neighbouring units, so that a step is a few calls and not hundreds. On v6e the whole step is one unit, where every row gives a token.
- **Look at** [the merge pass](../../std/planners/lm/src/merge/mod.rs).
- **No proof is needed of the pass:** the plan verifier judges what comes out. Proved is the check that a merged unit's contract is [the one that its declared parts have together](../../plan/devices/src/declared.rs). That one program does what its parts do is trusted.
- **Planted faults:** [a merged unit that hides a read](../../tests/plans/tests/merged/small_llama.rs), [parts exchanged in one](../../tests/tpu-sim/tests/merged_faults.rs), [joins written by hand](../../plan/devices/tests/joined.rs).

### (d) A chain of proofs, from the claim to the driver
| Link | Where | State |
| --- | --- | --- |
| The claim: what a client may rely on | `release_claim`, [claim.rs](../../core/spec/src/claim.rs) | the same for every device |
| A session gives the claim | `serves`, [theorem.rs](../../runtime/session/src/execution_state/theorem.rs) | proved, as for GPUs |
| It does so over a device that has no graphs | `eager_session_serves`, [top.rs](../../std/backends/compiled-skeleton/src/top.rs) | proved |
| The start takes only files that are pinned, and a text for each launch | `MeshTarget`, [target.rs](../../std/devices/tpu/src/target.rs) | proved |
| A right list of program runs meets what the claim assumes of a device | `theorem_device_assumptions`, [history.rs](../../std/backends/compiled-model/src/history.rs) | proved |
| The backend keeps a log of its calls, and can write no line for a call that the driver did not get | `CompiledDevice`, [seam.rs](../../std/backends/compiled/src/seam.rs); [device_story.rs](../../std/backends/compiled-records/src/device_story.rs) | proved |
| That log is a run of the model above | `v6e_session_is_a_run`, `v5e_session_is_a_run`, [story.rs](../../tests/witness/tpu-root/src/story.rs) | proved, from what [the page of `tpu-v6e`](../guarantee/05k-target-tpu-v6e.md#what-is-believed) names |
| A program computes what its contract says | `meets_unit`, [unit.rs](../../std/lowerings/stablehlo/src/meaning/unit.rs) | **trusted**, as a GPU kernel is |
| XLA, the library and the chips do what the text says | [xla-program-contract](../../trust/assumptions/xla-program-contract.md) | **trusted** |
| Each call of the driver is one call of the library, in the same order | `theorem_told_from_the_library`, [driver.rs](../../std/backends/pjrt/src/objects/driver.rs) | proved |
| The binding makes the call that it names, and the library keeps its word | `PluginCalls`, [library.rs](../../std/drivers/pjrt/src/library.rs), [its premises](../../trust/assumptions/std/drivers/pjrt.md) | **trusted** |

### (e) From the graph to the text that XLA compiles
Rust writes the text of a unit from its contract. No model is exported from Python or JAX.
- **Look at** [one gate of Llama, from the graph to its text](../../std/lowerings/stablehlo/README.md).
- **Proved of the emitter:** how a text is built, and the operators that [its page of proofs](../../std/lowerings/stablehlo/src/proofs/README.md) lists, each by itself and rounding aside. The emitter itself proves for no unit of a served plan that its text does what the contract says.
- **For a text that is given there is a check that is proved** (`check_text`). It is run outside the server and took the 26 texts of `tpu-v6e`. No start makes it, so nothing that a server does rests on it. Of bytes it speaks as a chip computes them: it writes nowhere but where its contract lets it write, what it only copies is exact, and the facts on whole numbers hold that the contract gives afterwards; and not of which row's key or value lies at which of these places. Of the other numbers of nearly every step it says nothing, whatever the weights are: it speaks there of runs that leave each exact number in two bytes. [The page of `tpu-v6e`](../guarantee/05k-target-tpu-v6e.md#what-stands-behind-a-programs-text) has its limits.
- **The seven texts of `tpu` have no such check.** An older form of the emitter wrote them.
- **Open:** if the backend holds the data of the module that the emitter finished, both are proved to mean the same program. That it holds that module's data, and that the start's text is the emitter's, is not proved. The start checks that the data are what the first lines of the text say.
- **A planted fault:** [a joined product that is not as declared](../../tests/plans/tests/mesh/start.rs).

### (f) Planted faults are refused
Before a program runs, and by name. Each file has the right case beside the wrong ones.
- [Wrong cuts](../../tests/tpu-sim/tests/ranks_faults.rs), [wrong programs](../../tests/tpu-sim/tests/merged_faults.rs), [a program's data against its contract](../../std/backends/compiled-fit/tests/fit.rs).
- By proof: the files in [config/planted-faults](../../config/planted-faults) change one line of a proved crate each, and Verus has to refuse it. None is planted in the binding of the library, which has nothing to prove.

## Where the limits stand
- What is believed, sentence by sentence: [xla-program-contract.md](../../trust/assumptions/xla-program-contract.md) and [pjrt.md](../../trust/assumptions/std/drivers/pjrt.md).
- What nobody has shown of each target: the last list but one on [its](../guarantee/05k-target-tpu-v6e.md#what-nobody-has-shown) [page](../guarantee/05k-target-tpu.md#what-nobody-has-shown). One wrong word of the v5e server is told there, and what is known of its cause.
- What the design leaves open: [compiled steps](compiled-steps.md#9-open).
- **That a kernel keeps the requests of a step apart no proof sees,** and a run of right words does not show it. What was asked of the attention's kernel stands on the targets' pages.
