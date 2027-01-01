## 3. Layers and owners: backends

**A GPU's backend is one type over its vendor's driver.** `std/backends/gpu` (coral-backend-gpu) holds the verified handle `SimtCore<V>` over one
GPU, `Gpu<V>`, for any SIMT GPU: queues, copies, captures and collectives, with their proofs, once. `V` is the vendor's driver: a type of a trusted
binding (`std/drivers/hip`, `std/drivers/cuda`) that implements the traits of `std/drivers/ffi/src/gpu.rs` (`VendorDriver`). What opens a GPU
and its libraries is in a crate for each vendor, `std/backends/hip` and `std/backends/cuda`: a few trusted calls that promise nothing, which only
the device's startup may make. So a device's startup, the support of its card and its applications hold the code of their own vendor alone, over their whole dependency trees (rule
`own-vendor` of `tools/hygiene.py`). A new vendor is a binding, such a crate and a startup, and edits none of the shared ones.

**What a card's collective library takes for itself is a value, one for each plug-in and by its name, never a question for the number of GPUs.** While every group
on a card opens with one plug-in, the card has one such value (`Several`), as the MI210 has. A second plug-in brings a second value with a name of its own, as `NCCL_OF_FOUR` stands
beside `NCCL` on the H100, and the target names the one that its group opens with.

**A device without graph capture and without collectives is a backend too.** Its author writes its memory, its streams and its records, and one step more: the handle can be marked
unusable. A wrapper in `runtime/plugin`, proved once for every such device, makes a whole backend of it (`EagerBackend`). It serves plans that ask for neither. A plan that asks for a graph is refused as the
session opens, one with a collective before a device opens, each by name; nobody falls back by itself. The wrapper sees no abort of another handle. It needs none, since a session has one
backend type and nothing outside it may abort its work.

**A device that runs compiled programs is such a backend, one for every vendor of such devices.** `std/backends/compiled` (coral-backend-compiled) holds `CompiledDevice<D>`: the session's ranges with whole arrays laid over them, the launches, the record and the ends. `D` is the vendor's driver, a
`ProgramDriver` that loads a program, sends an array, executes, waits and reads back; for a TPU that is `std/backends/pjrt` over the trusted binding `std/drivers/pjrt`. A launch names its program by the digest of its text. The programs are compiled ahead of time. Those of `tpu-v6e` have texts that `std/lowerings/stablehlo` writes from each unit's
contract; the seven of `tpu` were written by an earlier form of it that is not in this tree. The attention inside them is the published kernel of vLLM's TPU project. The backend is checked over the driver's promises. **Two targets on such a device are on the served list**, both of Llama 3.1 8B on eight TPU chips. Neither is claimed yet: no TPU has run the server that this tree builds. ([`tpu`](../guarantee/05k-target-tpu.md), [`tpu-v6e`](../guarantee/05k-target-tpu-v6e.md)). How such a server is made says [the design](../designs/compiled-steps.md).

**A device call that failed says why in one type.** Every backend answers with a `Fault` (`runtime/plugin`): whether the call reached the device,
whose word it is (a rule of the contract, a limit of the backend, or the driver), the cause in words, the launch or copy it is about, and the
driver's own code when the driver spoke. A proof reads the first alone; the rest is for the operator. The server gets all of it as plain data
(`FaultWire`, `DeviceFaultWire`), and its last line tells it: when devices did not close after a refused start, when a GPU fails while the server serves,
and when the close of a running session fails. The first cause stays; a failed close is told after it. A check of the server's own that stops the
session says so in words of its own, since no device failed. A failed submission and a failed close do not say yet which GPU it was.

**A start that was refused says whether every GPU came to rest.** Each GPU that was open is closed by name. One is held (`UnclosedDevice`) when its close
failed, its join was given up, or the thread that had it panicked. The refusal of a verified startup
(`TargetNotOpened`) carries that beside its reason, and so does that of a session that did not start (`NotStarted`). If a GPU is held, the server
says why and ends at once with exit code 4 (`NOT_AT_REST`), without the vendor's exit code, which could wait for that GPU for ever. Else it ends as after any refusal, with 2.

**A hung GPU ends its whole session.** One watch a session (`SessionAbort` in `std/backends/gpu`), a thread with a slot for each GPU (`Place` in `std/backends/gpu/src/device/watch.rs`), sees every
vendor call that may stand still: each goes in through its GPU's slot, with a limit of its own. The limit of a plan invocation is the target's
(`BootConfig::step_limit_secs`). On several GPUs a late call, or a GPU that failed, ends the session as a whole: one function raises the session's flag
and begins every abort, and from then on no GPU of the session gives a result, and no token that the host reads reaches a client. One GPU has nothing to
abort: a plan invocation that comes back late is good. If a call does not come back after all, the process ends with exit code 4.
