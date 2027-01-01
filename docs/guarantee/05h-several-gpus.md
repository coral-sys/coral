**A session may have more than one GPU.** A session's handles are made in one
place (`OpenedDevices::open`, `runtime/plugin/src/plugin/open.rs`), which
takes a deployment that `verify_deployment` accepted, with any number of devices,
all of one node and opened by one process. When a device asks for a group or a
plan runs a collective, it also checks, before any device joins, that the devices
which ask for one communicator are one whole group of their own
(`groups_refusal`); that others are refused is tested on the CPU and on the fake
driver (`communicator.rs`), on no GPU. A GPU may belong to no group; a
collective needs one GPU for each of its ranks, each joined. No backend joins
more than one communicator a device today.

No copy goes from one GPU to another by itself. `release_claim` says on no condition that each copy which a GPU was given is
between that GPU and the host, and stands alone (`copy_alone`, `core/spec/src/claim.rs`, `core/spec/src/execution/session.rs`). What goes from GPU to GPU goes by a
collective, whose launches name their communicator and their rank.

The MI210's own startup takes as many GPUs as its config names and the plans have
(`openers_by`, `std/backends/gpu-init/src/target.rs`). It refuses by name no GPU, one
named twice, and a collective library that is missing or off its pin. RCCL's
settings are measured for two GPUs only, so another number is refused as the
library opens. That each rank is on the GPU named for it is tested, not proved.
These refusals were tested with two GPUs on the fake driver only
(`open_two_gpus.rs`). No target serves on two H100s; a test build
opened two of them, and none has served a token there. One target serves on four H100s
([its page](05k-target-h100-deepseek4-drafts.md)); test builds opened four, served and closed there. That two real MI210s open, serve and close was seen in one run of the served
build without the test flag (job 628227, commit f3a6428b, fixed lists of prompts) and in two runs of
test builds (jobs 628059 and 628069). No test of the repository shows it.

The H100's and the MI210's own startup (`std/backends/gpu-init`, `openers_by`), by which every server and every root opens, refuses several GPUs, before one opens, when no plan launches a collective over all of them.

Before a GPU opens, the verified startup of either card asks the certified plan for the pointers
that a kernel's build keeps in 32 bits: no buffer ends more than 2^31 - 2 bytes
past one, at any size that the plan admits, else the plan is refused. That is proved
(`lemma_suits_reach`, `std/backends/gpu-init/src/target.rs`), given that the kernels'
manifests mark every such pointer ([section 5.2](50-trust.md), assumption
`kernel-contracts`). None of this is asked of a matrix product or a collective, calls
into a vendor's library: those libraries' own kernels are believed. Nor is it asked
how far before such a pointer a kernel reaches; the kernel's test covers that.
The verified startup also asks that each number and each pointer that a kernel's launch passes
is a multiple of the number that the kernel's build took for granted, at any size that
the plan admits (`lemma_suits_multiple`, in the same file), given that the manifest
states that number. A matrix product has to pass the six words that its library takes,
each of the right kind; no multiple is asked of them on the MI210, where none was
measured. On the H100 each operand has to be a multiple of 16 bytes and the workspace one of 256, as cuBLASLt itself asks.
Nothing is asked of a collective. A kernel that asks for more shared memory than a work group has is refused.
So is one whose manifest names a larger cluster of blocks than the GPU runs together, 8 on the H100 and 1 on the
MI210 (`lemma_suits_together`, in the same file), and a plan that launches one with a grid that is not whole
clusters (`lemma_suits_clusters`). That the manifest names the right cluster is given. So are the GPU's own numbers,
the 8 and the 1 and the shared memory that a work group has: each is written down once for a card (`blocks_together` and
`block_shared`, `std/devices/h100/src/vendor.rs` and `std/devices/mi210/src/vendor.rs`), and no proof says that the GPU has it.
Where a kernel takes a tensor map (128 bytes that describe a block of GPU memory; the
MI210 has none), the startup asks that the whole block lies in the buffer that the map's
address names, at any size that the plan admits, and that a map that the kernel writes
through lies in what its contract declares as written. That is proved too
(`lemma_suits_box`, in the same file), given that the manifest states the map's sizes and
which arguments carry them; a manifest that does not say them is refused as its files are
read (`ManifestFault::Map`, `std/backends/gpu/src/files.rs`). It is not asked which bytes of a map a kernel reads: the
kernel's test covers that.
Which kernels of a served target have a parameter that is a tensor map, and whether they read it, is on the target's page. The kernels inside cuBLASLt were not read for this.
The first two refusals are tested with one GPU on the fake driver
(`tests/fake-driver/tests/marked_pointers.rs`), the rules themselves on the
CPU (`plan/devices/tests/marked_pointers.rs`, `std/backends/gpu/tests/marks.rs`).

A start of a group ends when a rank's join is refused: the others' joins return
within a limit, tested on the fake driver only (`refused_join.rs`). A thread that
is still inside the library's call then stays until the process ends, with all it
uses. Every GPU whose rank had joined by then is closed: asked to abort, waited
for, its communicator ended (`join_all`, `runtime/plugin/src/plugin/open_group.rs`).
It is proved which handles that close is of; that their communicators end is
tested. If the close fails, those GPUs are given up. The communicator of a rank
that panicked after it had joined is not ended.

A session closes when one GPU's half of a collective was queued and the other's
was refused: abort on every handle, then drain, then free the rest. It is tested
on the fake driver with a fault at every vendor call (`teardown.rs`), and was run
by hand twice, each time in one process on two MI210s of one node:

- The device calls alone (`abort_probe`, `tests/hardware/simt-capture`, at
  58128d5d; the record is `release/witness-runs/mi210-abort-probe-hip.txt`):
  half of an all-reduce queued, captured graphs alive, and the half also a
  replay of such a graph. Every drain ended, at 8 KiB and 160 KiB (RCCL's LL
  protocol) and at 1 MiB (its Simple protocol). Half of an all-gather was tried
  too, called directly and never as a captured graph (`mi210-gather-probe`):
  every drain ended, at 8 KiB, 125 KiB and 1 MiB from each GPU (RCCL's Simple
  protocol). What the lone half stored was not looked at.
- The engine's own close (job 627487, at 8b1ed75c, a test branch that is not on
  main): the served Llama 3.1 8B plans, a replay on one GPU refused after the
  other had queued its replay of a graph with 65 collectives. The close gave Ok
  after 3.3 s. With the aborts skipped the drain still waited after 60 s, when the
  process ended itself. It was a test build on which Verus
  was not run: it is evidence for no kernel.

**After an abort, a session of several GPUs may be unable to end cleanly; the
process then ends (`_exit(4)`).** Seen by hand on two MI210s of one node (job
629706, 25 December 2026), for a collective of a replay that was still running,
or started, some half a second or more after the abort: RCCL's kernel then wrote
to unmapped memory, and every later call of the process on either GPU gave an
error. Seen where one GPU's collectives started only after the abort (17 of 17
trials, two of them with one record), and without that where three or five
records of 65 collectives were queued on one GPU and none on the other (4 of 4).
One and two such records with no late GPU ended well (4 of 4); those graphs had
one kernel beside their collectives. A served step has several hundred. With the
other GPU idle, 12 of 12 served steps of Llama 3.1 8B ended well (job 629706;
one more before, job 627487): the smallest was over 0.30 to 0.31 s after the
abort, the largest, 2,048 batch tokens, 0.44 to 0.47 s, and in other trials the library
began to take the other GPU's connections down at 0.55 s at the earliest. A
longer step does fault: steps of 4,816 batch tokens on Llama 3.1 8B write to
unmapped memory after an abort when only one GPU's half has been sent. Other
models and slower GPUs have not been tested.
With a late GPU a served step does fault: one step on each GPU, the second GPU
held up by other work until about a second after the abort (job 629794, 25
December 2026, the smallest step and the largest, 5 of 5 trials). The late GPU
wrote to unmapped memory as its first collective began, 0.90 to 0.94 s after the
abort; the other GPU's step was over by then. Two served steps one after the
other, with the other GPU idle, faulted in 6 of 11 trials of that job, the
earliest 0.55 s after the abort, less than 0.1 s after the largest single step
had ended: a clean end is chance. Two such steps on each GPU, the second GPU late
by about a second, faulted in 5 of 5, 0.91 to 0.96 s after the abort. In none
of the trials of the two jobs did a wait or a query give a `Done` after the
abort. After a fault a drain fails, so every GPU of the session is given up.
That none of our memory is freed then is read in the code and tested on the fake
driver (`tests/fake-driver/tests/late_gpu.rs`); that none is mapped anew before
the process ends is read in the code. The end with code 4 was seen after each of
the sixteen faults of job 629794, within half a second and with no hang, in a test
program that closes with the engine's own close and ends as the server's command
does; that ROCm itself does not end the process first was seen in these trials
alone. The server opens one session per process: a program that opens a second
session on other GPUs after such an exit is not covered.

**Observed with clients connected (not proved):** in six starts on two MI210s
(Llama 3.1 8B) with planted replay faults on a long step while 16 clients
waited, every server exited (four with code 4 after a memory fault when only
one GPU's half had been sent, two with code 3 otherwise) and closed its port,
every client received an error event, and no wrong token was seen (each
answer's last 12 tokens, 870 of 870, matched a healthy server of the same
build). Natural GPU failures, Gemma 3, and H100s were not tried (`fake_serve.rs`
covers a client and one GPU on the fake driver).

**How many records may be in flight on several GPUs is a constant of each
target's checked root** (`SEVERAL_DEPTH`). The session's creation refuses more, by a
proved check (`check_several`, `runtime/session`). The MI210's is two,
since it was tried with two on that card, in the trials above; it is served with
one. The H100's is one. The
server's loop has one in flight on several GPUs and refuses to start with more,
whatever the root allows; on one GPU it has more only for a model whose plans take a
token from the GPU before the host has read it, and no served model has such plans. The number is about how the
process ends after an abort. That no token of a record after an aborted one is
delivered holds for every number by the code of the session, not by a proof: once
an abort has begun, no wait and no query answers that a record is done (trusted,
assumption `simt-launch`). A test has one record after the aborted one.

**With more than one record in flight, no collective of a step is called plainly
beside one that another record's captured graph replays.** NVIDIA does not support
that under our settings, and AMD's documentation does not speak of it. A session that may have two
is refused at its creation if a plan with a collective has a launch that was not captured, and a record
of such a plan that could not be replayed is refused before anything of it is
sent. So each launch of a record with a collective that was sent whole is a replay; that is proved
(`lemma_collective_replayed`, `runtime/execution/src/session/path/graphs.rs`). With one record in flight, all that is served, nothing is asked.

No run shows any of this over more than one node. On four H100s test builds served and closed cleanly; no abort, no late GPU and no
lost half of a collective was tried there in a server. None
shows, on any number of GPUs, that an aborted half writes no memory after its
event completed; that is trusted (assumption `simt-launch`), and the close frees memory
on it.

**A collective can fail unseen.** A collective that fails inside a GPU kernel
while its event completes is not noticed: its `Done` stands and its result may be
wrong. We trust that this does not happen. The library's error call,
`ncclCommGetAsyncError`, does not record such a failure, and nothing here makes
that call. It must be made before a run uses a connection over the library's
network transport (between nodes, or inside one node where the library falls
back to it), a communicator that does not block, or another version of the
library.
