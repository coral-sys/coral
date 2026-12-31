# coral_tuner (H100 NCCL tuner plugin)

The tuner plugin NCCL loads (`NCCL_TUNER_PLUGIN`, interface `ncclTuner_v4`) to run each collective call with the algorithm and
protocol the deployment's band table names for the call's operation and byte count. It never sets a channel count. The table comes
from `CORAL_COLL_BANDS`; the served ones are `BANDS` (two GPUs) and `BANDS_FOUR` in `std/devices/h100/src/collectives.rs`.

It is the twin of RCCL's (`std/kernels/mi210/kernels/rccl/tuner`, whose README says the table's grammar and what is refused) with two
differences: the table may name LL128, which NCCL runs on an H100, and a refusal is logged at NCCL's WARN level, 2 (RCCL's is 3). It is
a file of its own because RCCL's digest stands in the launch digest of each MI210 collective: one file for both would change these digests.

Against NCCL 2.30.7: it asks for v6 and v5 of the interface first, then for v4 (`src/plugin/tuner.cc`); it counts a call's bytes as the element
size times `ncclFuncMaxSendRecvCount`, so an all-gather's whole receive buffer (`src/enqueue.cc`). On 24 December 2026 a compile check held the plugin's
types and numbers against that version's own header, a planted wrong number failed it, and a build from nearly this source forced ring, tree and NVLS on two to eight H100s.

Build (the pinned bytes, in the CI image, so the toolchain is recorded and the build reproduces):

    ci/in-image.sh bash coral/std/kernels/h100/kernels/nccl/tuner/build.sh <out.so>

Image `llm-eq-ci:67c8b16e65c5` (GCC 13.3.0, GNU ld 2.42, glibc 2.39): two clean builds give
`5a1e1dc01036403a421b059aba876a58d0d5a028d1a86294b2ab12fe37712e92`, the pin (`NcclTuner`, `std/drivers/cuda/src/nccl/tuner.rs`).

CPU checks: `test.sh`, plain and under ThreadSanitizer (the kbuild gate runs it with `--no-race`): every band of the served tables with both sides of each
edge, a miss, an ignored pair, the ABI's dimensions, the malformed tables, two nodes, the log level, the counters, and two communicators at once, for a group of two ranks and for one of four.

**No served target opens this file:** it is the plugin of a group of two, and the target on four H100s opens the library below, which has this source in it.
What would show these bytes on a card is a run on two H100s in which NCCL takes the plugin and each of the nine lines of the band table of two gives its
forced pair. A changed file is another digest, here and in the library below.

## The sum of four GPUs (`sum_four/`)

A second library, for a group of four: this plug-in, and beside it a sum of its own for the small all-reduces of DeepSeek-V4-Flash's steps, which it puts in the place of NCCL's launch, for up to 4,096 rows. It is the pin `SumsTuner`
(`std/drivers/cuda/src/nccl/tuner.rs`), and the server of `h100-deepseek4-drafts` opens it.
The four cards have to record the same sums in the same order: each call for a small sum, captured or not, takes the next place of its size, and one card that records alone waits until its bound: a block that has waited 75 s for another card, by its own card's clock, traps, and its launch fails.

- `sum_own.cu`, `sum_large.cu`: the two kernels, for few rows and for many. `await.h`: their one wait for another card, with its bound. `sum_four.c`: when they stand in for NCCL's, and what the ranks agree on. `object.S`: their objects, inside the library.
- `sum_four_test.c`, `fake_cuda.c`: the library on four pretend cards, with the planted faults that each has to fail.
- `build.sh OUT`: all of it in the pinned image of nvcc, without a network or a card. It ends with the library's own SHA-256 and refuses another one.
