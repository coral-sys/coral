# coral_tuner (MI210 RCCL tuner plugin)

The tuner plugin RCCL loads (`NCCL_TUNER_PLUGIN`, interface `ncclTuner_v4`) to run each collective call with the
algorithm and protocol the deployment's band table names for the call's operation and byte count. It never sets a
channel count: every communicator's channel capacity is the backend's `NCCL_MIN_CTAS` = `NCCL_MAX_CTAS`. The table comes
from `CORAL_COLL_BANDS`, which the HIP backend sets with the plugin and the rest of RCCL's environment before RCCL is
opened (`std/backends/hip/src/rccl.rs`, `rccl_env`); RCCL's open refuses any other value.

Table: `world=<ranks>` then `op:lo:hi:algo:proto` per band, joined by `;` (op `ar`, `ag`, `bc`; algo `ring`, `tree`;
proto `ll`, `simple`; bytes as RCCL counts a call for its tuner, the larger of its send and receive bytes on one rank,
so an all-gather's whole receive buffer; each operation's bands start at 0, follow each other with no gap or overlap
and end at `max`).

Right behind the world may stand `own:<bytes>`: captured sums of up to so many bytes are made by our own file and never
reach RCCL (below); the bands hold for all others.

It fails closed, never falling back to RCCL's own pick:
- init refuses, so the communicator does not form: an unreadable table (a non-digit, an overflowing or out-of-range
  number, trailing input, a sixth field, a gap, an overlap, a repeated or unfinished operation, an unknown word), a
  world other than the communicator's ranks, more than one node;
- a call no band covers, a band naming a pair RCCL cannot run for the call (LL128 on gfx90a), or a cost table of other
  dimensions than RCCL 2.27's 7 x 3 returns an error from `getCollInfo`, which RCCL returns from the collective.

Each communicator's table is its own (made at init, freed at destroy, never written after), so concurrent
communicators share nothing but two atomic counters: `coral_tuner_live` (contexts alive: the host's evidence that RCCL
initialized the plugin for each communicator, checked at each join) and `coral_tuner_calls` (calls it
chose a pair for, the hardware witness's evidence of the per-call path).

## Our own sums of two cards (`sum_two/`)

RCCL takes 19 to 38 us for a sum of 1 to 32 rows by its tree. The same file makes them by the kernel that vLLM uses there, `cross_device_reduce_1stage<bf16, 2>`, unedited: a card copies its part into a
stage that the other card can read, and the kernel adds both stages into the place of the result. Pictures with Gemma 3 27B got their words 3 to 7 % quicker by it at every load.

The driver gives the file RCCL's join, abort and all-reduce and calls its three in their place (`rccl::sums_from`), as it does for the sums of four H100s. What the file makes: sums of bf16 in a captured graph, a
whole number of 16 bytes, up to the table's `own:` bytes, of a group of two. All else goes to RCCL, on both cards alike; so do all sums where the cards cannot read each other's memory, and those past 8,192 captured ones.
What one card alone could see is refused: memory off 16 bytes, a second stream, unlike sizes. An abort writes over the flags that a sum waits for, so a card whose peer is gone comes free. A process that is killed needs none: AMD's driver takes the waiting kernels off both cards, seen on 29 December 2026 in seven kills amid such sums, after each of which the next process had both cards and right words. The first comment of `sum_two.c`
says why one stage is enough and how long a flag's count lasts; trust assumption `std/drivers/hip`, premise mi210-sums-of-two, says what is believed.

The two kernels stand in the file as `sum_two/objects.sha256` names them. `sum_two/objects.sh` builds them from their sources with ROCm 7.1.0, whose object is the one that was tried on cards.

Build (the pinned bytes, in the CI image, so the toolchain is recorded and the build reproduces):

    bash coral/std/kernels/mi210/kernels/rccl/tuner/sum_two/objects.sh objects
    ci/in-image.sh bash coral/std/kernels/mi210/kernels/rccl/tuner/build.sh coral_tuner.so objects

GCC 13.3.0, GNU ld 2.42, glibc 2.39: two clean builds give
`3e06971f94ecd6dfefd8bfbe040ac893085f57dd277b89367f1a3b8287952266`, the pin (`RcclTuner`, `std/drivers/hip/src/tuner.rs`).

CPU checks (`test.sh`, plain and under ThreadSanitizer; the kbuild gate runs `test.sh --no-race`, since
ThreadSanitizer cannot map its shadow under some pool containers' address randomization): every band of both reviewed tables (`BANDS`, `BANDS_TREE`) and each one's two all-reduce edges,
a miss and an ignored pair each returning an error with the cost table untouched, the ABI dimensions, nineteen
malformed tables each refused at init, two nodes refused, the counters, and two communicators initialized, used and
destroyed at once 2,000 times with no race reported (the plugin before this rewrite is reported: a data race on its
shared table).

`sum_two/test.sh`, which `test.sh` runs too: the sums on two pretend cards, right, and red with each of 13 planted faults.

Hardware (two MI210s, RCCL 2.27.7, the bands of the environment above; the file before our own sums stood in it): `coral_tuner_live` is 2 after both
ranks join and 0 when RCCL is not given the plugin (RCCL then uses its internal tuner, which the host refuses);
`coral_tuner_calls` rises by 2 per collective (one per rank); RCCL's tuning log shows the band's pair at both
all-reduce edges (163,840 B LL, 172,032 B Simple); the five broken-table cases each fail; against RCCL's own pick at
every deployed size the tuned run is never slower beyond noise and up to 39% faster.
