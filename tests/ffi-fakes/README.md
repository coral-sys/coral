# coral-ffi-fakes

## Role
Test fakes for the FFI crates' unit tests: a fake vendor runtime (`test_support`: every entry point succeeds and does
nothing, and `set_device` records the calling thread's current device) and a stub vendor library (`stub_library`: one
no-op C function per name a binding passes to `LoadedLibrary::get`, so a CPU test runs the real symbol loader). For a CPU run of a whole backend, a recording fake of each vendor.

## Trust
Test code, outside the trusted base (`std/drivers/`, `support/`): only the dev-dependencies of `coral-driver-cuda` and
`coral-driver-hip`, and `coral-fake-driver`, which no other crate may reach, name it, so it never compiles into a serving build. It uses `unsafe` to write through a fake
entry point's out-pointers and to load symbols from the stub library; lint rule `tcb-unsafe` names the paths
outside `std/drivers` that may, this crate's among them.

## Entry points
`coral_ffi_fakes::test_support::{fake_syms, current_device, set_current_device}` and
`coral_ffi_fakes::stub_library::{bound_symbols, get_args, stub_library, get_each}`. For a CPU run of a backend: `recorder`,
`graph` and `rccl` (the recording vendor), `bodies::give_body` (what one fake kernel writes) and `faults::fail` (one call of one
GPU fails, by the call's name).

**NVIDIA** (`cuda`): the same recorder behind the driver's and cuBLASLt's entry points; `coral_fake_driver::fake_cuda_device` opens
a `Gpu` on it. How a captured graph reads back is taken from eleven Llama steps that an H100 captured (`cuda::STEPS`), and what a
captured product is, a test says with its algorithm (`cuda::accept`):

| `Product` | Nodes | Edge inside the product |
| --- | --- | --- |
| `One` | a kernel with null `kernelParams` | none |
| `Cleared` | a memset of the workspace's first 4 bytes, then that kernel | plain |
| `Split` | that kernel, then a second one that sums up its parts, with `kernelParams` | typed: port 1, programmatic |

It refuses a workspace off 256 bytes, A, B or D off 16, an algorithm that no test accepted and a function that none registered. A call or an
attribute that it does not know ends the process by name; cooperative launches and launches that start early are among them. A launch in a cluster
it takes, for a kernel built for one. NCCL's entry points are not among these: they are `nccl`'s.

**NCCL** (`nccl`): RCCL's fake under the rules that two H100s showed. `coral_fake_driver::fake_nccl` puts it under NCCL's binding. A first call on a
communicator inside a capture voids it: the call returns 3, the capture's end 901, and there is no graph. A plain call before it opens the way: any of
all-reduce, all-gather, broadcast and reduce-scatter for all four, a send or a receive for those two. A captured call is one kernel here; that is made
up until somebody has listed what a call leaves in a graph under the served setting.


**Memory that is mapped chunk by chunk** (`mapped`, NVIDIA alone): the driver's eight calls (`cuMemCreate`, `cuMemMap` and their like) on the host's memory. A chunk keeps its bytes wherever it stands, and a new one's first
page is full of `0xa5`, since a driver gives memory as its last user left it. `set_unit(gpu, unit, advised)` says another unit than 2 MiB,
`refusals(gpu)` what was refused, each by its name, and `held(gpu)` how many reservations, chunks and mapped places there are. After `refuse_unmapped_arguments(gpu)` a launch that is given a reserved address where nothing
stands is refused too: not by itself, as a pool's first place may be empty.

**Work that never ends** (`hang`, either vendor):

| Call | What it does |
| --- | --- |
| `hang_next(gpu, until)` | the next launch, product or graph launch on that GPU is queued and never ends |
| `Until::Abort` | it ends once a communicator of that GPU is aborted; its events then read as done, though no kernel behind it ran |
| `Until::Released` | it ends only by `release(gpu)`, the test's clean-up |
| `left()`, `waits()` | the GPUs whose hang has not come yet; the host waits that are inside the vendor's call |

An event after it says "not ready" for ever and a host wait for it does not return, so such a wait belongs on a thread of its own. This is a GPU
that is gone. A collective whose other half was never issued is `rccl`'s: that wait fails by name after a grace. `rccl::hang` is a third case: one
rank's half of a collective is never done, so the peers hang too, and `rccl::hang::set_aborts` says how an abort lets go. That delay holds for
collectives alone: a GPU's own hang ends at once as the abort begins.
