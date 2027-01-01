//! Startup settings shared by H100 applications.
//!
//! [`CARD`] provides GPU discovery, kernel manifests, vendor libraries and the default startup
//! routine. Each application supplies its model, plans and tuning settings. The checked startup
//! routine validates the deployment and file digests. This crate only describes the configuration.
//!
//! Applications with their own startup routine can reuse [`CUDA_RUNTIME`] and [`CUBLASLT`].
#![forbid(unsafe_code)]

use coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
use coral_server_startup::{
    free_host_memory, Card, CardKernels, CopyPacing, Files, Measured, OpenRoot, Root, MultiGpu,
    TargetGroup, UntestedDriver, UntestedDriverStart,
};
use std::time::Duration;

mod gpus;
mod session;
mod sums;

/// The files of the CUDA runtime, which every application on the card opens.
pub const CUDA_RUNTIME: TargetGroup = TargetGroup {
    name: "CUDA runtime",
    files: Files::Listed {
        list: "kernels/cuda/closure-files",
        root: "--cuda",
    },
};
/// The file of cuBLASLt, which every application on the card opens too.
pub const CUBLASLT: TargetGroup = TargetGroup {
    name: "cuBLASLt",
    files: Files::Listed {
        list: "kernels/cublaslt/library-files",
        root: "--lt-root",
    },
};

/// Load NCCL and its tuning plugin for multi-GPU execution. Plans that sum across four GPUs
/// require [`NCCL_OF_FOUR`] instead.
pub const NCCL: MultiGpu = MultiGpu {
    name: "collective library",
    files: &[("--nccl", "libnccl.so.2"), ("--tuner", "coral_tuner.so")],
    max_in_flight_batches: coral_shared_h100::SEVERAL_DEPTH as u32,
    library_bytes: |_| 0,
    // We have no estimate for host memory used during NCCL initialization.
    opening_bytes: 0,
    check_library_capacity: |_, plans| sums::none_of_four(plans),
};

/// Four-GPU reductions use Coral's kernels in the NCCL plugin. Startup reserves scratch space
/// on each GPU and checks that every planned reduction fits.
pub const NCCL_OF_FOUR: MultiGpu = MultiGpu {
    library_bytes: |_| sums::BYTES,
    check_library_capacity: |_, plans| sums::room(plans),
    ..NCCL
};

/// Initial batch size and estimated time per page for transfers between the host and GPU.
/// These estimates come from one H100 model. Page sizes vary by model, so the server adjusts
/// the pacing once it has timed a step and a page transfer.
pub const FIRST_COPIES: CopyPacing = CopyPacing {
    pages: 64,
    page_time: Duration::from_micros(90),
};

/// Fallback settings for models without H100 measurements. Applications can override each
/// field independently. By default, launches run sequentially and the server only tries draft
/// tokens from text when the user specifies a draft count.
pub const NOT_MEASURED: Measured = Measured {
    initial_copy_pacing: FIRST_COPIES,
    draft_prior: None,
    side_by_side_tokens: 0,
};

/// Startup with an NVIDIA driver that Coral was not tested on (`--allow-untested-driver`), by the
/// application's own `open` for such a driver.
pub const fn untested(open: OpenRoot) -> Option<UntestedDriverStart> {
    Some(UntestedDriverStart {
        unlisted: coral_shared_h100::unlisted_driver,
        open,
        opened: || {
            coral_shared_h100::untested_driver().map(|d| UntestedDriver {
                version: d.version().to_owned(),
                files: d.files().to_vec(),
                unchecked: d.unchecked().to_vec(),
            })
        },
    })
}

/// Single-GPU H100 configuration. Point `--kernels` at `std/kernels/h100` in the checkout.
pub const CARD: Card = Card {
    device_noun: "H100",
    most_ranks: 1,
    gpus: gpus::gpus,
    host_memory: free_host_memory,
    // CUDA does not tell us which NUMA node to check for available pinned memory.
    nodes_memory: || None,
    card_memory: || None,
    kernels: CardKernels {
        manifests: Files::CommittedList(coral_shared_h100::kernels()),
        digests: LAUNCH_DIGESTS,
        object_suffix: ".cubin",
    },
    groups: &[
        TargetGroup {
            name: "pick manifests",
            files: Files::CommittedList(coral_shared_h100::picks()),
        },
        TargetGroup {
            name: "struct tables",
            files: Files::CommittedList(coral_shared_h100::structs()),
        },
        CUDA_RUNTIME,
        CUBLASLT,
    ],
    // Multi-GPU applications override this with NCCL or NCCL_OF_FOUR.
    several: None,
    host_copies_seen: true,
    // It was never run on this card.
    several_beside_a_window: false,
    several_beside_states: false,
    load_holds: None,
    chips: None,
    root: Root {
        constants: coral_shared_h100::constants,
        runtime: coral_shared_h100::cuda_runtime,
        sha256: coral_shared_h100::sha256,
        file_digest: coral_shared_h100::file_digest,
        built_for_avx2: coral_shared_h100::built_for_avx2,
        operator_descriptions: coral_shared_h100::operator_descriptions(),
        // One GPU opens no collective library, so there are no variables of one to check.
        look_first: |_| Ok(()),
        open: session::open::<false>,
        untested_driver: untested(session::open::<true>),
    },
};

#[cfg(test)]
mod tests;
