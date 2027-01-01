//! **The MI210, as the shared boot takes it** (plain Rust, no proof): what every application on the
//! card shares ([`CARD`]): its driver's list, its kernel table, its groups of files and its serving
//! root, whose checked startup (`coral_shared_mi210::open`) holds the pins and does every check
//! that counts. An application names this card and gives the rest: its model, its plans, its
//! settings and what was measured. This crate names no model, holds no list of applications, no
//! certified plan, no device and no pin.
#![forbid(unsafe_code)]

use coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS;
use coral_server_startup::{
    free_host_memory, Card, CardKernels, CopyPacing, Files, Root, MultiGpu, TargetGroup,
};
use std::time::Duration;

mod gpus;
mod session;

/// **What opening RCCL takes of the host's memory for a moment**: its file has the code of every
/// AMD GPU in one packed block, 584,951,233 bytes, and as the file is loaded ROCm unpacks all of
/// it, 6,574,118,640 bytes by the block's own head, and copies the result once. So it was seen on
/// two MI210s: 13.1 GB more for seven seconds. It is of the file with the SHA-256
/// `807affd2..c5c17fe4` (`pins::RCCL` of coral-device-mi210): another file asks for its own number,
/// and `tests/plans/tests/load_takes.rs` is red until it has one.
pub const RCCL_OPENING_BYTES: u64 = 2 * 6_574_118_640;

/// **The device memory that the sums of two MI210s take on each**: the stage of 128 rows of 5,376
/// numbers, the flags of 8,192 captured sums, and a table of two addresses. They stand in the
/// tuner's file (`std/kernels/mi210/kernels/rccl/tuner/sum_two/sum_two.c`), which takes them as the
/// group joins.
const SUMS_OF_TWO_BYTES: u64 = 41_222_272;

/// **How many pages are copied to the host's memory or back at once, and what one is taken to cost,
/// until a server has timed a step and a page: for a model with which nobody has measured it.**
/// Reckoned: a page of 2 MiB takes some 84 us over PCIe 4.0 at 25 GB/s. A model with pages of
/// another size, or whose times were read, states its own.
pub const FIRST_COPIES: CopyPacing = CopyPacing {
    pages: 64,
    page_time: Duration::from_micros(90),
};

/// **The card**, as the shared boot takes it.
pub const CARD: Card = Card {
    device_noun: "MI210",
    most_ranks: 1,
    gpus: gpus::gpus,
    host_memory: free_host_memory,
    nodes_memory: gpus::nodes_memory,
    card_memory: gpus::card_memory,
    kernels: CardKernels {
        manifests: Files::Folder("gfx90a/manifests"),
        digests: LAUNCH_DIGESTS,
        object_suffix: ".hsaco",
    },
    groups: &[
        TargetGroup {
            name: "pick manifests",
            files: Files::Folder("hipblaslt/manifests"),
        },
        TargetGroup {
            name: "ROCm closure",
            files: Files::Listed {
                list: "rocm/closure-files",
                root: "--rocm",
            },
        },
        TargetGroup {
            name: "hipBLASLt",
            files: Files::Listed {
                list: "hipblaslt/library-files",
                root: "--lt-root",
            },
        },
    ],
    several: Some(MultiGpu {
        name: "collective library",
        files: &[("--rccl", "librccl.so.1"), ("--tuner", "coral_tuner.so")],
        max_in_flight_batches: coral_shared_mi210::SEVERAL_DEPTH as u32,
        // The start asks for a group of several alone, and each band table that a group opens under
        // is for two.
        library_bytes: |_| SUMS_OF_TWO_BYTES,
        opening_bytes: RCCL_OPENING_BYTES,
        check_library_capacity: |_, _| Ok(None),
    }),
    host_copies_seen: true,
    // It was never run on this card.
    several_beside_a_window: false,
    several_beside_states: false,
    load_holds: None,
    chips: None,
    root: Root {
        constants: coral_shared_mi210::constants,
        runtime: coral_shared_mi210::rocm_closure,
        sha256: coral_shared_mi210::sha256,
        file_digest: coral_shared_mi210::file_digest,
        built_for_avx2: coral_shared_mi210::built_for_avx2,
        operator_descriptions: coral_shared_mi210::operator_descriptions(),
        look_first: coral_shared_mi210::look_first,
        open: session::open,
        // No list of drivers is kept for this card, so there is none to be off.
        untested_driver: None,
    },
};

#[cfg(test)]
mod tests {
    /// **The start counts what the C file takes**: its own numbers, and their sum.
    #[test]
    fn the_sums_bytes_are_those_of_the_file() {
        const FILE: &str =
            include_str!("../../../../std/kernels/mi210/kernels/rccl/tuner/sum_two/sum_two.c");
        let of = |name: &str| {
            let line = FILE
                .lines()
                .find_map(|l| l.strip_prefix(&format!("#define {name} ")));
            line.and_then(|n| n.parse::<u64>().ok())
                .unwrap_or_else(|| panic!("no number {name}"))
        };
        assert!(FILE.contains("#define BYTES (STAGE + PLACES * SIGNAL + 128)\n"));
        assert_eq!(
            super::SUMS_OF_TWO_BYTES,
            of("STAGE") + of("PLACES") * of("SIGNAL") + 128
        );
    }
}
