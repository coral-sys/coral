//! **A mesh of eight TPU chips, as the shared boot takes it** (plain Rust, no proof): what
//! every application on the mesh shares ([`card`]): how the chips are found, its programs, its
//! groups of files and its serving root, whose checked startup (`coral_shared_tpu::open_v5e`, or
//! `coral_shared_tpu_v6e::open_v6e`: [`MeshKind`]) does every check that counts. The mesh is one
//! device: no plan and no option names a chip. This crate names no model, holds no list of
//! applications, no certified plan, no device and no pin: the driver library's is the root's, and
//! that of the programs the application's.
#![forbid(unsafe_code)]

use coral_kernel_tpu::programs::{DIGESTS, V5E, V6E};
use coral_plan_schema::open::TargetConstants;
use coral_server_startup::{
    free_host_memory, BesideArrays, Card, CardKernels, ChipMemory, CopyPacing, Files, LoadHolds,
    Measured, Root, TargetGroup,
};
use coral_shared_tpu::{HOLDS_BELOW, HOLDS_ON_THE_WAY, HOLDS_ZEROS};
use std::time::Duration;

mod mesh;
mod session;

// For a target whose model has a root of its own.
pub use coral_shared_tpu::a_step_is_late;
pub use session::without_a_host_cache;

/// What a target says that measured nothing. The mesh copies no page to the host's memory, so the
/// pacing of such copies is never used: the boot has no word for "none", and one page at a time is
/// the least that it takes. A page of 16 MiB is reckoned with 1.5 ms, the time of one copy of that
/// size to one chip.
pub const NOT_MEASURED: Measured = Measured {
    initial_copy_pacing: CopyPacing {
        pages: 1,
        page_time: Duration::from_micros(1_500),
    },
    draft_prior: None,
    side_by_side_tokens: 0,
};

/// The bytes of host memory that the server itself has beside the checkpoint's files and the copies
/// that the device tells of. **Measured, not derived, and its cause is not known.** Measured, as
/// the highest that a start had over the parts that its plan names, on the eight v5e chips:
/// 6.6 GB with another model, 5.5 with Llama 3.1 8B, and 7.3 with Llama and no early
/// sending. The rest, 1.4 GB over the most of a start as it is now, is room: a number that is too
/// small lets a start go on until Linux ends it, or another program on the host. No start with this
/// check was measured yet.
pub const SERVER_ITSELF: u64 = 8_000_000_000;

/// What a load holds of the host's memory: the device's own word, and the server's part. The zeros
/// of the stores need no part of their own: they go when all weights have come, and are fewer at
/// once.
const LOAD_HOLDS: LoadHolds = LoadHolds {
    on_the_way: HOLDS_ON_THE_WAY,
    keeps_below: HOLDS_BELOW,
    server: SERVER_ITSELF,
};
const _: () = assert!(HOLDS_ZEROS <= HOLDS_ON_THE_WAY);

/// What a v5e chip holds beside the arrays. **Bounded, not read:** nobody has asked such a chip
/// whether two steps under way share their inner values. The library's 420 MiB are from eight v6e
/// chips: with 16 programs of Llama 3.1 8B at most 636 MB were in use over the
/// plans' own sum, and code and the largest inner values were 223 MB of that. The 413 MB between
/// them are not explained, and later runs on such chips did not show them again ([`BESIDE_V6E`]).
const BESIDE_V5E: BesideArrays = BesideArrays {
    inner_shared: false,
    library: 420 << 20,
};

/// What a v6e chip holds beside the arrays, **read on eight chips, by runners
/// with a server's own programs and arrays of their true sizes, and not inside our server.**
///
/// - **The inner values lie in one region that all programs under way share**, as large as the
///   largest needs. With 50 steps of one program of Gemma 3 27B handed in ahead it had 199,950,336
///   bytes, that program's own and 1 MiB. With two programs of
///   another model in turn, four steps under way, it had 483 MB, where one has 480 MB inside and
///   the two together 775. The start counts the two largest programs all the same.
/// - **The library's own part was at most 10 MB**, with Gemma's arrays;
///   an idle chip had 55 kB in use. All 26 programs of Llama 3.1 8B together took at most 204 MB
///   over the plans' own sum, and their code alone is 212 MB by the manifests. 128 MiB are kept for
///   it.
const BESIDE_V6E: BesideArrays = BesideArrays {
    inner_shared: true,
    library: 128 << 20,
};

/// No start on v6e chips is refused for what was not refused by the bounds.
const _: () = assert!(BESIDE_V6E.library <= BESIDE_V5E.library);

/// **The kind of chip that an application is for**, and with it the root that opens it. A wrong one
/// is refused and never believed: the root of a kind takes no programs that were compiled for
/// another, and no other chips.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshKind {
    /// Eight chips of TPU v5e.
    V5e,
    /// Eight chips of TPU v6e.
    V6e,
}

impl MeshKind {
    /// The word by which a plan names them.
    #[must_use]
    pub const fn target(self) -> &'static str {
        match self {
            MeshKind::V5e => V5E,
            MeshKind::V6e => V6E,
        }
    }

    /// What such a chip holds beside the arrays.
    const fn beside(self) -> BesideArrays {
        match self {
            MeshKind::V5e => BESIDE_V5E,
            MeshKind::V6e => BESIDE_V6E,
        }
    }

    /// The constants that a plan for them names.
    fn constants(self) -> TargetConstants {
        match self {
            MeshKind::V5e => coral_shared_tpu::constants_v5e(),
            MeshKind::V6e => coral_shared_tpu_v6e::constants_v6e(),
        }
    }
}

/// **Which programs an application opens, and for which kind of chip**: the digest of its model's
/// set, a constant of the application. No option, file or variable of a start changes either, and
/// the start prints the digest.
pub trait PinsPrograms {
    /// The kind of chip that the programs were compiled for. A machine with another is refused.
    const KIND: MeshKind;
    /// The SHA-256 of the list of the programs' manifests.
    const KERNEL_MANIFESTS: [u8; 32];
}

/// The files beside the programs' manifests and texts.
const GROUPS: &[TargetGroup] = &[
    // Every compiled program of the folder. The pinned manifests name the digest of each.
    TargetGroup {
        name: "compiled programs",
        files: Files::Listed {
            list: "program-files",
            root: "--programs",
        },
    },
    TargetGroup {
        name: "TPU runtime",
        files: Files::Listed {
            list: "libtpu-files",
            root: "--libtpu",
        },
    },
];

/// **The mesh**, as the shared boot takes it. `P` is the model's: which programs are opened. The
/// paths are those of a folder that `tools/tpubuild` makes, and `--kernels` names it. A program
/// goes by its name in the table of digests; a launch of it names the SHA-256 of its StableHLO
/// text.
pub const fn card<P: PinsPrograms>() -> Card {
    Card {
        device_noun: "TPU",
        most_ranks: mesh::CHIPS,
        gpus: || mesh::mesh(P::KIND),
        host_memory: free_host_memory,
        // Nobody has seen from which memory node the driver library takes the host's memory.
        nodes_memory: || None,
        // Linux does not tell it before the library is open. The root's constants have what the
        // library told of a chip of this kind.
        card_memory: || None,
        kernels: CardKernels {
            // `<name>.manifest`: the digests of the program's text and of the file compiled from
            // it.
            manifests: Files::Folder("manifests"),
            digests: DIGESTS,
            // The texts, in the folder of `--objects`.
            object_suffix: ".mlir",
        },
        groups: GROUPS,
        // The mesh is one device, and several of them are not served.
        several: None,
        // No copy to the host's memory and back was tried here, and the backend refuses one.
        host_copies_seen: false,
        // No run on a mesh has shown that to be right. What makes it true is a run on v6e chips of
        // Gemma's text with two steps under way beside its window, whose words are judged, and in
        // which a page that left the window while two steps were under way was written again by
        // another request, by count.
        several_beside_a_window: false,
        several_beside_states: false,
        load_holds: Some(LOAD_HOLDS),
        chips: Some(ChipMemory {
            count: mesh::CHIPS,
            program: coral_shared_tpu::program_data,
            beside: P::KIND.beside(),
        }),
        root: Root {
            constants: || P::KIND.constants(),
            runtime: coral_shared_tpu::runtime,
            sha256: coral_shared_tpu::sha256,
            file_digest: coral_shared_tpu::file_digest,
            built_for_avx2: coral_shared_tpu::built_for_avx2,
            operator_descriptions: coral_shared_tpu::operator_descriptions(),
            look_first: coral_shared_tpu::look_first,
            open: session::open::<P>,
            // libtpu is held to its pin, and no option goes past that.
            untested_driver: None,
        },
    }
}
