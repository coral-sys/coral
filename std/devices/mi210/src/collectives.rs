//! **What RCCL runs under in a group of MI210s, as it was measured**: the sizes of a group, and for
//! each the reviewed band tables with what belongs to them. A group opens under no other. Constants
//! alone: the module opens nothing and reads nothing.
use coral_backend_hip::rccl::BandTable;
use vstd::prelude::*;

verus! {

/// The group sizes that the reviewed tuner was measured for: two MI210s of one node. A group of any
/// other size is refused before a GPU opens.
pub const TUNED_WORLDS: [u32; 1] = [2];

/// **The band table of two MI210s of one node whose all-reduce runs the ring.** After the group's
/// size, each entry is `operation:first byte:last byte:algorithm:protocol`, with bytes as RCCL
/// counts a call: the larger of its send and receive bytes on one rank. As measured with RCCL
/// 2.27.7, all-reduce runs the ring with LL up to 160 KiB and with Simple above, all-gather the
/// ring with Simple, and broadcast the ring with LL. The tuner plugin's own test uses the same
/// table (`std/kernels/mi210/kernels/rccl/tuner/coral_tuner_test.c`).
///
/// A target's pins name the table that its group opens under, one of [`TABLES`].
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const BANDS: &'static str = include_str!("collectives/bands.txt");

/// **The band table of two MI210s of one node whose all-reduce runs the tree**, with LL up to
/// 344,064 bytes (32 rows of 5,376 numbers of 2 bytes) and with Simple above; all else is as in
/// [`BANDS`]. Measured on two MI210s: in the steps of Gemma 3 27B with RCCL 2.27.7, and in those of
/// vLLM 0.34.0 with Llama 3.1 8B (RCCL 2.30.4), whose steps for 17 to 24 requests it shortens by
/// 1.3 ms, of 19 ms.
///
/// `own:1376256`: a captured sum of at most that many bytes, 128 rows of 5,376 numbers, never
/// reaches RCCL. The tuner's file makes it with vLLM's one-shot kernel
/// (`kernels/rccl/tuner/sum_two`), and the bands hold for all others.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const BANDS_TREE: &'static str = include_str!("collectives/bands_tree.txt");

/// The channels of a communicator that both tables were measured with.
pub const CHANNELS: u32 = 32;

/// **The reviewed band tables**, each with its channels. A group opens under no other:
/// the backend refuses a text that is not on this list.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
/// Each text is a file of the folder `collectives`, which has no line end, since every byte counts.
/// A server's start takes them by the card's pins (`pins`). The program that writes the launch
/// digests (`tools/contract-scaffold`) reads the same files, and its tests hold what it says beside
/// them against this list: it writes files that this crate needs.
pub exec const TABLES: [BandTable<u32>; 2]
    ensures
        TABLES@.len() == 2,
{
    [BandTable { bands: BANDS, with: CHANNELS }, BandTable { bands: BANDS_TREE, with: CHANNELS }]
}

} // verus!
