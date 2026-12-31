//! **What NCCL runs under in a group of H100s, as it was measured**: the sizes of a group, and for
//! each the reviewed band tables with what belongs to them. A group opens under no other. Constants
//! alone: the module opens nothing and reads nothing.
use coral_backend_cuda::nccl::{BandTable, TunerFile};
use vstd::prelude::*;

verus! {

/// The group sizes that the reviewed tuner was measured for: two and four H100s of one node. A
/// group of any other size is refused before a GPU opens.
pub const TUNED_WORLDS: [u32; 2] = [2, 4];

/// **The band table of two H100s of one node.** After the group's size, each entry is
/// `operation:first byte:last byte:algorithm:protocol`, with bytes as NCCL counts a call: the
/// larger of its send and receive bytes on one rank. Each size has the algorithm and protocol that
/// were the fastest there, measured with NCCL 2.30.7 inside captured graphs, from 64 bytes to 128
/// MiB, without the two settings `CAPTURED` of `nccl_env`. A band ends at the last size measured in
/// it. The one exception: at 128 MiB, tree with Simple beat the all-reduce's ring by 3 %, and the
/// table keeps the ring.
///
/// A target's pins name the table that its group opens under.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const BANDS: &'static str = include_str!("collectives/bands.txt");

/// **The band table of four H100s of one node.** NCCL's sums run by the tree at every size,
/// although it is 1.9 us slower than the ring for one row. The tree adds the four parts in the same
/// order wherever a row lies in the buffer. With the ring, 30 % of the summed values depend on
/// their position (`std/kernels/h100/kernels/nccl/README.md`), so a request's results would depend
/// on the requests batched with it. A gather adds nothing, so it has the fastest algorithm and
/// protocol, measured as for [`BANDS`]. The table has no broadcast: the plug-in refuses one.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const BANDS_FOUR: &'static str = include_str!("collectives/bands_four.txt");

/// The halves of a sum of four by rows that the plug-in makes by its own kernel
/// (`nccl/tuner/sum_four`), in bytes: of 4 to 4,096 rows of 4,096 numbers of 16 bits. It takes no
/// other size.
pub const HALVES_OF_FOUR: [u64; 2] = [32_768, 33_554_432];

/// **The reviewed band tables**, each with the tuner plug-in that a group opens with it, and with
/// what that plug-in makes itself. A group opens under no other: the backend refuses a text that is
/// not on this list. Each text is a file of the folder `collectives`, which has no line end, since
/// every byte counts. A server's start takes them by the card's pins (`pins`). The program that
/// writes the launch digests (`tools/contract-scaffold`) reads the same files, and its tests hold
/// what it says beside them against this list: it writes files that this crate needs.
pub exec const TABLES: [BandTable<TunerFile>; 2]
    ensures
        TABLES@.len() == 2,
{
    [
        BandTable { bands: BANDS, with: TunerFile::Plain },
        BandTable { bands: BANDS_FOUR, with: TunerFile::Sums { own_halves: HALVES_OF_FOUR } },
    ]
}

} // verus!
