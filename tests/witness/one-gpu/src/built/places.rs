//! **Where the session puts this run's memory**: `tests/built_run.rs` compares a real session with
//! these numbers, and the proofs take their addresses from here.
use vstd::prelude::*;

verus! {

/// On the GPU: the table, a record's block, the logits, the token. The last two lie in one piece.
pub const ON_GPU: (u64, u64, u64, u64) = (4096, 4352, 5120, 5376);

/// The staging slots: the table's, and a record's block's.
pub const STAGED: (u64, u64) = (9472, 8192);

/// The two outboxes, which take turns.
pub const OUTBOXES: (u64, u64) = (8960, 9216);

/// What the session made at open and no record uses: the table's source, and an inbox.
pub const AS_MADE: (u64, u64) = (10752, 9728);

/// The names of what the host copies from: the table's source, and the inboxes of records 1 and 2.
pub const NAMES: (u64, u64, u64) = (11008, 11264, 12288);

} // verus!
