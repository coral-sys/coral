//! **Where the session puts this run's memory, and which words it gives**: `tests/fed_run.rs`
//! compares a real session at depth 2 with these numbers, and `run` proves that its slots are at
//! them (`run::lemma_places`). `STAGED` and `NAMES` go by record, 0 to 2; `WORDS` has those of
//! records 1 and 2.
use vstd::prelude::*;

verus! {

/// On the GPU: the table, the kept token, a record's block, the logits.
/// Every plan has a buffer under the block's number, so its place lasts from record to record and
/// is given out before the kept token's, which one plan alone has.
pub const ON_GPU: (u64, u64, u64, u64) = (4096, 4608, 4352, 4864);

/// The staging slots. In the session that the test drives, records 1 and 2 are on their way at
/// once, so each has its own.
pub const STAGED: (u64, u64, u64) = (8192, 8448, 8704);

/// The outboxes: of record 1, of record 2, and the one that stays free.
pub const OUTBOXES: (u64, u64, u64) = (8960, 9216, 9472);

/// The names of what the host copies from: the table's source, and the two inboxes.
pub const NAMES: (u64, u64, u64) = (10240, 10496, 10752);

/// The tokens that records 1 and 2 give. The first ends the request, so the second is late.
pub const WORDS: (i64, i64) = (1, 0);

} // verus!
