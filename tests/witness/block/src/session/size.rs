//! **How long an outbox of this example is**, for the texts that it shares with the one-GPU example
//! (`outbox`).
use vstd::prelude::*;

verus! {

/// An outbox has this many times 8 bytes: a round hands over one block of two words of 4.
pub const ROWS: i64 = 1;

} // verus!
