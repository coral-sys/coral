//! **How many blocks the split attention has along a step's rows**: a choice of speed. Nobody
//! trusts it: the contract takes a count within its bounds and gives none for another.
use coral_plan_schema::binary::{constant, Binary};

/// The count for variant `variant` of a split pair whose launches are `launches`: vLLM's own, one
/// for each full block of rows and one for each request, or one more where that is even (why:
/// `contracts/paged/attention.rs`). vLLM's own is the least that the contract takes. 0, which no
/// contract takes, for a variant that there is not.
#[must_use]
pub fn blocks(launches: &[&[&Binary]], variant: usize, rows: usize, requests: usize) -> usize {
    // A variant is two launches, the attention and the join, each a list of the one build that it
    // takes.
    let decode = variant
        .checked_mul(2)
        .and_then(|at| launches.get(at)?.first());
    decode.map_or(0, |b| (rows / constant(b, "BLOCK_Q") + requests) | 1)
}
