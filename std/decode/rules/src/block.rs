//! Block refinement: a decode plugin whose requests get one block of places, filled in any order
//! over several rounds. It holds its ops ([`ops`]), the step rule [`BlockRefine`], and the meaning
//! of what a client got (`BlockRefine::lemma_answer_read`).
//!
//! No clause orders the places of a block or relates a place to the one before it.

pub mod deploy;
pub mod families;
pub mod graph;
pub mod history;
pub mod ops;
pub mod refine;
pub mod rule;
#[cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "the fixture is ghost, and plain cargo erases what uses it"
    )
)]
mod toy;

pub use refine::BlockRefine;
