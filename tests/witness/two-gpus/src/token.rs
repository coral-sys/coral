//! The token of a step: its node, its operator and where each rank stores it.
use crate::head_units::*;
use crate::model::*;
use crate::tile::*;
use crate::units::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// The token of a step.
pub open spec fn n_token() -> GraphNodeId {
    nid(6, 0)
}

/// The sampler: discrete (its value is chosen, not computed).
pub open spec fn op_sample() -> OpId {
    OpId(15)
}

/// One element: a token.
pub open spec fn p_one() -> ParamId {
    ParamId(40)
}

/// The bytes between two items' tokens.
pub open spec fn p_tokrow() -> ParamId {
    ParamId(41)
}

/// Rank `q`'s token buffer.
pub open spec fn b_token(q: nat) -> BufferId {
    BufferId(42 + q)
}

/// Rank `q`'s tokens, one an item.
pub open spec fn t_token(q: nat) -> Tile {
    Tile {
        buffer: b_token(q),
        width: elem_bytes(),
        items: Some(p_b()),
        stride: p_tokrow(),
        len: p_one(),
    }
}

} // verus!
