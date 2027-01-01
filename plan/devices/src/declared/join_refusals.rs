//! Why contracts have no joined contract, or why a contract is not that one: fixed phrases, each
//! asserted by its negative control.
use vstd::prelude::*;

verus! {

/// See the module.
pub fn no_one_call() -> &'static str {
    "a part of a merged unit is not one launch of one kernel"
}

/// See the module.
pub fn copy_not_kept() -> &'static str {
    "a part of a merged unit has a port that is a copy of another, and the merged unit does not read both, whole and in this order"
}

/// See the module.
pub fn called_otherwise() -> &'static str {
    "two parts of a merged unit run over other items, on other devices or in other grids"
}

/// See the module.
pub fn asks_a_value() -> &'static str {
    "a part of a merged unit asks for a fact about a value, or leaves one"
}

/// See the module.
pub fn writes_twice() -> &'static str {
    "two parts of a merged unit write into one buffer"
}

/// See the module.
pub fn goes_by_written() -> &'static str {
    "a part of a merged unit goes by a number, or leaves a fact, in a buffer that another part writes"
}

/// See the module.
pub fn asks_of_written() -> &'static str {
    "a part of a merged unit asks for a fact about a number that an earlier part writes, and none leaves that fact"
}

/// See the module.
pub fn reads_written() -> &'static str {
    "a part of a merged unit reads where an earlier part wrote, and neither a value as it was stored nor the step's own rows behind those from before it"
}

/// See the module.
pub fn reads_other_pages() -> &'static str {
    "a part of a merged unit reads a row for each block of positions, and the facts on the slots that an earlier part asks for speak of pages of another number of positions: a page has the positions of a block times its rows"
}

/// See the module.
pub fn places_rows() -> &'static str {
    "a part of a merged unit places the rows of a call by one of its ports"
}

/// See the module.
pub fn no_operand() -> &'static str {
    "a part of a merged unit names a port or a node that it has not, or a run of items starts from a value of the unit, or a node reads the values of several items behind those of a port"
}

/// See the module.
pub fn reads_inside() -> &'static str {
    "a merged unit reads a buffer that its plan has not"
}

/// See the module.
pub fn half_inside() -> &'static str {
    "a part of a merged unit writes or stores with one view into a buffer that the plan has and into one that it has not"
}

/// See the module.
pub fn other_launch() -> &'static str {
    "the launch of a merged unit is not that of its parts, or has other arguments"
}

/// See the module.
pub fn other_ports() -> &'static str {
    "a merged unit has not the items, reads, facts, ports and operators of its parts, in their order"
}

/// See the module.
pub fn other_results() -> &'static str {
    "a merged unit has not the writes and outputs of its parts that stay in the plan, in their order"
}

} // verus!
