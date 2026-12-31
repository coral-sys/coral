//! The index newtype of a graph: a node is named by one of these, never by a bare `u64` (lint rule
//! newtypes-at-home).
use vstd::prelude::*;

verus! {

/// A reference-graph node: index of `GraphData::nodes`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NodeIx(pub u64);

} // verus!
