//! Why a check of a graph refuses: the rule, the node where it failed and the values. A check
//! returns one of these, never a bare `false`. The plan verifier hands each on as a refusal of its
//! own, with the same rule, cause and values (`Refusal::of_graph` in `plan/ir`).
use crate::ids::NodeIx;
use crate::plugin::specs::LibraryRefusal;
use vstd::prelude::*;

verus! {

/// A rule that is asked of a graph alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GraphRule {
    /// The indices and counts of builder input: one rewrite for a node at the most, lengths that
    /// fit a word, and an optimized graph of a bounded size.
    InputBounds,
    /// The reference graph well formed and the certificate admissible (`admissible_data`,
    /// `laws_cover` included).
    Admissible,
    /// Every value's length is what its op really produces (`exact_lens_ok`: the operators' length
    /// rules at the graph's input lengths).
    ExactLens,
}

/// A refusal of a graph, of its rewrites, or of the registered specs that say what its numbers
/// mean.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum GraphRefusal {
    /// The rule failed for `cause`; `values` are the numbers that failed (in the rule's documented
    /// order).
    Failed {
        /// The rule.
        rule: GraphRule,
        /// Why, as a fixed phrase written next to the check; every negative control asserts it. No
        /// proof reads it.
        cause: &'static str,
        /// The reference-graph node where it failed; `None` when it failed for the graph or the
        /// certificate as a whole.
        node: Option<NodeIx>,
        /// The numbers that failed, in the rule's documented order.
        values: Vec<i64>,
    },
    /// The graph uses a feature these checks do not decide, named by a fixed phrase. Refused by
    /// name, never accepted unchecked.
    Unsupported(&'static str),
    /// The specs were refused.
    Library(LibraryRefusal),
}

} // verus!
