//! A run with further steps still went on from every run that it went on from before.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use vstd::prelude::*;

verus! {

impl Lineage {
    /// **The run goes on over each move that adds steps and lines after the others**, such as the
    /// step of a value ([`Lineage::lemma_value_linked`]).
    pub proof fn lemma_went_on_grown(first: Lineage, old: Lineage, new: Lineage)
        requires
            old.is_later_lineage_of(first) && new.name() == old.name() && new.schema()
                == old.schema(),
            old.step_graph().steps.is_prefix_of(new.step_graph().steps)
                && old.known_requests().steps.is_prefix_of(new.known_requests().steps),
        ensures
            new.is_later_lineage_of(first),
    {
        reveal(Lineage::is_later_lineage_of);
        lemma_prefix_trans(
            first.step_graph().steps,
            old.step_graph().steps,
            new.step_graph().steps,
        );
        lemma_prefix_trans(
            first.known_requests().steps,
            old.known_requests().steps,
            new.known_requests().steps,
        );
    }
}

} // verus!
