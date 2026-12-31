//! **What the units of the store of kept values hold when a record starts**, for a proof in another
//! crate: nothing, as long as no record of the session has computed a value.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    values_before::{lemma_values_stay_from, values_before, values_named},
    SubmittedAs,
};

verus! {

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// **A record of token rows that no record of a value came before names no value.**
    pub proof fn lemma_read_no_value(self, q: int)
        requires
            self.holds(),
            0 <= q < self.kinds.len(),
            forall|i: int| 0 <= i < q ==> !((#[trigger] self.kinds[i]) is Values),
        ensures
            self.kinds[q] matches SubmittedAs::Tokens(b) ==> b.held@ == Map::<
                (nat, nat),
                StepId,
            >::empty(),
    {
        assert(self.values_right());
        reveal(super::super::clauses::values_right);
        reveal(values_named);
        lemma_values_stay_from(self.kinds, 0, q);
        assert(values_before(self.kinds, 0) == Map::<(nat, nat), StepId>::empty());
    }
}

} // verus!
