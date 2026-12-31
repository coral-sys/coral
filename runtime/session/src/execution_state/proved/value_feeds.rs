//! **What the blocks say of kept outputs and of values stays right** ([`lemma_value_feeds`]) after
//! a record that computes a value: an older record's steps have the parents that they had, and the
//! units of its batch are what they were when it started. The record itself takes no output and
//! reads no value.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::run::*;
use super::super::steps::value::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::{
    feeds_kept::{lemma_feed_goes_on, lemma_steps_listed},
    value_sent::lemma_value_sent,
    value_written::lemma_value_goes_on,
};
use vstd::prelude::*;

verus! {

/// `lemma_values_feeds`.
pub(in crate::execution_state) proof fn lemma_value_feeds<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        feed_tables_checked(t.new.written(), t.new.handle.steps().schema()),
{
    let (x0, x1, g) = (t.old.written(), t.new.written(), t.old.handle.steps().schema());
    let n = x0.kinds.len();
    lemma_value_sent(t, s);
    lemma_value_goes_on(t, s);
    assert(feed_tables_checked(x0, g)) by {
        reveal(ExecutionState::state_holds);
    }
    assert((x1.kinds.len() > n ==> x1.kinds[n as int] is Values) && forall|k: int|
        0 <= k < n ==> #[trigger] x1.kinds[k] == x0.kinds[k]) by {
        reveal(values_out);
    }
    reveal(feed_tables_checked);
    assert forall|k: int|
        0 <= k < x1.kinds.len() && ((#[trigger] x1.kinds[k]) is Tokens
            || x1.kinds[k] is OneRequest) implies feed_table_checked(x1, g, k) by {
        assert(k < n && feed_table_checked(x0, g, k));
        lemma_steps_listed(t.old, t.w, k);
        lemma_feed_goes_on(x0, x1, g, k);
    }
}

} // verus!
