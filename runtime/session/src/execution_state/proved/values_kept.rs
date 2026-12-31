//! **What the units of kept values hold, after every call that computes none**
//! (`clauses::values_right`): after a call that submits nothing, after a pass or a copy, after a
//! record of batch tokens, and at startup. A record that computes a value is in
//! `steps::value_units_proof`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::{open::*, propose::*, quiet::*, run::*, submit::*};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::{passed::lemma_passed, written::lemma_kinds_sent};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::values_before::{
    lemma_values_named_grown, values_before, values_named,
};
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::lemma_linked_in_turn;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// **Records that compute no value leave the units as they are**, and each record of batch tokens
/// among them was named with what the units hold.
proof fn lemma_units_stay(
    a: Lineage,
    b: Lineage,
    kinds: (Seq<SubmittedAs>, Seq<SubmittedAs>),
    stopped: bool,
)
    requires
        values_right(a, kinds.0, false),
        b.step_in_unit() == a.step_in_unit(),
        kinds.0.is_prefix_of(kinds.1),
        forall|q: int|
            kinds.0.len() <= q < kinds.1.len() ==> !((#[trigger] kinds.1[q]) is Values) && (
            kinds.1[q] matches SubmittedAs::Tokens(x) ==> x.held@ == a.step_in_unit()),
    ensures
        values_right(b, kinds.1, stopped),
{
    reveal(values_right);
    lemma_values_named_grown(kinds.0, kinds.1);
}

/// After a call that submits nothing.
pub(in crate::execution_state) proof fn lemma_quiet_values<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        quiet_beside(t),
    ensures
        values_right(t.new.handle.steps(), t.new.kinds@, t.new.fault is Some),
{
    assert(values_right(t.old.handle.steps(), t.old.kinds@, t.old.fault is Some)) by {
        reveal(ExecutionState::state_holds);
    }
    reveal(quiet_beside);
    reveal(values_right);
}

/// After a pass, and after a record that copies.
pub(in crate::execution_state) proof fn lemma_passed_values<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.before(),
        passed_out(t, s),
    ensures
        values_right(t.new.handle.steps(), t.new.kinds@, t.new.fault is Some),
{
    let (k0, k1) = (t.old.kinds@, t.new.kinds@);
    lemma_passed(t, s);
    assert(values_right(t.old.handle.steps(), k0, false)) by {
        reveal(ExecutionState::state_holds);
    }
    assert(k0.is_prefix_of(k1) && forall|q: int|
        k0.len() <= q < k1.len() ==> (#[trigger] k1[q]) == s.kind()) by {
        reveal(passed_out);
        assert(k1.subrange(0, k0.len() as int) =~= k0);
    }
    lemma_units_stay(t.old.handle.steps(), t.new.handle.steps(), (k0, k1), t.new.fault is Some);
}

/// After a record of batch tokens, or of one request, with the updates before it: its batched
/// requests were named with what the units held when it was built.
pub(in crate::execution_state) proof fn lemma_submit_values<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        values_right(t.new.handle.steps(), t.new.kinds@, t.new.fault is Some),
{
    let (a, b, k0, k1, u) = (
        t.old.handle.steps(),
        t.new.handle.steps(),
        t.old.kinds@,
        t.new.kinds@,
        s.updates(),
    );
    lemma_kinds_sent(t, s);
    assert(values_right(a, k0, t.old.fault is Some) && t.old.fault is None) by {
        reveal(ExecutionState::state_holds);
        reveal(sent_links);
    }
    assert(b.step_in_unit() == a.step_in_unit()) by {
        reveal(sent_links);
        lemma_linked_in_turn(a, s.links, s.linked.steps(), s.tokens);
    }
    assert(kind_matches_links(a, s.links, s.kind)) by {
        reveal(sent_record);
    }
    assert(k1.len() == k0.len() + u + 1 ==> k1[(k0.len() + u) as int] == s.kind) by {
        reveal(sent_ghosts);
    }
    assert(k1.subrange(0, k0.len() as int) =~= k0);
    assert forall|q: int| k0.len() <= q < k1.len() implies !((#[trigger] k1[q]) is Values) && (
    k1[q] matches SubmittedAs::Tokens(x) ==> x.held@ == a.step_in_unit()) by {
        if q == k0.len() + u {
            assert(s.kind is Tokens || s.kind is OneRequest);
        }
    }
    lemma_units_stay(a, b, (k0, k1), t.new.fault is Some);
}

/// In the first state no unit holds a value, and the load leaves none there.
pub(super) proof fn lemma_opened_values<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>)
    requires
        opened(s, o),
    ensures
        values_right(s.handle.steps(), s.kinds@, false),
{
    reveal(opened);
    reveal(values_right);
    reveal(values_named);
    reveal_with_fuel(values_before, 2);
    assert(values_before(s.kinds@, 1) =~= Map::<(nat, nat), StepId>::empty());
}

} // verus!
