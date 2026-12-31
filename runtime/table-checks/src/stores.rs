//! **The session's half of a kind of kept state** ([`StoreSourced`]): an entry fact about the state
//! has its source in the run. The plans' half is `stores::StoreSpec` in coral-plan-dataflow. The
//! two are apart because this one speaks of a run of records, which the plan verifier never sees.
//!
//! The session's proof uses the list ([`SourcedList`]) and names no kind. No kind has to account
//! for a fact that finds its place by its record's numbers, as a copy's does (`by_param`): its
//! source comes from what the record says of its numbers.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        reason = "what the statements read, erased by plain cargo"
    )
)]
use coral_plan_ir::data::*;
use coral_graph_ir::plugin::list::Cons;
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::page_copies::by_param;
use coral_plan_dataflow::stores::{StoreList, StoreSpec};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The plan of record `at.0` has an entry fact number `at.1`. The record is one up to `k`, but not
/// record 0, which loads the weights.
// verus-lint: allow(no-new-open-spec): the bounds of two indices
pub open spec fn entry_there(d: DeploymentData, r: Run, k: nat, at: (int, int)) -> bool {
    0 < at.0 <= k && at.0 < r.invocations.len() && 0 <= at.1
        < d.plans@[r.invocations[at.0].plan as int].entry@.len()
}

/// That entry fact.
// verus-lint: allow(no-new-open-spec): one entry of the data
pub open spec fn entry_fact(d: DeploymentData, r: Run, at: (int, int)) -> AssertData {
    d.plans@[r.invocations[at.0].plan as int].entry@[at.1]
}

/// **A kind of kept state whose facts have a source.**
pub trait StoreSourced: StoreSpec {
    /// What a session shows about its store of this kind, for the run `r` up to record `k`.
    spec fn given(d: DeploymentData, n: KeyParts, r: Run, k: nat) -> bool;

    /// **If the plans keep this kind and the session shows its part, a fact about the state has its
    /// source**, in each record after the load up to record `k`.
    proof fn lemma_sourced(d: DeploymentData, n: KeyParts, r: Run, k: nat, at: (int, int))
        requires
            Self::kept_by_plans(d, n) && Self::given(d, n, r, k),
            entry_there(d, r, k, at) && Self::is_about(entry_fact(d, r, at)) && !by_param(
                entry_fact(d, r, at),
            ),
        ensures
            entry_sourced(d.den(), r, at.0, at.1),
    ;
}

/// A list of such kinds.
pub trait SourcedList: StoreList {
    /// What the session shows for each kind of the list.
    spec fn all_given(d: DeploymentData, n: KeyParts, r: Run, k: nat) -> bool;

    /// **A fact that some kind of the list is about has its source.** The first such kind gives it.
    proof fn lemma_known_is_sourced(d: DeploymentData, n: KeyParts, r: Run, k: nat, at: (int, int))
        requires
            Self::all_kept(d, n) && Self::all_given(d, n, r, k),
            entry_there(d, r, k, at) && Self::knows(entry_fact(d, r, at)) && !by_param(
                entry_fact(d, r, at),
            ),
        ensures
            entry_sourced(d.den(), r, at.0, at.1),
    ;
}

/// Every entry fact that a kind of `S` is about has its source, in the records after the load up to
/// record `k`. Facts that find their place by the record's numbers (`by_param`) are left out.
#[verifier::opaque]
pub open spec fn list_sourced<S: SourcedList>(d: DeploymentData, r: Run, k: nat) -> bool {
    forall|m: int, x: int|
        entry_there(d, r, k, (m, x)) && S::knows(entry_fact(d, r, (m, x))) && !by_param(
            entry_fact(d, r, (m, x)),
        ) ==> #[trigger] entry_sourced(d.den(), r, m, x)
}

/// `list_sourced` follows from each kind's part.
pub proof fn lemma_list_sourced<S: SourcedList>(d: DeploymentData, n: KeyParts, r: Run, k: nat)
    requires
        S::all_kept(d, n) && S::all_given(d, n, r, k),
    ensures
        list_sourced::<S>(d, r, k),
{
    assert forall|m: int, x: int|
        entry_there(d, r, k, (m, x)) && S::knows(entry_fact(d, r, (m, x))) && !by_param(
            entry_fact(d, r, (m, x)),
        ) implies #[trigger] entry_sourced(d.den(), r, m, x) by {
        S::lemma_known_is_sourced(d, n, r, k, (m, x));
    }
    reveal(list_sourced);
}

impl SourcedList for () {
    open spec fn all_given(d: DeploymentData, n: KeyParts, r: Run, k: nat) -> bool {
        true
    }

    proof fn lemma_known_is_sourced(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        at: (int, int),
    ) {
    }
}

impl<A: StoreSourced, T: SourcedList> SourcedList for Cons<A, T> {
    open spec fn all_given(d: DeploymentData, n: KeyParts, r: Run, k: nat) -> bool {
        A::given(d, n, r, k) && T::all_given(d, n, r, k)
    }

    proof fn lemma_known_is_sourced(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        at: (int, int),
    ) {
        if A::is_about(entry_fact(d, r, at)) {
            A::lemma_sourced(d, n, r, k, at);
        } else {
            T::lemma_known_is_sourced(d, n, r, k, at);
        }
    }
}

} // verus!
