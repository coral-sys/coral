//! **Each record that a wait took in was seen to agree** (`compared_right`): the updates of the
//! block table have nothing to compare, and for the submission's last record the session looked at
//! each count.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::observe::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    in_session::{kinds_opened_to, lemma_kinds_lines},
    items::record_kind,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::opened_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_args_fit, lemma_later_parts};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::counted::{counts_seen, lemma_none_to_see};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
use vstd::prelude::*;

verus! {

/// What the run says of record `k`: its plan is the listed one, which was opened, and the counts of
/// every plan are known.
pub(in crate::execution_state) proof fn lemma_plan_of<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: &ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: int)
    requires
        s.holds() && s.is_run(w),
        0 <= k < s.path.view().lists.2.len(),
    ensures
        k < w.r.invocations.len() == s.path.view().lists.2.len(),
        w.r.invocations[k].plan == s.path.view().lists.2[k].plan,
        w.r.invocations[k].plan < s.path.view().opened.0.spec_plans().len(),
        opened_ok::<B, K>(s.path.view().opened.0, s.path.view().opened.1, s.path.view().host.0),
{
    let p = s.path.view();
    assert(s.run_holds(w));
    assert(path_holds(p, w.d, w.r)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p, w.d, w.r);
    lemma_records_are(p.lists.2, w.r);
    lemma_state(p, w.d);
    lemma_args_fit(p, w.d, k);
    assert(w.r.invocations[k].plan < p.opened.0.spec_plans().len()) by {
        reveal(opened_ok);
        reveal(DeploymentData::den);
    }
}

/// **The updates before a token record have nothing to compare**: the `c` oldest records in flight
/// owed nothing and ran no plan with a read.
pub(in crate::execution_state) proof fn lemma_updates_agree<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: &ExecutionState<'a, P, L, R, F, B, K, W>,
    new: &ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    y: Readouts,
    c: nat,
)
    requires
        old.holds() && old.is_run(w),
        empty_collected(old.reads, y, c),
        path_later(old.path.view(), new.path.view()),
    ensures
        forall|k: int|
            old.reads.collected() <= k < old.reads.collected() + c ==> #[trigger] counts_seen(
                new.session(),
                w,
                k,
            ),
        c > 0 ==> old.reads.collected() + c <= w.r.invocations.len(),
{
    let (p, x) = (old.path.view(), old.reads);
    lemma_later_parts(p, new.path.view());
    assert(owed_right(x, old.kinds@, p.lists.2, p.opened.0.spec_plans())) by {
        reveal(ExecutionState::state_holds);
    }
    assert(names_right(old.session(), w, p.lists.2.len())) by {
        assert(old.run_holds(w));
        reveal(ExecutionState::run_holds);
    }
    assert forall|k: int| x.collected() <= k < x.collected() + c implies #[trigger] counts_seen(
        new.session(),
        w,
        k,
    ) by {
        let j = k - x.collected();
        assert(x.flights()[j].plan is None);
        assert(k < old.kinds@.len() && k < p.lists.2.len() && old.kinds@[k] is Update) by {
            reveal(owed_right);
        }
        lemma_plan_of(old, w, k);
        lemma_names_right_at(old.session(), w, p.lists.2.len(), k as nat);
        lemma_kinds_lines(old.session(), k as nat);
        assert(record_kind(old.session().kinds[k])
            == p.opened.0.spec_plans()[p.lists.2[k].plan as int].spec_plan_invocation_kind());
        reveal(opened_ok);
        lemma_none_to_see(new.session(), w, k);
    }
    if c > 0 {
        let k = old.reads.collected() + c - 1;
        assert(counts_seen(new.session(), w, k));
        assert(x.flights()[c - 1].plan is None);
        assert(k < p.lists.2.len()) by {
            reveal(owed_right);
        }
        lemma_plan_of(old, w, k);
    }
}

} // verus!
