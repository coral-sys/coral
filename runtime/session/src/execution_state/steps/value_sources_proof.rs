//! **What the host units did, after a record that computes a value** (`sources_right`): its host
//! units fit their events, and it does not write over a source.
//!
//! As for a pass (`host::lemma_passed_sources`), nearly all of it follows from the state after the
//! call alone, whatever the record is for. The state before gives two things: each host read fits
//! its event, since the record lists none, and the run starts with the opened weights.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::run::*;
use super::value::*;
#[cfg(verus_keep_ghost)]
use super::{super::proved::value_sent::lemma_value_sent, value_grew_proof::lemma_value_more};
#[cfg(verus_keep_ghost)]
use crate::execution_state::steps::submit::run_later;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::proved::host::{
    lemma_run_listed, lemma_sources_named, lemma_unwritten, lemma_works_on,
};
#[cfg(verus_keep_ghost)]
use super::super::proved::path::lemma_path_of_run;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    calls::given::lemma_later_parts,
    groups::{lemma_path, lemma_state},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    pinned_ingress::lemma_starts_later, session_run::lemma_records_are,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{records_extend, run_extends};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::step_graph_extends;
use vstd::prelude::*;

verus! {

/// The invariant of the path holds after the call, and the path has no more host reads.
pub(super) proof fn lemma_value_path<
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
        t.turned(),
        values_out(t, s),
        t.w2.d == t.w.d,
    ensures
        path_holds(t.new.path.view(), t.w.d, t.w2.r) && path_later(
            t.old.path.view(),
            t.new.path.view(),
        ),
        t.new.path.view().lists.1 == t.old.path.view().lists.1 && t.new.session().links
            == t.old.session().links,
{
    let (p1, d) = (t.new.path.view(), t.w.d);
    lemma_value_sent(t, s);
    lemma_value_more(t, s);
    assert(path_state(p1, d) && is_run_of_path(p1, d, t.w2.r)) by {
        reveal(values_out);
        reveal(ExecutionState::is_run);
    }
    lemma_path_of_run(p1, d, t.w2.r);
}

/// **The host units of the record fit their events, and it does not write over a source.**
pub(in crate::execution_state) proof fn lemma_value_sources<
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
        t.turned(),
        values_out(t, s),
        run_later(t.w, t.w2),
    ensures
        sources_right(t.new.session(), t.w2),
{
    let (p0, p1, d, r0, r1) = (t.old.path.view(), t.new.path.view(), t.w.d, t.w.r, t.w2.r);
    assert(t.old.run_holds(t.w));
    assert(path_holds(p0, d, r0) && sources_right(t.old.session(), t.w)) by {
        reveal(ExecutionState::run_holds);
    }
    assert(t.w2.d == d && run_extends(r0, r1)) by {
        reveal(run_later);
    }
    assert(readout_facts(p0.opened.1.raw) && p0.opened.1.raw.den() == d) by {
        t.old.lemma_readout_facts();
        t.old.lemma_raw_is_deployment();
        reveal(ExecutionState::is_run);
        t.old.path.lemma_view_opened();
    }
    lemma_value_path(t, s);
    lemma_value_sent(t, s);
    lemma_path(p0, d, r0);
    // The load's record is there.
    lemma_records_are(p0.lists.2, r0);
    lemma_state(p0, d);
    lemma_path(p1, d, r1);
    lemma_later_parts(p0, p1);
    lemma_run_listed(p0, d, r0);
    lemma_listed_number(p0.host, p0.sides, p0.lists, d);
    lemma_sources_named(p1, d, r1);
    lemma_unwritten(p1, d, r1);
    reveal(sources_right);
    assert(records_extend(r0.invocations, r1.invocations) && step_graph_extends(
        r0.step_graph,
        r1.step_graph,
    ) && r1.weights == r0.weights) by {
        reveal(run_extends);
    }
    lemma_starts_later(r0, r1, t.new.session().links, p1.load);
    lemma_works_on((p0, p1), d, (r0, r1));
}

} // verus!
