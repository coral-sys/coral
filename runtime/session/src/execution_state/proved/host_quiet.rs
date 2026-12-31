//! `lemma_quiet_sources`, as `steps` states it. A call that submits nothing leaves the records, but
//! it may read the host: a read that finishes in it is a new entry of a host's log, so the state
//! before the call says nothing of it.
//!
//! Everything except the reads and the start of the run follows from the state after the call, as
//! for a submission (`host.rs`). So does that a listed read fits its event, for any read of the
//! list, old or new (`lemma_read_fits`):
//!
//! - the read's host did a read of the slot that the list names (`given::lemma_reads_all`);
//! - the read-back that the list names is the one that brings the read's block back
//!   (`lemma_listed_reads_copied_block`), since the path keeps that the read is one that verified
//!   startup listed for its plan, and that a record has as many read-backs as its plan has host
//!   reads;
//! - so the slot is that block, which the event's contract names whole (`lemma_listed_read_fits`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::host::{
    lemma_ran_item, lemma_run_listed, lemma_sources_named, lemma_unit_fits, lemma_unwritten,
    read_item,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::exits_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_physical::work_fits;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::paired::lemma_listed_reads_copied_block;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::lemma_listed_read_fits;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_host_reads_kept, lemma_later_parts, lemma_reads_all, lemma_runs_later,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::pinned_ingress::lemma_starts_later;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    lemma_read_listed_terms, lemma_reads_named_at, listed, reads_named,
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{readout_facts, verified};
use coral_runtime_plugin::plugin::backend::HostKernel;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::sources_apart;
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::records_extend;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, events_touch_own_devices};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::step_graph_extends;
use coral_spec::execution::memory::{DeviceId, Mem};
use coral_spec::execution::run::{EventRef, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, event_of, logged};
use vstd::prelude::*;

verus! {

/// **What a host read needs that verified startup knows of the plans**: the plan verifier's facts
/// of the host's memory and of the copies.
spec fn plans_known<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment) -> bool {
    let raw = p.opened.1.raw;
    raw.den() == d && readout_facts(raw) && copies_ok(raw) && events_touch_own_devices(d)
}

/// **Listed read `q` fits its event**, at every memory and whatever bytes it got.
proof fn lemma_read_fits<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        path_holds(p, d, r),
        plans_known(p, d),
        0 <= q < p.lists.1.len(),
    ensures
        ({
            let x = p.lists.1[q];
            &&& x.at.step < r.invocations.len()
            &&& forall|m: Mem, bytes: Seq<u8>| #[trigger]
                work_fits(
                    HostWorkEntry::Read { src: x.src@, bytes },
                    event_of(d, r, x.at),
                    r.invocations[x.at.step as int].args,
                    m,
                )
        }),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_run_listed(p, d, r);
    lemma_reads_all(p, d);
    lemma_host_reads_kept(p, d);
    let (s, l, o) = (p.sides, p.lists, p.opened.0);
    lemma_listed_number(p.host, s, l, d);
    assert(reads_named(s, l.0, l.1)) by {
        reveal(listed);
    }
    lemma_reads_named_at(s, l.0, l.1, q);
    let (n, i) = lemma_read_listed_terms(s, l.0, l.1[q]);
    assert(l.0[n].k == n && l.1[q].at.step == n);
    let k = l.2[n].plan as int;
    assert(exits_of(o)(k) == o.spec_plans()[k].spec_plan_host_reads());
    lemma_listed_reads_copied_block::<B, K>(p.opened.1, s, p.host, o, l, q);
    lemma_listed_read_fits::<B, K>(p.opened.1.raw, r, s, p.host, o, l, q);
}

/// **All host work of a state fits its events**, without using an earlier state.
proof fn lemma_works_now<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        path_holds(p, d, r),
        plans_known(p, d),
        sources_apart(p.sides.ran()),
    ensures
        works_fit(d, r, p.sides.ran()),
{
    let ran = p.sides.ran();
    assert forall|h: DeviceId, n: int, e: EventRef|
        is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, e) && ran.contains_key(
            (h, n),
        ) implies e.step < r.invocations.len() && forall|m: Mem| #[trigger]
        work_fits(ran[(h, n)], event_of(d, r, e), r.invocations[e.step as int].args, m) by {
        let x = (h, n);
        lemma_ran_item(p, d, r, x);
        match ran[x] {
            HostWorkEntry::Unit { .. } => lemma_unit_fits(p, d, r, x, e),
            HostWorkEntry::Read { src, bytes } => {
                let q = choose|q: int| #[trigger] read_item(p, r, x, q);
                lemma_read_fits(p, d, r, q);
                assert(e == p.lists.1[q].at) by {
                    reveal(entry_has);
                }
                assert(ran[x] == (HostWorkEntry::Read { src: p.lists.1[q].src@, bytes }));
            },
            HostWorkEntry::Saw => {
                reveal(entry_has);
            },
        }
    }
    reveal(works_fit);
}

/// A host read is not a unit that reads a source, and it fits its event.
pub(in crate::execution_state) proof fn lemma_quiet_sources<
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
        t.turned(),
        quiet_beside(t),
        same_steps_run(t.w, t.w2),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        records_right(t.w2),
    ensures
        sources_right(t.new.session(), t.w2),
{
    let (p0, p1, d, r0, r1) = (t.old.path.view(), t.new.path.view(), t.w.d, t.w.r, t.w2.r);
    assert(t.old.run_holds(t.w));
    assert(path_holds(p0, d, r0) && sources_right(t.old.session(), t.w)) by {
        reveal(ExecutionState::run_holds);
    }
    assert(path_later(p0, p1) && t.new.path.startup() == t.old.path.startup()) by {
        reveal(quiet_beside);
    }
    assert(t.w2.d == d && r1.step_graph == r0.step_graph && r1.weights == r0.weights
        && r1.invocations.len() == r0.invocations.len()) by {
        reveal(same_steps_run);
    }
    lemma_later_parts(p0, p1);
    assert(plans_known(p1, d)) by {
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::is_run);
        t.new.path.lemma_view_opened();
    }
    lemma_path(p0, d, r0);
    lemma_path(p1, d, r1);
    lemma_runs_later(p0, p1, d, r0, r1);
    lemma_sources_named(p1, d, r1);
    lemma_unwritten(p1, d, r1);
    lemma_works_now(p1, d, r1);
    reveal(sources_right);
    assert(step_graph_extends(r0.step_graph, r1.step_graph));
    lemma_starts_later(r0, r1, t.new.session().links, p1.load);
}

} // verus!
