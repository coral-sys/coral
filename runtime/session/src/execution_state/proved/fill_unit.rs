//! **A host unit of the load runs on the host that its item names** (`lemma_fill_on_host`), from
//! three facts, each its own proof: the item is built as its plan says (`lemma_fill_built`), its
//! unit has one event with one launch (`lemma_fill_one_launch`), and its owner is a host
//! (`lemma_fill_owner_host`). A module of its own, so that each proof carries only the definitions
//! that it reaches.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::records::lemma_item_ran;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{built, built_item};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{lemma_planned_at, runs_subs, works_planned};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::opened_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::on_host;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{lemma_item_parts, occurrence, owner_id};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{lemma_listed_item, listed};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, is_host, launched_on, plan_event};
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::parts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::plans_run;
use vstd::prelude::*;

verus! {

/// The load's record as the session keeps it: it is on the list, was built from its plan, is one of
/// the run's, and its plan is one that the session opened.
pub(super) proof fn lemma_load_listed<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_holds(p, d, r) && p.lists.0.len() > 0,
    ensures
        listed(p.host, p.sides, p.lists, d) && works_planned(
            d,
            p.sides,
            p.host,
            p.opened.0,
            (p.lists.0, p.lists.2),
        ) && runs_subs(r, p.lists.2),
        plans_run(d, p.lists.2) && p.lists.2.len() > 0 && p.lists.2[0].plan
            == r.invocations[0].plan,
        opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0) && p.opened.1.deployment == d,
        forall|j: int|
            0 <= j < p.sides.hosts().len() ==> is_host(
                d.devices,
                (#[trigger] p.sides.hosts()[j]).host(),
            ),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    reveal(runs_subs);
}

/// A host unit of the load is built as its plan says.
proof fn lemma_fill_built<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    f: int,
)
    requires
        path_holds(p, d, r),
        p.lists.0.len() > 0 && 0 <= f < p.lists.0[0].placed.len() && f < p.lists.0[0].ws.len(),
        p.lists.0[0].ws[f].work is Host,
    ensures
        built_item::<B, K>(d, r, p.sides, p.host, 0, p.lists.0[0].ws, f),
{
    lemma_load_listed(p, d, r);
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, p.lists, 0);
    reveal(built);
}

/// A host unit of the load runs on the host that its item names, and has an event.
pub(super) proof fn lemma_fill_on_host<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    f: int,
)
    requires
        path_holds(p, d, r),
        p.lists.0.len() > 0 && 0 <= f < p.lists.0[0].placed.len() && f < p.lists.0[0].ws.len(),
        p.lists.0[0].ws[f].work is Host,
    ensures
        ({
            let (wf, q) = (p.lists.0[0].ws[f], r.invocations[0].plan);
            plan_event(d, q, wf.unit as int, 0) && on_host(
                d,
                q,
                wf.unit as int,
                owner_id(p.sides, wf.owner),
            )
        }),
{
    let (s, wf) = (p.sides, p.lists.0[0].ws[f]);
    let (u, q) = (wf.unit as int, r.invocations[0].plan);
    let h = owner_id(s, wf.owner);
    lemma_fill_built(p, d, r, f);
    assert(u < d.plans[q as int].units.len() && wf.local < contract_of(d, q, u).events.len()
        && parts(d, r, occurrence(0, wf)).contains(h)) by {
        reveal(built_item);
    }
    let k = contract_of(d, q, u);
    lemma_fill_one_launch(p, d, r, f);
    lemma_fill_owner_host(p, d, r, f);
    lemma_item_parts(s, 0, wf);
    assert(launched_on(k.events[0], h));
    reveal(on_host);
}

/// The host unit that item `f` of the load names has one event with one launch.
proof fn lemma_fill_one_launch<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    f: int,
)
    requires
        path_holds(p, d, r),
        p.lists.0.len() > 0 && 0 <= f < p.lists.0[0].placed.len() && f < p.lists.0[0].ws.len(),
        p.lists.0[0].ws[f].work is Host,
    ensures
        ({
            let k = contract_of(d, r.invocations[0].plan, p.lists.0[0].ws[f].unit as int);
            k.events.len() == 1 && k.events[0].launches.len() == 1
        }),
{
    let wf = p.lists.0[0].ws[f];
    let (unit, sv) = lemma_item_ran(p, d, r, (0, f));
    p.host.0.lemma_sent(
        unit,
        r.invocations[0].args,
        wf.work->Host_from.range(),
        sv.range,
        arbitrary(),
    );
}

/// The owner of item `f` of the load is a host.
proof fn lemma_fill_owner_host<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    f: int,
)
    requires
        path_holds(p, d, r),
        p.lists.0.len() > 0 && 0 <= f < p.lists.0[0].placed.len() && f < p.lists.0[0].ws.len(),
        p.lists.0[0].ws[f].work is Host,
    ensures
        is_host(d.devices, owner_id(p.sides, p.lists.0[0].ws[f].owner)),
{
    let (s, wf) = (p.sides, p.lists.0[0].ws[f]);
    lemma_load_listed(p, d, r);
    lemma_listed_item(p.host, s, p.lists, d, 0, f);
    lemma_item_parts(s, 0, wf);
}

} // verus!
