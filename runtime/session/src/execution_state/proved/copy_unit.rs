//! **The copy unit of an upload** (`records_upload_staged::lemma_copy_made`), in two parts: what
//! the record's item says of its event (`lemma_copy_item`), and what the plan data says of the
//! unit's contract under it (`lemma_copy_contract`). A module of its own, so that each proof
//! carries only the definitions that it reaches.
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
use super::launches::lemma_built_event;
#[cfg(verus_keep_ghost)]
use super::records_upload::{lemma_upload_off_host, writes_off_host};
#[cfg(verus_keep_ghost)]
use super::records_upload_staged::copy_made;
#[cfg(verus_keep_ghost)]
use super::slots::lemma_copy_words;
#[cfg(verus_keep_ghost)]
use super::uploads_sent::upload_of;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::named::lemma_copy_reads_named;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::plan::lemma_copy_planned;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::{DeploymentData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{built, built_item, copy_right, writes_all};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{lemma_planned_at, runs_subs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{lemma_item_parts, occurrence, owner_id};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_uploads::copies_words_to_host;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_open::contract_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::views_footprint;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::byte_range;
use coral_spec::execution::memory::{Args, DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, contract_of, launched_on};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::AtomicEvent;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{event_of, is_upload, peer_is_host};
use vstd::prelude::*;

verus! {

/// **The upload `qi.1` of listed record `qi.0`, whose copy is `c`, is an event of its record's
/// plan**: one launch, on the item's device, with a host as its peer; it writes off the host, and
/// it copies the slot `c.1` to `c.2` at the record's arguments, which fit the plan.
pub(super) proof fn lemma_copy_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        path_holds(p, d, r) && upload_of(p.lists, qi, c),
    ensures
        ({
            let (w, st) = (p.lists.0[qi.0].ws[qi.1], r.invocations[qi.0]);
            let ev = event_of(d, r, occurrence(qi.0 as nat, w));
            let dev = owner_id(p.sides, w.owner);
            &&& qi.0 < r.invocations.len() && st.plan < d.plans.len() && args_ok(
                d,
                st.plan,
                st.args,
            )
            &&& w.unit < d.plans[st.plan as int].units.len() && w.local < contract_of(
                d,
                st.plan,
                w.unit as int,
            ).events.len()
            &&& ev == contract_of(d, st.plan, w.unit as int).events[w.local as int]
            &&& ev.launches.len() == 1 && ev.launches[0].device == dev && peer_is_host(
                d,
                ev.launches[0],
            )
            &&& writes_off_host(d, st.plan, ev)
            &&& copy_right::<B>(ev.launches, dev, st.args, c.1, c.2) && writes_all(ev, st.args, c.2)
        }),
{
    let (l, q, i) = (p.lists, qi.0, qi.1);
    let (w, st) = (l.0[q].ws[i], r.invocations[q]);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(l.2, r);
    assert(runs_subs(r, l.2)) by {
        reveal(runs_subs);
    }
    reveal(upload_of);
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, l, q);
    lemma_built_event((d, r, p.sides), p.host, q as nat, l.0[q].ws, i);
    assert(args_ok(d, st.plan, st.args)) by {
        reveal(built);
    }
    lemma_item_parts(p.sides, q as nat, w);
    let e = occurrence(q as nat, w);
    let ev = event_of(d, r, e);
    let dev = owner_id(p.sides, w.owner);
    reveal(is_upload);
    assert(ev.launches[0].device == dev) by {
        assert(launched_on(ev, dev));
    }
    lemma_upload_off_host(d, r, e);
    reveal(built_item);
}

/// **Under arguments `args` that fit plan `at.0`, its unit `at.1`, whose event `j` is `ev`, is one
/// copy with a host** (`copy_made`), if it brings no bytes to the host: `ev` has one launch, with a
/// peer, it copies `c.0` to `c.1` and writes exactly `c.1`. That event is the unit's first, and it
/// writes off the host.
pub(super) proof fn lemma_copy_contract<B: Backend>(
    raw: DeploymentData,
    at: (int, int),
    args: Args,
    ev: AtomicEvent,
    dev: DeviceId,
    j: int,
    c: (DevRange, DevRange),
)
    requires
        copies_ok(raw) && input_bounds_ok(raw),
        0 <= at.0 < raw.den().plans.len() && 0 <= at.1 < raw.den().plans[at.0].units.len()
            && args_ok(raw.den(), at.0 as nat, args),
        0 <= j < contract_of(raw.den(), at.0 as nat, at.1).events.len() && ev == contract_of(
            raw.den(),
            at.0 as nat,
            at.1,
        ).events[j],
        ev.launches.len() == 1 && ev.launches[0].peer is Some,
        writes_off_host(raw.den(), at.0 as nat, ev),
        copy_right::<B>(ev.launches, dev, args, c.0, c.1) && writes_all(ev, args, c.1),
    ensures
        j == 0,
        0 <= at.0 < raw.plans@.len() && 0 <= at.1 < raw.plans@[at.0].units@.len(),
        contract_at(raw, at.0, at.1).events@.len() > 0,
        writes_off_host(raw.den(), at.0 as nat, contract_at(raw, at.0, at.1).den().events[0]),
        !copies_words_to_host(raw, at.0, at.1) ==> copy_made(raw, at, args, c),
{
    let (v, u) = at;
    let d = raw.den();
    assert(raw.plans@.len() == d.plans.len() && d.plans[v].units.len()
        == raw.plans@[v].units@.len()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    lemma_bounds_unit(raw, v, u);
    lemma_unit_contract(raw, v, u);
    let kd = contract_at(raw, v, u);
    lemma_contract_den(kd);
    let (k2, _, _) = lemma_copy_planned(raw, v, u, args, j);
    assert(kd.den() == k2.den() && j == 0);
    lemma_event_den(kd.events@[0]);
    lemma_launch_den(kd.events@[0].launches@[0]);
    assert(c.0.addrs() =~= byte_range(c.0.addr(), c.0.len()));
    assert forall|m: Mem| #[trigger]
        views_footprint(m, args, kd.den().events[0].reads) == c.0.addrs() by {
        lemma_copy_words::<B>(ev.launches, dev, args, c.0, c.1, m);
        lemma_copy_reads_named(k2, args, m, c.0.addr(), c.0.len() as int);
    }
    reveal(copy_made);
}

} // verus!
