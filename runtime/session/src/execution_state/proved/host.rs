//! The host's own work: `lemma_sources_alike`, `lemma_submit_sources` and `lemma_open_sources`, as
//! `steps` states them. `lemma_quiet_sources` is in `host_quiet.rs`: a call that lists a host read
//! has to show that the read fits its event, which the other two take from the state before.
//!
//! All of `sources_right` except the host reads and the start of the run follows from the state
//! after a call alone:
//!
//! - an entry of a host's log is a listed unit, a listed read or a `Saw` (`lemma_ran_item`);
//! - a unit's source is a part of a name, and names lie above all memory (`lemma_source_high`); a
//!   slot is a home made at open, below the names (`lemma_slot_low`). So no slot meets a source,
//!   and no record writes one (`lemma_unwritten`);
//! - a unit fits its event, since its item is the plan's event and its kernel says what it reads
//!   and writes (`lemma_unit_fits`).
//!
//! That a host read fits its event comes from the state before the call, for a call that lists none
//! (`lemma_read_fits_on`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::open::*;
use super::super::steps::run::*;
use super::super::steps::submit::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::slots_order::{lemma_written_homes, places_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_sources::all_sources_in;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{built, built_item};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{lemma_planned_at, runs_subs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::allocation_bytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_physical::work_fits;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::row_grew;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_sources::writes_miss;
use coral_runtime_execution::session::host_writes::SessionPlaces;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_writes::{lemma_writes_miss, records_placed, src_outside};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::inbox_names::{allocation_ranges_below, lemma_below_more};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{lemma_load_names_are, load_names};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_hosts_later, lemma_later_parts, lemma_loaded_tables, lemma_read_ran, lemma_slot_home,
    lemma_submit_listed, lemma_unit_left, lemma_units_named,
};
use coral_runtime_execution::session::path::calls::InvocationSteps;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::lemma_load_listed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_same_records, lemma_state};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::pinned_ingress::{
    lemma_load_fix, lemma_starts_later, lemma_starts_with_of, starts_with,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::lemma_steps_shape;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::steps_ran;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{frame_names, lemma_load_name};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::lemma_logged_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::lemma_item_uses;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    lemma_listed_entries, lemma_listed_item, lemma_read_listed_terms, lemma_reads_named_at, listed,
    read_listed,
};
use coral_runtime_runner::runner::record::{Doing, EventWork, LogOwner};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    entry_matches_event, lemma_host_owner, lemma_item_parts, occurrence,
};
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_step_graph_links, load_step};
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
use coral_runtime_plugin::plugin::backend::{HostKernel, SlotView};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::frame_args;
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_meets::{lemma_ran_from, lemma_source_of, ran_from_source};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{in_slot, names_honest, source_byte, sources_apart, work_in_views};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host_sources::{gave, lemma_one_content, names_ok, part_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{records_extend, run_extends};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, is_host, plan_event, invocation_args_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes};
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::step_graph_extends;
use coral_spec::execution::memory::{Addr, BufferId, DeviceId, ItemKey, Mem};
use coral_spec::execution::run::{EventRef, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, event_of, logged};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::schema_links;
#[cfg(verus_keep_ghost)]
use super::super::steps::propose::*;
#[cfg(verus_keep_ghost)]
use super::passed::lemma_passed;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Another run of the same state
/// **`sources_right`, for another run**: it reads the plans, the arguments and the logs, which two
/// runs of one state share.
pub(in crate::execution_state) proof fn lemma_sources_alike<B: Backend, K: HostKernel<B>>(
    p: SessionParts<'static, B, K>,
    a: Served,
    b: Served,
)
    requires
        alike(a, b),
        sources_right(p, a),
    ensures
        sources_right(p, b),
{
    reveal(alike);
    lemma_same_records(a.r, b.r);
    let (d, ran) = (a.d, p.sides.ran());
    reveal(sources_right);
    lemma_starts_later(a.r, b.r, p.links, p.loaded_weights);
    lemma_unwritten_later(d, a.r, b.r, ran);
    assert(works_fit(d, b.r, ran)) by {
        reveal(works_fit);
        reveal(records_extend);
        assert forall|h: DeviceId, n: int, e: EventRef|
            is_host(d.devices, h) && #[trigger] logged(b.r.logs, h, n, e) && ran.contains_key(
                (h, n),
            ) implies e.step < b.r.invocations.len() && forall|m: Mem| #[trigger]
            work_fits(ran[(h, n)], event_of(d, b.r, e), b.r.invocations[e.step as int].args, m) by {
            assert(logged(a.r.logs, h, n, e));
            let (x, y) = (a.r.invocations[e.step as int], b.r.invocations[e.step as int]);
            assert(x.plan == y.plan && x.args == y.args);
            assert(event_of(d, a.r, e) == event_of(d, b.r, e));
            assert forall|m: Mem| #[trigger]
                work_fits(ran[(h, n)], event_of(d, b.r, e), y.args, m) by {
                assert(work_fits(ran[(h, n)], event_of(d, a.r, e), x.args, m));
            }
        }
    }
}

/// The sources stay unwritten in a run with the same records.
proof fn lemma_unwritten_later(
    d: Deployment,
    a: Run,
    b: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        sources_unwritten(d, a, ran),
        records_extend(a.invocations, b.invocations),
        a.invocations.len() == b.invocations.len(),
    ensures
        sources_unwritten(d, b, ran),
{
    reveal(sources_unwritten);
    let src = choose|src: ISet<Addr>| #[trigger]
        all_sources_in(d, ran, src) && writes_miss(d, a, src);
    reveal(writes_miss);
    reveal(records_extend);
    assert forall|k: int, u: int, j: int, m: Mem|
        0 <= k < b.invocations.len() && plan_event(d, b.invocations[k].plan, u, j) && ints_hold(
            contract_of(d, b.invocations[k].plan, u).events[j].int_pre,
            m,
            b.invocations[k].args,
        ) implies (#[trigger] views_write_bytes(
        m,
        b.invocations[k].args,
        contract_of(d, b.invocations[k].plan, u).events[j].writes,
    )).disjoint(src) by {
        assert(b.invocations[k].plan == a.invocations[k].plan && b.invocations[k].args
            == a.invocations[k].args);
    }
}

// ---------------------------------------------------------------- What a host row did
/// Listed item `at.1` of record `at.0` is the unit that ran as entry `x`: its device, its source
/// and its slot.
pub(crate) open spec fn unit_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    x: (DeviceId, int),
    at: (int, int),
) -> bool {
    let (rec, s) = (p.lists.0[at.0], r.logs[x.0][x.1]);
    &&& 0 <= at.0 < p.lists.0.len() && 0 <= at.1 < rec.placed.len() && at.1 < rec.ws.len() && rec.k
        == at.0
    &&& rec.ws[at.1].work matches Doing::Host { from, dst, .. } && p.sides.ran()[x] == (
    HostWorkEntry::Unit { src: from.range()@, from: from@, dst: dst@, after: rec.left.get(at.1) })
    &&& rec.left.get(at.1).len() == rec.ws[at.1].work->Host_dst.len()
        && rec.ws[at.1].work->Host_from.range().device() == x.0
    &&& s is Op && entry_matches_event(
        p.host,
        (rec.k, rec.frame, rec.ws),
        at.1,
        (p.sides.sid(), x.0, p.sides.uses_copy_stream()),
        s,
        rec.held[at.1],
        rec.left,
    )
}

/// Listed read `q` is the read that ran as entry `x`.
pub(crate) open spec fn read_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    x: (DeviceId, int),
    q: int,
) -> bool {
    let y = p.lists.1[q];
    &&& 0 <= q < p.lists.1.len() && y.j < p.sides.hosts().len()
        && p.sides.hosts()[y.j as int].host() == x.0 && y.n == x.1
    &&& p.sides.ran()[x] is Read && p.sides.ran()[x]->Read_src == y.src@
    &&& r.logs[x.0][x.1] is Op && r.logs[x.0][x.1]->Op_at == y.at
}

/// **An entry of a host's log is a listed unit's, a listed read's or a `Saw`**, on a host of the
/// deployment.
pub(crate) proof fn lemma_ran_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    x: (DeviceId, int),
)
    requires
        path_holds(p, d, r),
        p.sides.ran().contains_key(x),
    ensures
        is_host(d.devices, x.0) && r.logs.contains_key(x.0) && 0 <= x.1 < r.logs[x.0].len(),
        match p.sides.ran()[x] {
            HostWorkEntry::Unit { .. } => exists|at: (int, int)| #[trigger] unit_item(p, r, x, at),
            HostWorkEntry::Read { .. } => exists|q: int| #[trigger] read_item(p, r, x, q),
            HostWorkEntry::Saw => r.logs[x.0][x.1] is Saw,
        },
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    let (s, l) = (p.sides, p.lists);
    let j = s.lemma_ran_only(x);
    let n = x.1;
    s.lemma_owners_fit();
    s.lemma_logs_kept();
    s.lemma_owner_ran_saw(j, n);
    let owner = LogOwner::Host(j as usize);
    lemma_host_owner(s, j as usize);
    lemma_listed_entries(p.host, s, l, d);
    lemma_listed_number(p.host, s, l, d);
    lemma_logged_entry(p.host, s, l.0, l.1, owner, n);
    assert(r.logs.contains_key(x.0) && r.logs[x.0] == s.hosts()[j].log()) by {
        reveal(Sides::logs_are);
        assert(s.hosts()[j].host() == x.0);
    }
    let sub = s.hosts()[j].log()[n];
    if sub is Saw {
    } else if exists|q: int|
        #![trigger l.1[q]]
        0 <= q < l.1.len() && owner == LogOwner::Host(l.1[q].j) && n == l.1[q].n && sub is Op
            && sub->Op_at == l.1[q].at {
        let q = choose|q: int|
            #![trigger l.1[q]]
            0 <= q < l.1.len() && owner == LogOwner::Host(l.1[q].j) && n == l.1[q].n && sub is Op
                && sub->Op_at == l.1[q].at;
        lemma_read_ran(s, l.0, l.1, q);
        assert(read_item(p, r, x, q));
    } else {
        let (q, i) = choose|q: int, i: int|
            #![trigger l.0[q].placed[i]]
            0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len() && i < l.0[q].held.len() && i
                < l.0[q].ws.len() && l.0[q].placed[i] == (owner, n as nat) && l.0[q].ws[i].owner
                == owner && entry_matches_event(
                p.host,
                (l.0[q].k, l.0[q].frame, l.0[q].ws),
                i,
                (s.sid(), x.0, s.uses_copy_stream()),
                sub,
                l.0[q].held[i],
                l.0[q].left,
            );
        lemma_listed_item(p.host, s, l, d, q, i);
        assert(l.0[q].ws[i].work is Host);
        lemma_unit_left(s, l.0, l.1, q, i);
        assert(unit_item(p, r, x, (q, i)));
    }
}

/// **A byte of a source lies at a name**, above all memory, on the unit's own host; and a unit has
/// as many bytes as its source.
proof fn lemma_source_high<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    x: (DeviceId, int),
)
    requires
        path_holds(p, d, r),
        p.sides.ran().contains_key(x),
        p.sides.ran()[x] is Unit,
    ensures
        p.sides.ran()[x]->Unit_from.len() == p.sides.ran()[x]->Unit_src.len
            && p.sides.ran()[x]->Unit_src.device() == x.0,
        gave(p.names.names(), p.sides.ran()[x]->Unit_src, p.sides.ran()[x]->Unit_from),
        p.homes.first_name() <= p.sides.ran()[x]->Unit_src.base(),
{
    lemma_path(p, d, r);
    lemma_ran_item(p, d, r, x);
    lemma_units_named(p, d);
    p.homes.lemma_follows(p.names);
    let (names, w) = (p.names.names(), p.sides.ran()[x]);
    reveal(gave);
    reveal(names_ok);
    let n = choose|n: int|
        0 <= n < names.len() && part_of(#[trigger] names[n], w->Unit_src, w->Unit_from);
    assert(names[n].0.base() <= w->Unit_src.base());
}

/// **A byte of a slot that host work wrote or read lies below the names**: a slot is a home made at
/// open.
proof fn lemma_slot_low<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    x: (DeviceId, int),
    a: Addr,
)
    requires
        path_holds(p, d, r),
        p.sides.ran().contains_key(x),
        in_slot(p.sides.ran()[x], a),
    ensures
        a.offset < p.homes.first_name(),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_ran_item(p, d, r, x);
    let (raw, made, l) = (p.opened.1.raw, p.homes.at_open(), p.lists);
    p.homes.lemma_log(raw);
    let (at, u) = match p.sides.ran()[x] {
        HostWorkEntry::Unit { dst, .. } => {
            let u = choose|u: (int, int)| #[trigger] unit_item(p, r, x, u);
            (dst.addrs(), u)
        },
        _ => {
            let q = choose|q: int| #[trigger] read_item(p, r, x, q);
            assert(read_listed(p.sides, l.0, l.1[q])) by {
                reveal(listed);
                lemma_reads_named_at(p.sides, l.0, l.1, q);
            }
            (l.1[q].src.addrs(), lemma_read_listed_terms(p.sides, l.0, l.1[q]))
        },
    };
    lemma_item_uses(l.0, u);
    let h = lemma_slot_home(raw, l.0, made, at, u);
    assert(allocation_bytes(made[h]).contains(a));
    reveal(allocation_ranges_below);
    assert(made[h].first + made[h].size <= p.homes.first_name() - 1);
}

// ---------------------------------------------------------------- The clauses, of the state after
// a call
/// **Each byte of a source has one content, and no slot lies over a source.**
pub(crate) proof fn lemma_sources_named<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_holds(p, d, r),
    ensures
        names_honest(p.sides.ran()) && sources_apart(p.sides.ran()),
{
    lemma_path(p, d, r);
    lemma_units_named(p, d);
    let ran = p.sides.ran();
    let names = (p.names.names(), p.names.start(), p.names.next());
    assert forall|k: (DeviceId, int)| #[trigger]
        ran.contains_key(k) && ran[k] is Unit implies ran[k]->Unit_from.len()
        == ran[k]->Unit_src.len && gave(names.0, ran[k]->Unit_src, ran[k]->Unit_from)
        && p.homes.first_name() <= ran[k]->Unit_src.base() by {
        lemma_source_high(p, d, r, k);
    }
    assert(names_honest(ran)) by {
        reveal(names_honest);
        assert forall|k1: (DeviceId, int), k2: (DeviceId, int), a: Addr|
            ran.contains_key(k1) && ran.contains_key(k2) && #[trigger] source_byte(
                ran[k1],
                a,
            ) is Some && #[trigger] source_byte(ran[k2], a) is Some implies source_byte(ran[k1], a)
            == source_byte(ran[k2], a) by {
            let (s1, s2) = (ran[k1]->Unit_src, ran[k2]->Unit_src);
            lemma_one_content(
                names,
                (s1, ran[k1]->Unit_from, a.offset - s1.base()),
                (s2, ran[k2]->Unit_from, a.offset - s2.base()),
            );
        }
    }
    assert(sources_apart(ran)) by {
        reveal(sources_apart);
        assert forall|k1: (DeviceId, int), k2: (DeviceId, int), a: Addr|
            ran.contains_key(k1) && ran.contains_key(k2) && #[trigger] source_byte(
                ran[k1],
                a,
            ) is Some implies !#[trigger] in_slot(ran[k2], a) by {
            if in_slot(ran[k2], a) {
                lemma_slot_low(p, d, r, k2, a);
            }
        }
    }
}

/// **No record writes a byte of a source.**
pub(crate) proof fn lemma_unwritten<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_holds(p, d, r),
        p.opened.1.raw.den() == d && readout_facts(p.opened.1.raw),
    ensures
        sources_unwritten(d, r, p.sides.ran()),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_written_homes(p, d, r);
    let (ran, x) = (p.sides.ran(), places_of(p));
    assert(records_placed(d, r, x)) by {
        reveal(records_placed);
    }
    let src = ISet::new(
        |a: Addr|
            exists|k: (DeviceId, int)| #[trigger]
                ran.contains_key(k) && source_byte(ran[k], a) is Some,
    );
    assert forall|a: Addr| #[trigger] src.contains(a) implies is_host(d.devices, a.device)
        && x.start <= a.offset by {
        let k = choose|k: (DeviceId, int)| #[trigger]
            ran.contains_key(k) && source_byte(ran[k], a) is Some;
        lemma_source_high(p, d, r, k);
        lemma_ran_item(p, d, r, k);
    }
    assert(src_outside(d, src, x)) by {
        reveal(src_outside);
    }
    assert(all_sources_in(d, ran, src)) by {
        reveal(all_sources_in);
        assert forall|k: (DeviceId, int), a: Addr|
            ran.contains_key(k) && #[trigger] source_byte(ran[k], a) is Some implies src.contains(a)
            && is_host(d.devices, a.device) by {
            assert(src.contains(a));
        }
    }
    p.homes.lemma_log(p.opened.1.raw);
    lemma_below_more(x.host_homes, p.homes.first_name() - 1, x.start);
    lemma_each_args(p, d, r);
    lemma_writes_miss(d, r, src, x);
    reveal(sources_unwritten);
}

/// Each record's arguments fit its plan.
proof fn lemma_each_args<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        path_holds(p, d, r),
    ensures
        forall|k: int|
            0 <= k < r.invocations.len() ==> invocation_args_ok(d, #[trigger] r.invocations[k]),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_steps_shape(d, r);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    lemma_run_listed(p, d, r);
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] r.invocations[k],
    ) by {
        lemma_planned_at(d, r, p.sides, p.host, p.opened.0, p.lists, k);
        reveal(built);
    }
}

/// The run's records are the listed ones.
pub(crate) proof fn lemma_run_listed<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_holds(p, d, r),
    ensures
        runs_subs(r, p.lists.2) && p.lists.2.len() == r.invocations.len(),
{
    lemma_path(p, d, r);
    lemma_records_are(p.lists.2, r);
    reveal(runs_subs);
}

/// **The unit that ran as entry `x` is the one that the plan has at the event of the entry**: `u.0`
/// is that unit, bound at its record's arguments, and `u.1` its slot with the bytes that it left.
pub(crate) proof fn lemma_unit_bound<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    x: (DeviceId, int),
    e: EventRef,
) -> (u: (K::Unit, SlotView))
    requires
        path_holds(p, d, r),
        p.sides.ran().contains_key(x) && p.sides.ran()[x] is Unit,
        logged(r.logs, x.0, x.1, e),
    ensures
        ({
            let (w, k, st) = (p.sides.ran()[x], p.host.0, r.invocations[e.step as int]);
            &&& e.step < r.invocations.len() && e.local < k.contract(u.0).events.len()
            &&& k.contract(u.0) == contract_of(d, st.plan, e.unit as int)
            &&& ran_from_source(k, u.0, st.args, w, u.1)
            &&& u.1.range@ == w->Unit_dst && u.1.bytes == w->Unit_after && u.1.bytes.len()
                == u.1.range.len()
        }),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_ran_item(p, d, r, x);
    lemma_run_listed(p, d, r);
    let (q, i) = choose|at: (int, int)| #[trigger] unit_item(p, r, x, at);
    let rec = p.lists.0[q];
    let item = rec.ws[i];
    lemma_listed_number(p.host, p.sides, p.lists, d);
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, p.lists, q);
    assert(built_item::<B, K>(d, r, p.sides, p.host, q as nat, rec.ws, i)) by {
        reveal(built);
    }
    lemma_item_parts(p.sides, rec.k, item);
    reveal(entry_matches_event);
    assert(e == occurrence(rec.k, item)) by {
        reveal(entry_has);
    }
    let unit = p.host.1[item.work->Host_unit as int];
    assert(e.local < contract_of(d, r.invocations[q].plan, e.unit as int).events.len()
        && p.host.0.contract(unit) == contract_of(d, r.invocations[q].plan, e.unit as int)) by {
        reveal(built_item);
    }
    let (from, dst) = (item.work->Host_from, item.work->Host_dst);
    let sv = choose|sv: SlotView|
        sv.range == dst && sv.bytes == rec.left.get(i) && #[trigger] p.host.0.runs(
            unit,
            from@,
            from.range(),
            sv,
        );
    lemma_ran_from(
        p.host.0,
        unit,
        r.invocations[e.step as int].args,
        p.sides.ran()[x],
        sv,
        from.range(),
    );
    (unit, sv)
}

/// **A listed unit fits the event that its entry names, at any memory**: its kernel says what it
/// reads and writes there.
pub(crate) proof fn lemma_unit_fits<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    x: (DeviceId, int),
    e: EventRef,
)
    requires
        path_holds(p, d, r),
        sources_apart(p.sides.ran()),
        p.sides.ran().contains_key(x) && p.sides.ran()[x] is Unit,
        logged(r.logs, x.0, x.1, e),
    ensures
        e.step < r.invocations.len(),
        forall|m: Mem| #[trigger]
            work_fits(p.sides.ran()[x], event_of(d, r, e), r.invocations[e.step as int].args, m),
{
    lemma_source_high(p, d, r, x);
    let (u, sv) = lemma_unit_bound(p, d, r, x, e);
    let (w, k, args) = (p.sides.ran()[x], p.host.0, r.invocations[e.step as int].args);
    let src = lemma_source_of(k, u, args, w, sv);
    let (from, dst) = (w->Unit_from, w->Unit_dst);
    assert(src.addrs().disjoint(dst.addrs())) by {
        reveal(sources_apart);
        assert forall|a: Addr| #[trigger] src.addrs().contains(a) implies !dst.addrs().contains(
            a,
        ) by {
            assert(source_byte(w, a) is Some);
            assert(!in_slot(w, a));
        }
    }
    assert forall|m: Mem| #[trigger] work_fits(w, event_of(d, r, e), args, m) by {
        k.lemma_fits(u, args, src, from, sv, m);
        assert(event_of(d, r, e) == k.contract(u).events[0]);
        reveal(work_fits);
        reveal(work_in_views);
    }
}

/// **A listed read fits its event after a call that lists no read**: it did before the call, and
/// neither its entry nor its record changed.
proof fn lemma_read_fits_on<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    r: (Run, Run),
    x: (DeviceId, int),
    e: EventRef,
)
    requires
        path_holds(p.0, d, r.0) && path_holds(p.1, d, r.1),
        path_later(p.0, p.1),
        p.1.lists.1 == p.0.lists.1,
        records_extend(r.0.invocations, r.1.invocations),
        works_fit(d, r.0, p.0.sides.ran()),
        p.1.sides.ran().contains_key(x) && p.1.sides.ran()[x] is Read,
        logged(r.1.logs, x.0, x.1, e),
    ensures
        e.step < r.1.invocations.len(),
        forall|m: Mem| #[trigger]
            work_fits(
                p.1.sides.ran()[x],
                event_of(d, r.1, e),
                r.1.invocations[e.step as int].args,
                m,
            ),
{
    let (p0, p1) = p;
    let (r0, r1) = r;
    lemma_path(p0, d, r0);
    lemma_path(p1, d, r1);
    lemma_state(p0, d);
    lemma_state(p1, d);
    lemma_ran_item(p1, d, r1, x);
    let q = choose|q: int| #[trigger] read_item(p1, r1, x, q);
    let y = p0.lists.1[q];
    let (s0, s1, j, n) = (p0.sides, p1.sides, y.j as int, y.n as int);
    lemma_read_ran(s0, p0.lists.0, p0.lists.1, q);
    s0.lemma_owner_ran_len(j);
    s0.lemma_ran_at(j, n);
    lemma_hosts_later(p0, p1);
    assert(row_grew(s0, s1, j));
    assert(logged(r0.logs, x.0, x.1, e)) by {
        reveal(Sides::logs_are);
        assert(r0.logs[s0.hosts()[j].host()] == s0.hosts()[j].log());
        assert(r1.logs[s1.hosts()[j].host()] == s1.hosts()[j].log());
        assert(s0.hosts()[j].log()[n] == s1.hosts()[j].log()[n]);
    }
    reveal(works_fit);
    reveal(records_extend);
    let (w0, w1) = (s0.ran()[x], s1.ran()[x]);
    assert(x == (x.0, x.1) && x == (s0.hosts()[j].host(), n));
    assert(w0 is Read && w0->Read_src == w1->Read_src);
    assert(e.step < r0.invocations.len());
    let (st0, st1) = (r0.invocations[e.step as int], r1.invocations[e.step as int]);
    assert(st1.plan == st0.plan && st1.args == st0.args);
    assert(event_of(d, r1, e) == event_of(d, r0, e));
    assert forall|m: Mem| #[trigger]
        work_fits(w1, event_of(d, r1, e), r1.invocations[e.step as int].args, m) by {
        assert(work_fits(w0, event_of(d, r0, e), r0.invocations[e.step as int].args, m));
        reveal(work_fits);
        reveal(work_in_views);
    }
}

/// **All host work fits after a call that lists no read.**
pub(in crate::execution_state) proof fn lemma_works_on<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    r: (Run, Run),
)
    requires
        path_holds(p.0, d, r.0) && path_holds(p.1, d, r.1),
        path_later(p.0, p.1),
        p.1.lists.1 == p.0.lists.1,
        records_extend(r.0.invocations, r.1.invocations),
        works_fit(d, r.0, p.0.sides.ran()),
        sources_apart(p.1.sides.ran()),
    ensures
        works_fit(d, r.1, p.1.sides.ran()),
{
    let (p1, r1, ran) = (p.1, r.1, p.1.sides.ran());
    assert forall|h: DeviceId, n: int, e: EventRef|
        is_host(d.devices, h) && #[trigger] logged(r1.logs, h, n, e) && ran.contains_key(
            (h, n),
        ) implies e.step < r1.invocations.len() && forall|m: Mem| #[trigger]
        work_fits(ran[(h, n)], event_of(d, r1, e), r1.invocations[e.step as int].args, m) by {
        let x = (h, n);
        match ran[x] {
            HostWorkEntry::Unit { .. } => lemma_unit_fits(p1, d, r1, x, e),
            HostWorkEntry::Read { .. } => lemma_read_fits_on(p, d, r, x, e),
            HostWorkEntry::Saw => {
                lemma_ran_item(p1, d, r1, x);
                reveal(entry_has);
            },
        }
    }
    reveal(works_fit);
}

// ---------------------------------------------------------------- A submission
/// **The new host units' work fits their events, and no record writes over a source.**
pub(in crate::execution_state) proof fn lemma_submit_sources<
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
        t.turned(),
        submitted(t, s),
        run_later(t.w, t.w2),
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
    assert(t.w2.d == d && run_extends(r0, r1)) by {
        reveal(run_later);
    }
    assert(p0.next >= 1 && readout_facts(p0.opened.1.raw) && p0.opened.1.raw.den() == d) by {
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::is_run);
        reveal(numbers_right);
        t.old.path.lemma_view_opened();
    }
    lemma_path(p0, d, r0);
    lemma_state(p0, d);
    assert(path_later(p0, p1) && p1.lists.1 == p0.lists.1 && t.new.path.startup()
        == t.old.path.startup()) by {
        reveal(sent_path);
        lemma_path(p1, d, r1);
        lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    }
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

// ---------------------------------------------------------------- The open
/// The run of a session that was just opened starts with the opened weights and the load step.
proof fn lemma_opened_starts<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>, w: Served)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
    ensures
        starts_with(w.r, s.session().links, s.path.view().load),
{
    let (p, r, l, g) = (s.path.view(), w.r, s.links(), s.handle.steps().schema());
    let startup = s.path.startup();
    reveal(opened);
    reveal(ExecutionState::is_run);
    s.path.lemma_view_opened();
    lemma_load_fix(
        startup.spec_opened_plans().spec_checked_checkpoint(),
        startup.opened_from().files,
    );
    lemma_path(p, w.d, r);
    lemma_load_listed(
        o.path,
        o.tables,
        InvocationSteps { steps: seq![StepId(0)], names: load_names() },
    );
    lemma_records_are(p.lists.2, r);
    assert(p.lists.2[0].steps == r.invocations[0].steps && p.lists.2[0].names
        == r.invocations[0].names);
    assert(s.ran() == 1) by {
        reveal_with_fuel(steps_ran, 2);
    }
    assert(r.step_graph.steps.len() == 1 && r.step_graph.steps[0] == load_step(g));
    lemma_step_graph_links(l);
    reveal(schema_links);
    lemma_load_names_are();
    lemma_load_name(Seq::empty(), StepId(0));
    assert(seq![StepId(0)][0] == StepId(0));
    assert(r.weights == p.load.weights);
    assert(r.invocations[0].plan == p.load.plan);
    assert(r.invocations[0].steps.contains(StepId(0)));
    assert(r.invocations[0].names == frame_names(Seq::empty(), StepId(0)));
    assert(r.step_graph.steps[0].stage == l.load_stage);
    lemma_starts_with_of(r, l, p.load);
}

/// **The load's host units read the weights' own names, which no record writes; and the run starts
/// with the opened weights.**
pub(in crate::execution_state) proof fn lemma_open_sources<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>, w: Served)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
        records_right(w),
    ensures
        sources_right(s.session(), w),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    let ran = p.sides.ran();
    assert(p.lists.1.len() == 0 && readout_facts(p.opened.1.raw) && p.opened.1.raw.den() == d) by {
        reveal(opened);
        reveal(ExecutionState::is_run);
        s.path.lemma_view_opened();
        lemma_loaded_tables(
            o.path,
            o.tables,
            o.shape,
            InvocationSteps { steps: seq![StepId(0)], names: load_names() },
        );
    }
    lemma_sources_named(p, d, r);
    lemma_unwritten(p, d, r);
    lemma_opened_starts(s, o, w);
    assert(works_fit(d, r, ran)) by {
        reveal(works_fit);
        assert forall|h: DeviceId, n: int, e: EventRef|
            is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, e) && ran.contains_key(
                (h, n),
            ) implies e.step < r.invocations.len() && forall|m: Mem| #[trigger]
            work_fits(ran[(h, n)], event_of(d, r, e), r.invocations[e.step as int].args, m) by {
            lemma_ran_item(p, d, r, (h, n));
            reveal(entry_has);
            if ran[(h, n)] is Unit {
                lemma_unit_fits(p, d, r, (h, n), e);
            }
        }
    }
    reveal(sources_right);
}

// ---------------------------------------------------------------- A pass
/// **The host units of a pass fit their events, and it writes over no source.**
pub(in crate::execution_state) proof fn lemma_passed_sources<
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
        t.turned(),
        passed_out(t, s),
        run_later(t.w, t.w2),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        records_right(t.w2),
    ensures
        sources_right(t.new.session(), t.w2),
{
    let (p0, p1, d, r0, r1) = (t.old.path.view(), t.new.path.view(), t.w.d, t.w.r, t.w2.r);
    lemma_passed(t, s);
    assert(t.old.run_holds(t.w));
    assert(path_holds(p0, d, r0) && sources_right(t.old.session(), t.w)) by {
        reveal(ExecutionState::run_holds);
    }
    assert(t.w2.d == d && run_extends(r0, r1)) by {
        reveal(run_later);
    }
    assert(readout_facts(p0.opened.1.raw) && p0.opened.1.raw.den() == d) by {
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::is_run);
        t.old.path.lemma_view_opened();
    }
    lemma_path(p0, d, r0);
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
