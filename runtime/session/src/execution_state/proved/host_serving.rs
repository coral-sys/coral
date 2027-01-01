//! **The host's own work, as to values** (`lemma_host_values_right`, as `steps` states it): what
//! the run started with, and what the host's own work computed.
//!
//! The first two lines are the invariant's: the run starts with the opened weights and the load
//! record (`sources_right`), and a host unit of the load read each weight (the path's
//! `facts_given`). The third, `engine_units_meet`, is `host_meets::said::lemma_units_meet` applied
//! to two facts of the session's list:
//!
//! - each finished unit that a host built ran as a kernel's unit of its plan, or is the host's read
//!   of an outbox (`lemma_built_said`);
//! - each upload of a finished record copied what its fill left (`lemma_upload_said`): the log
//!   entry comes from `host_filled`, and the fill is a host item of the same record, so the first
//!   fact's lemma for items (`lemma_item_said`) speaks of it.
//!
//! An item is described in two steps: what its host and its log entry say of it (`lemma_item_ran`),
//! and what the plan and verified startup say of its unit (`lemma_item_planned`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::lines::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::restore_uploads::restore_uploads_send_offloaded_bytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_sources::{all_sources_in, lemma_shown_sources};
#[cfg(verus_keep_ghost)]
use super::upload_item::{filled_by, lemma_staged_copy, lemma_staged_op, lemma_upload_item};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_fit::is_restore_upload;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::block_stays::lemma_event_op_of;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{built, built_item};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{lemma_planned_at, runs_subs, unit_named};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::allocation_bytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_meets::planned::given::{
    copy_entries, lemma_copy_entries_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_meets::said::{
    lemma_host_units_said_of, lemma_reads_outbox_of, lemma_unit_said_of, lemma_units_meet,
    lemma_upload_from_of, lemma_uploads_from_of, upload_from,
};
use coral_runtime_execution::session::host_meets::HostRun;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_meets::{
    engine_units_meet, host_units_said, lemma_ran_from, reads_outbox, unit_said,
};
#[cfg(verus_keep_ghost)]
use super::ops_met::lemma_ops_met;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::concurrent_copies::copies_off_staged;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_rows::{host_units_unmixed, lemma_opened_unmixed};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_sources::{unit_sources_in, writes_miss};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_work_facts::host_work_serving_facts;
use coral_runtime_execution::session::opened_ok::OpenCtx;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{opened_ok, plan_ok};
use coral_runtime_execution::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_physical::{
    host_ops_named, lemma_host_ops_named, lemma_named_entry,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_read_ran, lemma_slot_home, lemma_unit_left,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state, path_holds, path_state};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{
    lemma_steps_shape, lemma_written_subs, ran_physical, steps_written,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::host_values::lemma_host_value_at;
use coral_runtime_execution::session::session_run::SessionParts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::{
    host_values_named, lemma_records_are, session_runs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::slot_order::upload_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::copy_entry;
use coral_runtime_runner::host_units::HostWork;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::{host_units_match_policy, on_host, on_device};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{lemma_logged_entry, lemma_submission_logged};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::lemma_item_uses;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::one_owner::lemma_same_item;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    lemma_listed_entries, lemma_listed_item, lemma_listed_logged, lemma_log_of_owners, listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::{
    lemma_reads_planned_at, read_planned, unit_reads_copied_block,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::owner_order::lemma_owner_log;
use coral_runtime_runner::runner::record::{Doing, LogOwner};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    entry_matches_event, lemma_host_owner, lemma_item_parts, log_of, occurrence, owner_id,
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::host_read_unit;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::backend::{DevRange, SlotView};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::frame_args;
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::host_works_did;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{host_entries_own, source_byte};
use coral_spec::execution::plan_verifier::*;

#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry;
use coral_spec::model::eval::Sem;
use coral_spec::execution::memory::{Addr, DeviceId, Mem, MemAssert};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_unfinished;
use coral_spec::execution::run::*;

verus! {

// ---------------------------------------------------------------- What the lemmas read
/// What the lemmas below read of the session's run `r`: the path, the list's records as the run's,
/// the submission rules, and the values that host units have by definition.
#[verifier::opaque]
spec fn serving_ctx<B: Backend, K: HostKernel<B>>(
    h: SessionParts<'static, B, K>,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    &&& path_state(p, d) && p.sides.logs_are(r.logs) && steps_written(d, r) && runs_subs(
        r,
        p.lists.2,
    )
    &&& submission_prefix_rules(d, r)
    &&& h.opened == p.opened && h.host == p.host && host_values_named(h, r)
    &&& env_matches(p.opened.1.policy_env, h.fixed_at_startup.sem)
}

/// Item `i` of the listed record `q` is a host unit that was placed.
spec fn host_item<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, q: int, i: int) -> bool {
    0 <= q < p.lists.0.len() && 0 <= i < p.lists.0[q].placed.len() && i < p.lists.0[q].ws.len()
        && p.lists.0[q].ws[i].work is Host
}

// ---------------------------------------------------------------- 1. A host item
/// What the host keeps of item `i` of record `q`, at entry `e.0`, and what the entry says that the
/// kernel's unit left in the slot (`e.1`).
#[verifier::opaque]
spec fn item_ran<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
    e: ((DeviceId, int), SlotView),
) -> bool {
    let y = p.lists.0[qi.0];
    let w = y.ws[qi.1].work;
    let (x, src, dst) = (p.host.1[w->Host_unit as int], w->Host_from, w->Host_dst);
    &&& is_host(d.devices, e.0.0) && logged(r.logs, e.0.0, e.0.1, occurrence(y.k, y.ws[qi.1]))
        && p.sides.ran().contains_key(e.0)
    &&& p.sides.ran()[e.0] == (HostWorkEntry::Unit {
        src: src.range()@,
        from: src@,
        dst: dst@,
        after: y.left.get(qi.1),
    })
    &&& w->Host_unit < p.host.1.len() && p.host.0.binds(x, frame_args(y.frame), src.range(), dst)
    &&& e.1.range == dst && e.1.bytes == y.left.get(qi.1) && p.host.0.runs(
        x,
        src@,
        src.range(),
        e.1,
    )
}

/// **A placed host item ran on its host as its log entry says.**
proof fn lemma_item_ran<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
    i: int,
) -> (e: ((DeviceId, int), SlotView))
    requires
        path_state(p, d),
        p.sides.logs_are(r.logs),
        submitted_launches_ok(d, r),
        host_item(p, q, i),
    ensures
        item_ran(p, d, r, (q, i), e),
{
    let (s, l) = (p.sides, p.lists);
    let y = l.0[q];
    let occ = occurrence(y.k, y.ws[i]);
    lemma_state(p, d);
    lemma_listed_logged(p.host, s, l, d);
    lemma_listed_entries(p.host, s, l, d);
    lemma_listed_number(p.host, s, l, d);
    lemma_submission_logged(s, l.0, q, i);
    lemma_unit_left(s, l.0, l.1, q, i);
    lemma_log_of_owners(s);
    let owner = y.ws[i].owner;
    let j = owner->Host_0;
    let n = y.placed[i].1 as int;
    assert(owner == LogOwner::Host(j) && j < s.hosts().len());
    let ent = log_of(s, owner)[n];
    let hid = s.hosts()[j as int].host();
    lemma_owner_log(s, owner, r.logs);
    s.lemma_ran_at(j as int, n);
    assert(r.logs[hid][n] == ent && is_host(d.devices, hid));
    assert(ent is Op && ent->Op_at == occ) by {
        reveal(entry_has);
    }
    lemma_logged_entry(p.host, s, l.0, l.1, owner, n);
    assert forall|x: int| 0 <= x < l.1.len() implies !(owner == LogOwner::Host(
        (#[trigger] l.1[x]).j,
    ) && n == l.1[x].n) by {
        lemma_read_ran(s, l.0, l.1, x);
    }
    let (q2, i2) = choose|q2: int, i2: int|
        #![trigger l.0[q2].placed[i2]]
        0 <= q2 < l.0.len() && 0 <= i2 < l.0[q2].placed.len() && i2 < l.0[q2].held.len() && i2
            < l.0[q2].ws.len() && l.0[q2].placed[i2] == (owner, n as nat) && l.0[q2].ws[i2].owner
            == owner && entry_matches_event(
            p.host,
            (l.0[q2].k, l.0[q2].frame, l.0[q2].ws),
            i2,
            (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
            ent,
            l.0[q2].held[i2],
            l.0[q2].left,
        );
    assert(occurrence(l.0[q2].k, l.0[q2].ws[i2]) == occ) by {
        reveal(entry_matches_event);
        reveal(entry_has);
    }
    lemma_item_parts(s, y.k, y.ws[i]);
    lemma_item_parts(s, l.0[q2].k, l.0[q2].ws[i2]);
    assert(q2 == q);
    lemma_same_item(y.k, y.ws, i, i2);
    reveal(entry_matches_event);
    let w = y.ws[i].work;
    let sv = choose|sv: SlotView|
        sv.range == w->Host_dst && sv.bytes == y.left.get(i) && #[trigger] p.host.0.runs(
            p.host.1[w->Host_unit as int],
            w->Host_from@,
            w->Host_from.range(),
            sv,
        );
    let e = ((hid, n), sv);
    assert(item_ran(p, d, r, (q, i), e)) by {
        reveal(item_ran);
    }
    e
}

/// Verified startup found that a kernel's unit means its op under the policy and the number formats
/// that the plans were opened over.
proof fn lemma_unit_means<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    kern: K,
    sem: Sem,
    at: (int, int, int),
    x: K::Unit,
)
    requires
        opened_ok::<B, K>(o, c, kern),
        env_matches(c.policy_env, sem),
        0 <= at.0 < o.spec_plans().len(),
        0 <= at.1 < o.spec_plans()[at.0].spec_host_units().len(),
        o.spec_plans()[at.0].spec_host_units()[at.1].has(at.2, HostWork::Kernel(x)),
    ensures
        kern.means(x, sem),
{
    reveal(opened_ok);
    let po = o.spec_plans()[at.0];
    assert(plan_ok::<B, K>(po, c, kern, o.spec_hosts(), at.0));
    reveal(plan_ok);
    assert(host_units_match_policy::<B, K>(
        po.spec_host_units()[at.1],
        kern,
        c.policy_env.policy,
        c.policy_env.codecs,
    ));
    reveal(host_units_match_policy);
}

/// **A host item's unit is its plan's**: it has the contract of the plan's unit, which has one
/// event; it means its op; and the record's inner values of that unit are the kernel's own, from
/// the memory that the unit started from. `src`: where the unit's source is.
proof fn lemma_item_planned<B: Backend, K: HostKernel<B>>(
    h: SessionParts<'static, B, K>,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
    i: int,
)
    requires
        serving_ctx(h, p, d, r),
        host_item(p, q, i),
        ({
            let y = p.lists.0[q];
            let w = y.ws[i].work;
            w->Host_unit < p.host.1.len() && p.host.0.binds(
                p.host.1[w->Host_unit as int],
                frame_args(y.frame),
                w->Host_from.range(),
                w->Host_dst,
            )
        }),
    ensures
        ({
            let y = p.lists.0[q];
            let (x, u) = (p.host.1[y.ws[i].work->Host_unit as int], y.ws[i].unit as int);
            let rec = r.invocations[q].units[u];
            &&& y.k == q && q < r.invocations.len() && 0 <= u < r.invocations[q].units.len()
                && y.ws[i].local == 0
            &&& occurrence(y.k, y.ws[i]) == (EventRef { step: q as nat, unit: u as nat, local: 0 })
            &&& p.host.0.contract(x) == contract_of(d, r.invocations[q].plan, u) && p.host.0.means(
                x,
                h.fixed_at_startup.sem,
            )
            &&& rec.args == frame_args(y.frame) && rec.events.len() == 1
            &&& rec.body_values == p.host.0.body(
                x,
                h.fixed_at_startup.sem,
                rec.events[0].m0,
                rec.args,
            )
        }),
{
    reveal(serving_ctx);
    let (s, l) = (p.sides, p.lists);
    let y = l.0[q];
    let w = y.ws[i];
    let x = p.host.1[w.work->Host_unit as int];
    let u = w.unit as int;
    let plan = r.invocations[q].plan as int;
    lemma_state(p, d);
    lemma_planned_at(d, r, s, p.host, p.opened.0, l, q);
    assert(q < r.invocations.len() && built_item::<B, K>(d, r, s, p.host, q as nat, y.ws, i)) by {
        reveal(built);
    }
    lemma_item_parts(s, y.k, w);
    lemma_steps_shape(d, r);
    assert(invocation_shape_ok(d, r.invocations[q]));
    assert(u < d.plans[plan].units.len() && w.local < contract_of(d, plan as nat, u).events.len()
        && p.host.0.contract(x) == contract_of(d, plan as nat, u)) by {
        reveal(built_item);
    }
    p.host.0.lemma_sent(
        x,
        frame_args(y.frame),
        w.work->Host_from.range(),
        w.work->Host_dst,
        arbitrary::<Mem>(),
    );
    assert(p.opened.0.spec_plans().len() == d.plans.len()) by {
        coral_runtime_execution::session::opened_ok::lemma_opened_hosts::<B, K>(
            p.opened.0,
            p.opened.1,
            p.host.0,
        );
    }
    assert(unit_named(p.opened.0, p.host.1, l.2[q].plan, y.ws[i]));
    reveal(unit_named);
    let n = choose|n: int|
        0 <= n < p.opened.0.spec_plans()[plan].spec_host_units().len()
            && #[trigger] p.opened.0.spec_plans()[plan].spec_host_units()[n].has(
            u,
            HostWork::Kernel(x),
        );
    lemma_unit_means::<B, K>(
        p.opened.0,
        p.opened.1,
        p.host.0,
        h.fixed_at_startup.sem,
        (plan, n, u),
        x,
    );
    lemma_host_value_at(h, r, q, n, u, x);
    assert(r.invocations[q].units[u].args == r.invocations[q].args);
    assert(entry(r.invocations[q].units[u]) == r.invocations[q].units[u].events[0].m0);
}

/// **A placed host item whose op finished is said** (`unit_said`): op `x` of the trace is the
/// item's. The slot has the item's range and what the record has it leave there.
proof fn lemma_item_said<B: Backend, K: HostKernel<B>>(
    h: SessionParts<'static, B, K>,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
    x: int,
) -> (e: ((DeviceId, int), K::Unit, SlotView))
    requires
        serving_ctx(h, p, d, r),
        host_item(p, qi.0, qi.1),
        0 <= x < r.trace.ops.len(),
        op_ref(r.trace.ops[x]) == occurrence(p.lists.0[qi.0].k, p.lists.0[qi.0].ws[qi.1]),
        finished(r.trace.ops[x]),
    ensures
        unit_said(
            p.host.0,
            h.fixed_at_startup.sem,
            d,
            r,
            p.sides.ran(),
            (qi.0, r.trace.ops[x].unit as int, x),
            e,
        ),
        e.2.range == p.lists.0[qi.0].ws[qi.1].work->Host_dst,
        e.2.bytes == p.lists.0[qi.0].left.get(qi.1),
{
    let (q, i) = qi;
    assert(path_state(p, d) && p.sides.logs_are(r.logs) && submitted_launches_ok(d, r)) by {
        reveal(serving_ctx);
        reveal(submission_prefix_rules);
    }
    let g = lemma_item_ran(p, d, r, q, i);
    reveal(item_ran);
    lemma_item_planned(h, p, d, r, q, i);
    let e = (g.0, p.host.1[p.lists.0[q].ws[i].work->Host_unit as int], g.1);
    let (y, w) = (p.lists.0[q], p.sides.ran()[g.0]);
    lemma_ran_from(p.host.0, e.1, frame_args(y.frame), w, e.2, y.ws[i].work->Host_from.range());
    lemma_unit_said_of(
        p.host.0,
        h.fixed_at_startup.sem,
        d,
        r,
        p.sides.ran(),
        (q, r.trace.ops[x].unit as int, x),
        e,
    );
    e
}

// ---------------------------------------------------------------- 2. Each unit that a host built
/// The op of a finished unit that a host built, and the host that all its launches are on.
proof fn lemma_built_op(d: Deployment, r: Run, k2: int, u: int) -> (x: (int, DeviceId))
    requires
        host_units_unmixed(d),
        0 <= k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len(),
        invocation_shape_ok(d, r.invocations[k2]),
        r.invocations[k2].units[u].events.len() == contract_of(
            d,
            r.invocations[k2].plan,
            u,
        ).events.len(),
        unit_host_built(d, r.invocations[k2].plan, u),
        unit_finished(r, k2, u),
    ensures
        0 <= x.0 < r.trace.ops.len() && finished(r.trace.ops[x.0]),
        op_ref(r.trace.ops[x.0]) == (EventRef { step: k2 as nat, unit: u as nat, local: 0 }),
        is_host(d.devices, x.1) && parts(d, r, op_ref(r.trace.ops[x.0])).contains(x.1),
{
    let q = r.invocations[k2].plan;
    let c = contract_of(d, q, u);
    let (j, l) = choose|j: int, l: int|
        0 <= j < c.events.len() && 0 <= l < c.events[j].launches.len() && is_host(
            d.devices,
            (#[trigger] c.events[j].launches[l]).device,
        );
    let hid = c.events[j].launches[l].device;
    assert(on_device(d, q, u, hid)) by {
        reveal(on_device);
    }
    assert(on_host(d, q, u, hid)) by {
        reveal(host_units_unmixed);
    }
    assert(c.events[0].launches.len() > 0 && c.events[0].launches[0].device == hid) by {
        reveal(on_host);
    }
    reveal(unit_finished);
    assert(event_finished(r, k2, u, 0));
    reveal(event_finished);
    let x = choose|x: int|
        0 <= x < r.trace.ops.len() && #[trigger] r.trace.ops[x].step == k2 && r.trace.ops[x].unit
            == u && r.trace.ops[x].local == 0 && finished(r.trace.ops[x]);
    let e = op_ref(r.trace.ops[x]);
    assert(event_of(d, r, e) == c.events[0]);
    assert(launched_on(event_of(d, r, e), hid));
    (x, hid)
}

/// The unit of a listed host read is one that reads an outbox.
proof fn lemma_read_is_outbox<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    x: int,
)
    requires
        path_state(p, d),
        runs_subs(r, p.lists.2),
        0 <= x < p.lists.1.len(),
        p.lists.1[x].at.step < r.invocations.len(),
    ensures
        reads_outbox(
            d,
            r.invocations[p.lists.1[x].at.step as int].plan,
            p.lists.1[x].at.unit as int,
        ),
{
    let (s, l) = (p.sides, p.lists);
    let at = l.1[x].at;
    lemma_state(p, d);
    assert(read_planned(d, s, l.2, l.1[x])) by {
        reveal(listed);
        lemma_reads_planned_at(d, s, l.2, l.1, x);
    }
    let q = l.2[at.step as int].plan;
    assert(r.invocations[at.step as int].plan == q) by {
        reveal(runs_subs);
        assert(l.2[at.step as int] == l.2[at.step as int]);
    }
    let hid = s.hosts()[l.1[x].j as int].host();
    assert(unit_reads_copied_block(d, q, at.unit as int, hid)) by {
        reveal(read_planned);
    }
    reveal(unit_reads_copied_block);
    let v = choose|v: coral_spec::execution::memory::View| #[trigger]
        host_read_unit(d, q, at.unit as int, hid, v);
    lemma_reads_outbox_of(d, q, at.unit as int, hid, v);
}

/// **Which item an entry belongs to**: entry `at` of a host's log, of an occurrence `occ` whose
/// unit reads no outbox, belongs to a placed host item of the list.
proof fn lemma_entry_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    occ: EventRef,
) -> (qi: (int, int))
    requires
        path_state(p, d),
        p.sides.logs_are(r.logs) && runs_subs(r, p.lists.2) && submitted_launches_ok(d, r),
        p.sides.ran().contains_key(at),
        logged(r.logs, at.0, at.1, occ),
        occ.step < r.invocations.len(),
        !reads_outbox(d, r.invocations[occ.step as int].plan, occ.unit as int),
    ensures
        host_item(p, qi.0, qi.1),
        occurrence(p.lists.0[qi.0].k, p.lists.0[qi.0].ws[qi.1]) == occ,
{
    let (s, l, n) = (p.sides, p.lists, at.1);
    lemma_state(p, d);
    s.lemma_owners_fit();
    let j0 = s.lemma_ran_only(at);
    let j = j0 as usize;
    assert(j as int == j0);
    let owner = LogOwner::Host(j);
    lemma_host_owner(s, j);
    lemma_owner_log(s, owner, r.logs);
    let ent = log_of(s, owner)[n];
    assert(ent is Op && ent->Op_at == occ) by {
        assert(r.logs[at.0][n] == ent && is_host(d.devices, at.0));
        reveal(entry_has);
    }
    lemma_listed_entries(p.host, s, l, d);
    lemma_logged_entry(p.host, s, l.0, l.1, owner, n);
    assert forall|z: int| 0 <= z < l.1.len() implies (#[trigger] l.1[z]).at != occ by {
        if l.1[z].at == occ {
            lemma_read_is_outbox(p, d, r, z);
        }
    }
    let (q, i) = choose|q: int, i: int|
        #![trigger l.0[q].placed[i]]
        0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len() && i < l.0[q].held.len() && i
            < l.0[q].ws.len() && l.0[q].placed[i] == (owner, n as nat) && l.0[q].ws[i].owner
            == owner && entry_matches_event(
            p.host,
            (l.0[q].k, l.0[q].frame, l.0[q].ws),
            i,
            (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
            ent,
            l.0[q].held[i],
            l.0[q].left,
        );
    assert(occurrence(l.0[q].k, l.0[q].ws[i]) == occ) by {
        reveal(entry_matches_event);
        reveal(entry_has);
    }
    lemma_listed_item(p.host, s, l, d, q, i);
    (q, i)
}

/// **A finished unit that a host built, and that is no read of an outbox, ran as a kernel's unit of
/// its plan.** The trust assumption about host work gives its entry in a host's log, and the list
/// says which item that entry belongs to.
proof fn lemma_built_said<B: Backend, K: HostKernel<B>>(
    h: SessionParts<'static, B, K>,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k2: int,
    u: int,
) -> (at: (int, ((DeviceId, int), K::Unit, SlotView)))
    requires
        serving_ctx(h, p, d, r),
        ran_physical(h, d, r) && h.sides == p.sides,
        0 <= k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len(),
        unit_host_built(d, r.invocations[k2].plan, u),
        !reads_outbox(d, r.invocations[k2].plan, u),
        unit_finished(r, k2, u),
    ensures
        unit_said(p.host.0, h.fixed_at_startup.sem, d, r, p.sides.ran(), (k2, u, at.0), at.1),
{
    let (s, l) = (p.sides, p.lists);
    assert(path_state(p, d) && s.logs_are(r.logs) && steps_written(d, r) && runs_subs(r, l.2)
        && submitted_launches_ok(d, r)) by {
        reveal(serving_ctx);
        reveal(submission_prefix_rules);
    }
    assert(host_units_unmixed(d)) by {
        lemma_state(p, d);
        lemma_opened_unmixed::<B, K>(p.opened.0, p.opened.1, p.host.0);
    }
    let (x, hid) = {
        lemma_steps_shape(d, r);
        lemma_built_op(d, r, k2, u)
    };
    assert(host_ops_named(d, r, h.sides.ran())) by {
        reveal(ran_physical);
        lemma_host_ops_named(d, r, h.sides.ran());
    }
    let n = lemma_named_entry(d, r, h.sides.ran(), hid, x);
    let qi = lemma_entry_item(p, d, r, (hid, n), op_ref(r.trace.ops[x]));
    assert(l.0[qi.0].k == qi.0 && qi.0 == k2) by {
        lemma_state(p, d);
        lemma_listed_number(p.host, s, l, d);
        lemma_item_parts(s, l.0[qi.0].k, l.0[qi.0].ws[qi.1]);
    }
    let e = lemma_item_said(h, p, d, r, qi, x);
    (x, e)
}

// ---------------------------------------------------------------- 3. The uploads
/// **Every staged entry of the logs is one copy of as many bytes as its slot has.**
proof fn lemma_entries_copy<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        path_holds(p, d, r),
        submitted_launches_ok(d, r),
    ensures
        copy_entries(r),
{
    assert forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && (#[trigger] r.logs[dev][n]) is Op
            && r.logs[dev][n]->Op_staged is Some implies exists|
        code: Seq<u8>,
        slot: DevRange,
        dst: DevRange,
        bytes: Seq<u8>,
    | #[trigger]
        copy_entry(r.logs[dev][n], code, slot, dst, bytes) by {
        lemma_staged_off_host(d, r, dev, n);
        let c = lemma_staged_copy(p, d, r, (dev, n));
        assert(copy_entry(r.logs[dev][n], B::copy_code(), c.0, c.1, c.2));
    }
    lemma_copy_entries_of(r);
}

/// No host's log has a staged entry.
proof fn lemma_staged_off_host(d: Deployment, r: Run, dev: DeviceId, n: int)
    requires
        submitted_launches_ok(d, r),
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len(),
        r.logs[dev][n] is Op && r.logs[dev][n]->Op_staged is Some,
    ensures
        !is_host(d.devices, dev),
{
    let e = r.logs[dev][n]->Op_at;
    assert(is_upload(d, r, e) && parts(d, r, e).contains(dev));
    reveal(is_upload);
    assert(launched_on(event_of(d, r, e), dev));
}

/// The plan checks that the lemmas below rest on, of the path's own plan data.
spec fn plan_checked<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment) -> bool {
    p.opened.1.raw.den() == d && readout_facts(p.opened.1.raw) && copies_ok(p.opened.1.raw)
}

/// A slot that a host unit filled and that has a byte lies on a host: it is one whole entry of the
/// homes at open there.
proof fn lemma_slot_on_host<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    i: int,
)
    requires
        path_state(p, d) && plan_checked(p, d),
        host_item(p, q, i),
        p.lists.0[q].ws[i].work->Host_dst.len() > 0,
    ensures
        is_host(d.devices, p.lists.0[q].ws[i].work->Host_dst.device()),
{
    let (recs, raw, made) = (p.lists.0, p.opened.1.raw, p.homes.at_open());
    let dst = recs[q].ws[i].work->Host_dst;
    lemma_state(p, d);
    lemma_item_uses(recs, (q, i));
    let l = lemma_slot_home(raw, recs, made, dst.addrs(), (q, i));
    assert(dst.addrs().contains(dst.addr()));
    assert(allocation_bytes(made[l]).contains(dst.addr()));
    let x = made[l].device as int;
    assert(d.devices[x] == raw.devices@[x].den() && d.devices.len() == raw.devices@.len()) by {
        reveal(DeploymentData::den);
    }
}

/// The log entry of upload op `i`, and its item with its fill (`filled_by`).
proof fn lemma_upload_filled<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: nat,
    i: int,
) -> (x: ((DeviceId, int), (int, int, int)))
    requires
        path_holds(p, d, r),
        unfinished_physical(d, r, k) && device_trace_logged(d, r),
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].staged is Some,
        !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int),
        !is_restore_upload(d, r, i),
    ensures
        upload_entry(r, i, x.0),
        r.logs[x.0.0][x.0.1]->Op_at == op_ref(r.trace.ops[i]),
        filled_by(p, r, x.0, x.1),
{
    lemma_unfinished(d, r, k);
    let u = lemma_staged_op(d, r, i);
    (u, lemma_upload_item(p, d, r, u))
}

/// The op of a placed host item of a finished record: it is in the trace, and it finished.
proof fn lemma_item_op<B: Backend, K: HostKernel<B>>(
    h: SessionParts<'static, B, K>,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: nat,
    qi: (int, int),
) -> (x: int)
    requires
        serving_ctx(h, p, d, r),
        unfinished_physical(d, r, k),
        host_item(p, qi.0, qi.1),
        p.lists.0[qi.0].k <= k,
    ensures
        0 <= x < r.trace.ops.len(),
        op_ref(r.trace.ops[x]) == occurrence(p.lists.0[qi.0].k, p.lists.0[qi.0].ws[qi.1]),
        finished(r.trace.ops[x]),
{
    let (q, i) = qi;
    assert(path_state(p, d) && p.sides.logs_are(r.logs) && submitted_launches_ok(d, r)) by {
        reveal(serving_ctx);
        reveal(submission_prefix_rules);
    }
    let g = lemma_item_ran(p, d, r, q, i);
    reveal(item_ran);
    lemma_item_planned(h, p, d, r, q, i);
    assert(invocations_complete(d, r, k as int)) by {
        lemma_unfinished(d, r, k);
    }
    lemma_event_op_of(d, r, k, occurrence(p.lists.0[q].k, p.lists.0[q].ws[i]))
}

/// **An upload of a finished record that does not come out of a host cache slot copied what an
/// earlier host unit of the record left in its slot.**
proof fn lemma_upload_said<B: Backend, K: HostKernel<B>>(
    h: SessionParts<'static, B, K>,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: nat,
    i: int,
) -> (by: (int, ((DeviceId, int), K::Unit, SlotView), ((DeviceId, int), (Seq<u8>, DevRange))))
    requires
        serving_ctx(h, p, d, r) && plan_checked(p, d) && path_holds(p, d, r),
        unfinished_physical(d, r, k) && device_trace_logged(d, r),
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].step <= k,
        r.trace.ops[i].staged is Some,
        !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int),
        !is_restore_upload(d, r, i),
    ensures
        upload_from(p.host.0, h.fixed_at_startup.sem, d, r, p.sides.ran(), i, by),
{
    assert(path_state(p, d) && p.sides.logs_are(r.logs)) by {
        reveal(serving_ctx);
    }
    let (u, (q, iu, f)) = lemma_upload_filled(p, d, r, k, i);
    let y = p.lists.0[q];
    let (slot, occ) = (y.ws[f].work->Host_dst, occurrence(y.k, y.ws[f]));
    assert(host_item(p, q, f) && ref_lt(occ, op_ref(r.trace.ops[i])) && occ.step
        == r.trace.ops[i].step && copy_entry(
        r.logs[u.0][u.1],
        B::copy_code(),
        slot,
        y.ws[iu].work->Upload_dst,
        y.left.get(f),
    )) by {
        reveal(filled_by);
    }
    assert(y.k == q && occ.step == y.k) by {
        lemma_state(p, d);
        lemma_listed_number(p.host, p.sides, p.lists, d);
        lemma_item_parts(p.sides, y.k, y.ws[f]);
    }
    let x = lemma_item_op(h, p, d, r, k, (q, f));
    let e = lemma_item_said(h, p, d, r, (q, f), x);
    if slot.len() > 0 {
        lemma_slot_on_host(p, d, q, f);
    }
    let by = (x, e, (u, (B::copy_code(), y.ws[iu].work->Upload_dst)));
    lemma_upload_from_of(p.host.0, h.fixed_at_startup.sem, d, r, p.sides.ran(), i, by);
    by
}

// ---------------------------------------------------------------- 4. The session's run
/// `serving_ctx`, from the invariant, and the plan facts of the path's own plan data.
proof fn lemma_ctx<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
        unfinished_physical(w.d, w.r, k),
    ensures
        serving_ctx(s.session(), s.path.view(), w.d, w.r),
        plan_checked(s.path.view(), w.d),
        path_holds(s.path.view(), w.d, w.r),
{
    let (p, h, d, r) = (s.path.view(), s.session(), w.d, w.r);
    assert(s.state_holds() && s.run_holds(w));
    assert(path_holds(p, d, r)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p, d, r);
    lemma_records_are(p.lists.2, r);
    assert(runs_subs(r, p.lists.2)) by {
        reveal(runs_subs);
    }
    s.path.lemma_view_opened();
    lemma_unfinished(d, r, k);
    assert(host_values_named(h, r) && d == s.path.startup().served().d()) by {
        reveal(ExecutionState::is_run);
    }
    assert(plan_checked(p, d)) by {
        s.lemma_readout_facts();
        s.lemma_copies_ok();
        s.lemma_raw_is_deployment();
    }
    assert(serving_ctx(h, p, d, r)) by {
        reveal(serving_ctx);
    }
}

/// **What the host's own work computed meets its contracts**, in the session's run.
pub(in crate::execution_state) proof fn lemma_session_units<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
        unfinished_physical(w.d, w.r, k),
        entry_facts_hold_below(w.d, w.r, w.r.trace.ops.len() as int) && host_entries_own(w.d, w.r),
        host_works_did(w.d, w.r, s.session().sides.ran()),
        ran_physical(s.session(), w.d, w.r),
        restore_uploads_send_offloaded_bytes(w.d, w.r) && copies_off_staged(w.d, w.r),
    ensures
        engine_units_meet(s.session().fixed_at_startup.sem, w.d, w.r, k),
{
    let (p, h, d, r) = (s.path.view(), s.session(), w.d, w.r);
    let (x, ran, sem, kern) = (p.opened.1.raw, p.sides.ran(), h.fixed_at_startup.sem, p.host.0);
    lemma_ctx(s, w, k);
    lemma_path(p, d, r);
    lemma_steps_shape(d, r);
    assert(device_trace_logged(d, r)) by {
        reveal(ran_physical);
    }
    assert(sources_right(h, w) && records_right(w)) by {
        assert(s.run_holds(w));
        reveal(ExecutionState::run_holds);
    }
    reveal(sources_right);
    reveal(records_right);
    let src = {
        reveal(sources_unwritten);
        choose|src: ISet<Addr>| #[trigger] all_sources_in(d, ran, src) && writes_miss(d, r, src)
    };
    lemma_shown_sources(d, r, ran, src);
    assert(submitted_launches_ok(d, r)) by {
        lemma_unfinished(d, r, k);
        reveal(submission_prefix_rules);
    }
    lemma_entries_copy(p, d, r);
    assert forall|k2: int, u: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
            && unit_host_built(d, r.invocations[k2].plan, u) && !reads_outbox(
            d,
            r.invocations[k2].plan,
            u,
        ) && #[trigger] unit_finished(r, k2, u) implies exists|
        i: int,
        e: ((DeviceId, int), K::Unit, SlotView),
    | #[trigger]
        unit_said(kern, sem, d, r, ran, (k2, u, i), e) by {
        let at = lemma_built_said(h, p, d, r, k2, u);
        assert(unit_said(kern, sem, d, r, ran, (k2, u, at.0), at.1));
    }
    lemma_host_units_said_of(kern, sem, d, r, ran, k);
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step <= k && r.trace.ops[i].staged is Some
            && !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int)
            && !is_restore_upload(d, r, i) implies exists|
        by: (int, ((DeviceId, int), K::Unit, SlotView), ((DeviceId, int), (Seq<u8>, DevRange))),
    | #[trigger]
        upload_from(kern, sem, d, r, ran, i, by) by {
        let by = lemma_upload_said(h, p, d, r, k, i);
        assert(upload_from(kern, sem, d, r, ran, i, by));
    }
    lemma_uploads_from_of(kern, sem, d, r, ran, k);
    let bodies = lemma_written_subs(d, r, p.lists.2);
    let hr = HostRun { ran, records: p.lists.2, bodies, last_record: k };
    lemma_units_meet(kern, sem, x, r, hr, src);
}

/// **The host's own work, as to values**: the run starts with the opened weights and the load
/// record (`sources_right`), a host unit of it read each weight from the file's bytes (the path's
/// `facts_given`), and each host unit computed what its contract says (`host_values_named`).
pub(in crate::execution_state) proof fn lemma_host_values_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_at(s, w, k),
        startup_facts(s, ck),
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r),
        unfinished_physical(w.d, w.r, k),
        host_works_did(w.d, w.r, s.session().sides.ran()),
        ran_physical(s.session(), w.d, w.r),
        device_ok(w.sem, w.d, w.r),
    ensures
        host_work_serving_facts(s.session(), w.d, w.r, k),
{
    lemma_ops_met(s, w, k, ck);
    lemma_session_units(s, w, k);
    lemma_ctx(s, w, k);
    lemma_path(s.path.view(), w.d, w.r);
    assert(sources_right(s.session(), w)) by {
        assert(s.run_holds(w));
        reveal(ExecutionState::run_holds);
    }
    reveal(sources_right);
    reveal(host_work_serving_facts);
}

} // verus!
