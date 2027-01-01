//! **What the records of one submission's update sent**: run `i` of an update is a record on the
//! path's list (`run_on_list`), and its upload on each GPU copies the bytes that a host fill left
//! in its slot, which are the run's (`lemma_run_placed`, `lemma_upload_sent`). `records_upload`
//! reads this of a GPU's log, `invocations_sent` of each entry that a submission adds. It calls
//! `slot_fills` alone.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::slot_fills::FillAt;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::staged_copy::{moves, staged_copy};
#[cfg(verus_keep_ghost)]
use super::slot_fills::lemma_fill_left;
use super::super::clauses::*;
use super::super::steps::run::*;
use super::super::steps::submit::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{lemma_planned_at, runs_subs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{built, built_item, copy_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::table_sent::lemma_run_call;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::inbox_given::{inbox_given, part_item, part_taken};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::staged_mem;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::channel::{covers, lemma_sent, sent, Patch, StagedRegion};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::allocation_bytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::inbox_names::allocation_ranges_below;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{lemma_opened_host_free, opened_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::host_free::{
    host_units_free, lemma_host_event_free,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_item_named, lemma_slot_home, lemma_unit_did, lemma_units_named, lemma_updates_kept,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_state_table, lemma_path, lemma_state};
use coral_runtime_execution::session::path::view::{PathLists, PathView};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::copy_entry;
use coral_runtime_runner::runner::record::kept::InvocationSubmission;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::lemma_listed_item;
use coral_runtime_runner::runner::record::Doing;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{lemma_item_parts, occurrence, owner_id};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::block_table::words_below;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::carried::table_facts::{
    copy_keeps, lemma_copy_keeps, run_filled,
};
use coral_runtime_table_checks::staged_facts::device_table::TableRun;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::device_table::run_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::params_are;
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{fill_states, slot_whole};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::const_len::{const_len, lemma_const_bytes};
use coral_runtime_table_checks::staged_facts::table_open::UpdatePlan;
use coral_plan_verifier::staged_copy::StagedCopy;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_open::{
    contract_at, run_copy, from_peer, run_ints, table_opened, update_opened, updates_opened,
    uploads_listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::on_host;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::lemma_item_uses;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
use coral_runtime_plugin::plugin::backend::{DevRange, SlotView};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::frame_args;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host_sources::{gave, lemma_one_content, names_ok, part_of};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, buffer_bytes, contract_of, is_host, launched_on, plan_event, unit_host_built,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes};
use coral_spec::execution::memory::{Addr, Args, BufferId, DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{addr_plus, byte_range, read_bytes, MemRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::staged_tables::only_upload_writes;
use coral_spec::execution::run::{EventRef, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{is_upload, parts};
use vstd::prelude::*;

verus! {

/// **Item `at.1` of record `at.0` is an upload, and its copy is `c`**: the code, the slot, the
/// destination, and the bytes that the host unit which filled the slot left in it.
// verus-lint: allow(bytes): the copy's code and the slot's bytes, as the log and the record keep them
#[verifier::opaque]
pub(crate) open spec fn upload_of(
    l: PathLists,
    at: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
) -> bool {
    let x = l.0[at.0];
    &&& 0 <= at.0 < l.0.len() && 0 <= at.1 < x.placed.len() && at.1 < x.ws.len()
    &&& x.ws[at.1].work matches Doing::Upload { dst, fill } && {
        &&& dst == c.2 && fill < x.ws.len() && x.left.get(fill as int) == c.3
        &&& x.ws[fill as int].work matches Doing::Host { dst: slot, .. } && slot == c.1
    }
}

/// **An item of a listed record is its plan's** (`built_item`), at the record's arguments, which
/// fit the plan.
pub(super) proof fn lemma_item_built<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
)
    requires
        path_holds(p, d, r),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].ws.len(),
    ensures
        built_item::<B, K>(d, r, p.sides, p.host, qi.0 as nat, p.lists.0[qi.0].ws, qi.1),
        r.invocations[qi.0].plan < d.plans.len() && args_ok(
            d,
            r.invocations[qi.0].plan,
            r.invocations[qi.0].args,
        ),
        r.invocations[qi.0].args == frame_args(p.lists.0[qi.0].frame) && p.lists.0[qi.0].k == qi.0,
{
    let (l, q) = (p.lists, qi.0);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(l.2, r);
    assert(runs_subs(r, l.2)) by {
        reveal(runs_subs);
    }
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, l, q);
    reveal(built);
}

/// **The fill is the plan's, and the only one of its slot**: no other event of the plan writes the
/// slot, and it states that the slot's words are the inbox's. `part_copy` says it of a step's
/// block; verified startup's check of the update plans says it of a run of the block table.
#[verifier::opaque]
pub(crate) open spec fn fill_alone(f: FillAt) -> bool {
    let (d, q, u) = (f.d, f.at.0, f.at.1);
    &&& 0 <= q < d.plans@.len() && f.n % 4 == 0 && fill_states(d, q, u, f.slot, f.inbox, f.n / 4)
    &&& slot_whole(d, q, u, f.slot, f.n) && const_len(d.plans@[q].frame, f.inbox.0 as int, f.n)
    &&& only_upload_writes(d.den(), q as nat, u, 0, BufferId(f.slot.0 as nat))
}

/// **The unit that filled the slot is the plan's fill**: its contract writes exactly the slot's
/// range, and no other unit writes a byte of it.
proof fn lemma_fill_unit<B: Backend, K: HostKernel<B>>(
    k: K,
    u: K::Unit,
    at: (FillAt, int),
    src: (DevRange, Seq<u8>),
    sv: SlotView,
)
    requires
        fill_alone(at.0),
        ({
            let (f, unit) = at;
            let (d, q) = (f.d.den(), f.at.0 as nat);
            let c = contract_of(d, q, unit);
            &&& 0 <= unit < d.plans[q as int].units.len() && k.contract(u) == c
                && c.events[0].int_pre.len() == 0
            &&& args_ok(d, q, f.args) && sv.range.addr() == f.slot_at() && sv.range.len() == f.n
        }),
        k.binds(u, at.0.args, src.0, sv.range) && k.runs(u, src.1, src.0, sv),
        src.1.len() == src.0.len() && sv.bytes.len() == sv.range.len(),
    ensures
        at.1 == at.0.at.1,
{
    let (f, unit) = at;
    let (d, q, m) = (f.d.den(), f.at.0 as nat, arbitrary::<Mem>());
    reveal(fill_alone);
    reveal(slot_whole);
    k.lemma_fits(u, f.args, src.0, src.1, sv, m);
    let e = contract_of(d, q, unit).events[0];
    assert(ints_hold(e.int_pre, m, f.args));
    lemma_const_bytes(f.d, q, f.args, f.slot.0, f.n);
    if unit != f.at.1 {
        reveal(only_upload_writes);
        assert(plan_event(d, q, unit, 0));
        assert(views_write_bytes(m, f.args, e.writes).disjoint(
            buffer_bytes(f.args, d.plans[q as int].frame, BufferId(f.slot.0 as nat)),
        ));
        assert(sv.range.addrs().contains(sv.range.addr()));
        assert(false);
    }
}

/// **The bytes that an upload stages are the part of the block that its fill's inbox has**: upload
/// `qi.1` of listed record `qi.0`, whose copy is `c`. `f`: the plan's fill of the slot; `part` of
/// `block`: what some host unit of the record was given at the inbox. It need not be the unit that
/// filled this slot, nor have run: the session names a byte once, so all units that read it read
/// the same (`lemma_item_named`).
pub(crate) proof fn lemma_slot_has<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
    f: FillAt,
    part: (InboxPart, Seq<u8>),
)
    requires
        path_holds(p, d, r),
        upload_of(p.lists, qi, c),
        fill_alone(f) && f.d == p.opened.1.raw && f.at.0 == r.invocations[qi.0].plan && f.args
            == r.invocations[qi.0].args,
        c.1.addr() == f.slot_at() && c.1.len() == f.n,
        part.0.buffer == f.inbox && part.0.end - part.0.start == f.n,
        part_taken(p.lists.0[qi.0].frame, p.lists.0[qi.0].ws, part.0, part.1),
    ensures
        c.3 == part.1.subrange(part.0.start as int, part.0.end as int),
{
    let (l, q, raw) = (p.lists, qi.0, p.opened.1.raw);
    let x = l.0[q];
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(l.2, r);
    lemma_listed_number(p.host, p.sides, l, d);
    reveal(upload_of);
    lemma_listed_item(p.host, p.sides, l, d, q, qi.1);
    let j = x.ws[qi.1].work->Upload_fill as int;
    let w = x.ws[j];
    let (from, sv) = (w.work->Host_from, lemma_unit_did(p, d, q, j));
    let u = p.host.1[w.work->Host_unit as int];
    lemma_item_built(p, d, r, qi);
    lemma_fill_contract(p, d, r, (q, j));
    // What it read, and what the inbox has.
    let bytes = part.1.subrange(part.0.start as int, part.0.end as int);
    reveal(part_taken);
    let i2 = choose|i2: int| #[trigger] part_item(x.frame, x.ws, part.0, part.1, i2);
    reveal(part_item);
    let had = x.ws[i2].work->Host_from;
    lemma_item_named(p, d, q, j);
    lemma_item_named(p, d, q, i2);
    assert(had.range().addr() == f.inbox_at() && had@ == bytes && had.range().len() == f.n);
    let names = (p.names.names(), p.names.start(), p.names.next());
    lemma_part_high(names, from.range()@, from@);
    lemma_part_high(names, had.range()@, had@);
    lemma_slot_low(p, d, (q, j));
    assert(sv.range.addrs().disjoint(from.range().addrs()) && sv.range.addrs().disjoint(
        had.range().addrs(),
    ));
    lemma_fill_unit(p.host.0, u, (f, w.unit as int), (from.range(), from@), sv);
    assert(f.right()) by {
        reveal(fill_alone);
        reveal(FillAt::right);
        assert(byte_range(f.slot_at(), f.n as nat) == sv.range.addrs() && byte_range(
            f.inbox_at(),
            f.n as nat,
        ) == had.range().addrs());
    }
    lemma_fill_left(p.host.0, u, f, from.range(), from@, sv);
    assert forall|b: int| 0 <= b < bytes.len() implies sv.bytes[b] == bytes[b] by {
        let a = f.inbox_at().offset + b - from.range().base();
        assert(byte_range(f.inbox_at(), f.n as nat).contains(addr_plus(f.inbox_at(), b)));
        lemma_one_content(names, (from.range()@, from@, a), (had.range()@, had@, b));
    }
    assert(sv.bytes =~= bytes);
}

/// **An upload sends the part of the block that its fill left in its slot** (`lemma_slot_has`).
/// Upload `qi.1` of listed record `qi.0`, whose copy is `c`, is that of copy `ch` of the plan, a
/// part's or a table run's, and `part.1` of `part.2` is one of the parts `part.0` that the record's
/// host units were given. The slot's bytes are that part. If entry `at` staged them at the copy's
/// place on the steps' queue, it sends them as one whole patch to every region that holds that
/// place (`sent`); `pt` is the patch to the place itself.
pub(in crate::execution_state) proof fn lemma_upload_sent<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
    ch: StagedCopy,
    part: (Seq<InboxPart>, InboxPart, Seq<u8>),
    at: (DeviceId, int),
) -> (pt: Patch)
    requires
        path_holds(p, p.opened.1.raw.den(), r) && upload_of(p.lists, qi, c),
        fill_alone(
            FillAt {
                d: p.opened.1.raw,
                at: (r.invocations[qi.0].plan as int, ch.fill as int),
                slot: ch.slot,
                inbox: ch.inbox,
                n: ch.len as int,
                args: r.invocations[qi.0].args,
            },
        ),
        c.1.addr() == r.invocations[qi.0].args.base[BufferId(ch.slot.0 as nat)] && c.1.len()
            == ch.len,
        part.1.buffer == ch.inbox && part.1.end - part.1.start == ch.len && part.0.contains(part.1),
        inbox_given(p.lists.0[qi.0].frame, p.lists.0[qi.0].ws, part.0, part.2),
    ensures
        part.1.start <= part.1.end <= part.2.len(),
        c.3 == part.2.subrange(part.1.start as int, part.1.end as int),
        pt == (Patch { entry: at.1, first: 0, bytes: c.3 }),
        forall|g: StagedRegion, first: int|
            {
                let s = r.logs[at.0][at.1];
                &&& g.gpu == at.0 && g.at.device == at.0 && 0 <= at.1 && s is Op
                    && !off_step_stream(s) && s->Op_staged == Some(staged_mem(c.2, c.3))
                    && c.3.len() == c.2.len()
                &&& c.2.addr() == addr_plus(g.at, first) && 0 <= first && first + c.3.len() <= g.len
            } ==> #[trigger] sent(r, g, Patch { entry: at.1, first, bytes: c.3 }),
{
    let (raw, st, x, (ys, y, block)) = (p.opened.1.raw, r.invocations[qi.0], p.lists.0[qi.0], part);
    let f = FillAt {
        d: raw,
        at: (st.plan as int, ch.fill as int),
        slot: ch.slot,
        inbox: ch.inbox,
        n: ch.len as int,
        args: st.args,
    };
    assert(part_taken(x.frame, x.ws, y, block)) by {
        reveal(inbox_given);
        assert(ys[ys.index_of(y)] == y);
    }
    assert(y.start <= y.end <= block.len()) by {
        reveal(part_taken);
        reveal(part_item);
    }
    lemma_slot_has(p, raw.den(), r, qi, c, f, (y, block));
    let s = r.logs[at.0][at.1];
    assert forall|g: StagedRegion, first: int|
        {
            &&& g.gpu == at.0 && g.at.device == at.0 && 0 <= at.1 && s is Op && !off_step_stream(s)
                && s->Op_staged == Some(staged_mem(c.2, c.3)) && c.3.len() == c.2.len()
            &&& c.2.addr() == addr_plus(g.at, first) && 0 <= first && first + c.3.len() <= g.len
        } implies #[trigger] sent(r, g, Patch { entry: at.1, first, bytes: c.3 }) by {
        let (held, pt) = (s->Op_staged->Some_0, Patch { entry: at.1, first, bytes: c.3 });
        let a = addr_plus(g.at, first);
        assert forall|k: int| 0 <= k < g.len implies (#[trigger] held.bytes.contains_key(
            addr_plus(g.at, k),
        ) <==> covers(pt, k)) by {
            assert(held.bytes.contains_key(addr_plus(g.at, k)) == c.2.addrs().contains(
                addr_plus(g.at, k),
            ));
        }
        assert forall|k: int| 0 <= k < c.3.len() implies #[trigger] held.bytes.contains_key(
            addr_plus(a, k),
        ) && held.bytes[addr_plus(a, k)] == c.3[k] by {
            assert(c.2.addrs().contains(addr_plus(a, k)));
        }
        assert(read_bytes(held, a, c.3.len())->0 =~= c.3);
        lemma_sent(r, g, pt);
    }
    Patch { entry: at.1, first: 0, bytes: c.3 }
}

/// The unit of a placed host item is a unit of the plan, whose one event asks nothing before it.
proof fn lemma_fill_contract<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
)
    requires
        path_holds(p, d, r),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].placed.len() && qi.1
            < p.lists.0[qi.0].ws.len(),
        p.lists.0[qi.0].ws[qi.1].work is Host,
    ensures
        ({
            let (w, q) = (p.lists.0[qi.0].ws[qi.1], r.invocations[qi.0].plan);
            let c = contract_of(d, q, w.unit as int);
            &&& p.opened.1.raw.den() == d && input_bounds_ok(p.opened.1.raw) && args_ok(
                d,
                q,
                r.invocations[qi.0].args,
            )
            &&& 0 <= w.unit < d.plans[q as int].units.len() && p.host.0.contract(
                p.host.1[w.work->Host_unit as int],
            ) == c
            &&& c.events[0].int_pre.len() == 0
        }),
{
    let (l, q) = (p.lists, qi.0);
    let (w, plan, raw) = (l.0[q].ws[qi.1], r.invocations[q].plan, p.opened.1.raw);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_item_built(p, d, r, qi);
    let sv = lemma_unit_did(p, d, q, qi.1);
    let dev = lemma_host_row(p, d, r, qi);
    lemma_raw_plans(p, d);
    lemma_opened_host_free(p.opened.0, p.opened.1, p.host.0);
    assert(raw.plans@.len() == d.plans.len()) by {
        reveal(DeploymentData::den);
    }
    assert(host_units_free(raw, plan as int));
    lemma_host_event_free(raw, plan as int, w.unit as int, 0, dev);
}

/// A placed host item runs its plan's unit on one host, `dev`: one event with one launch, as its
/// kernel says of every unit.
proof fn lemma_host_row<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
) -> (dev: DeviceId)
    requires
        path_holds(p, d, r),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].placed.len() && qi.1
            < p.lists.0[qi.0].ws.len(),
        p.lists.0[qi.0].ws[qi.1].work is Host,
    ensures
        ({
            let (w, q) = (p.lists.0[qi.0].ws[qi.1], r.invocations[qi.0].plan);
            let c = contract_of(d, q, w.unit as int);
            &&& on_host(d, q, w.unit as int, dev) && 0 <= w.unit < d.plans[q as int].units.len()
                && c.events.len() == 1
            &&& p.host.0.contract(p.host.1[w.work->Host_unit as int]) == c
        }),
{
    let (w, st) = (p.lists.0[qi.0].ws[qi.1], r.invocations[qi.0]);
    lemma_path(p, d, r);
    let dev = lemma_host_part(p, d, r, qi);
    lemma_host_one(p, d, qi);
    let c = contract_of(d, st.plan, w.unit as int);
    assert(c.events[0].launches[0].device == dev);
    reveal(on_host);
    dev
}

/// The kernel's contract for a placed host item has one event with one launch.
proof fn lemma_host_one<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    qi: (int, int),
)
    requires
        path_state(p, d),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].placed.len() && qi.1
            < p.lists.0[qi.0].ws.len(),
        p.lists.0[qi.0].ws[qi.1].work is Host,
    ensures
        ({
            let c = p.host.0.contract(p.host.1[p.lists.0[qi.0].ws[qi.1].work->Host_unit as int]);
            c.events.len() == 1 && c.events[0].launches.len() == 1
        }),
{
    let (x, w) = (p.lists.0[qi.0], p.lists.0[qi.0].ws[qi.1]);
    let sv = lemma_unit_did(p, d, qi.0, qi.1);
    let u = p.host.1[w.work->Host_unit as int];
    p.host.0.lemma_sent(
        u,
        frame_args(x.frame),
        w.work->Host_from.range(),
        w.work->Host_dst,
        arbitrary(),
    );
}

/// The unit of a listed host item is one of the plan's, with the kernel's contract, and has a
/// launch on `dev`, a host.
proof fn lemma_host_part<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
) -> (dev: DeviceId)
    requires
        path_holds(p, d, r),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].ws.len(),
        p.lists.0[qi.0].ws[qi.1].work is Host,
    ensures
        ({
            let (w, q) = (p.lists.0[qi.0].ws[qi.1], r.invocations[qi.0].plan);
            let c = contract_of(d, q, w.unit as int);
            &&& is_host(d.devices, dev) && 0 <= w.unit < d.plans[q as int].units.len() && w.local
                < c.events.len()
            &&& p.host.0.contract(p.host.1[w.work->Host_unit as int]) == c && launched_on(
                c.events[w.local as int],
                dev,
            )
        }),
{
    let (s, q) = (p.sides, qi.0);
    let w = p.lists.0[q].ws[qi.1];
    lemma_item_built(p, d, r, qi);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_listed_item(p.host, s, p.lists, d, q, qi.1);
    lemma_item_parts(s, q as nat, w);
    let dev = owner_id(s, w.owner);
    reveal(built_item);
    assert(parts(d, r, occurrence(q as nat, w)).contains(dev));
    dev
}

/// A part of a name lies at the first name or above, and has as many bytes as its range.
proof fn lemma_part_high(l: (Seq<(DevRange, Seq<u8>)>, int, int), r: MemRange, b: Seq<u8>)
    requires
        names_ok(l.0, l.1, l.2),
        gave(l.0, r, b),
    ensures
        l.1 <= r.base() && b.len() == r.len,
{
    reveal(gave);
    reveal(names_ok);
    let n = choose|n: int| 0 <= n < l.0.len() && part_of(#[trigger] l.0[n], r, b);
    assert(l.0[n].1.len() == l.0[n].0.len());
}

/// The slot that a placed host unit fills lies below the first name.
proof fn lemma_slot_low<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    qi: (int, int),
)
    requires
        path_state(p, d),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].placed.len() && qi.1
            < p.lists.0[qi.0].ws.len(),
        p.lists.0[qi.0].ws[qi.1].work is Host,
    ensures
        forall|a: Addr| #[trigger]
            p.lists.0[qi.0].ws[qi.1].work->Host_dst.addrs().contains(a) ==> a.offset
                < p.names.start(),
{
    let (raw, made, dst) = (
        p.opened.1.raw,
        p.homes.at_open(),
        p.lists.0[qi.0].ws[qi.1].work->Host_dst,
    );
    lemma_state(p, d);
    lemma_units_named(p, d);
    p.homes.lemma_follows(p.names);
    p.homes.lemma_log(raw);
    lemma_item_uses(p.lists.0, qi);
    let h = lemma_slot_home(raw, p.lists.0, made, dst.addrs(), qi);
    assert(made[h].first + made[h].size <= p.homes.first_name() - 1) by {
        reveal(allocation_ranges_below);
    }
    assert forall|a: Addr| #[trigger] dst.addrs().contains(a) implies a.offset
        < p.names.start() by {
        assert(allocation_bytes(made[h]).contains(a));
    }
}

/// Entry `at`, whose copy is `c`, was logged by the submission: it is upload `qi.1` of record
/// `qi.0`, which the call put on the list.
// verus-lint: allow(bytes): the copy's code and the slot's bytes, as the log and the record keep them
pub(in crate::execution_state) open spec fn entry_sent<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
) -> bool {
    let (p, r) = (t.new.path.view(), t.w2.r);
    let w = p.lists.0[qi.0].ws[qi.1];
    let e = EventRef { step: qi.0 as nat, unit: w.unit as nat, local: w.local as nat };
    &&& r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len() && copy_entry(
        r.logs[at.0][at.1],
        c.0,
        c.1,
        c.2,
        c.3,
    )
    &&& upload_of(p.lists, qi, c) && t.old.path.view().lists.2.len() <= qi.0 < p.lists.2.len()
    &&& r.logs[at.0][at.1]->Op_at == e && owner_id(p.sides, w.owner) == at.0
    &&& !unit_host_built(t.w2.d, r.invocations[qi.0].plan, w.unit as int)
}

/// The update plans are as they were read at open.
pub(super) proof fn lemma_update_plan<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    x: int,
)
    requires
        path_state(p, d),
        0 <= ti < p.tables.len() && 0 <= x < p.update@[ti].len(),
    ensures
        update_opened(p.opened.1.raw, p.update@[ti][x], p.tables[ti].shape.0, p.tables[ti].shape.1),
{
    lemma_state_table(p, d, ti);
    reveal(table_opened);
    reveal(updates_opened);
}

/// Some host unit of record `x` was given the run's bytes at the inbox of copy `c`.
#[verifier::opaque]
pub(super) open spec fn inbox_has(
    x: InvocationSubmission<'static>,
    c: StagedCopy,
    run: TableRun,
) -> bool {
    exists|y: InboxPart|
        y.buffer == c.inbox && y.start == 0 && y.end == run.spec_bytes().len()
            && #[trigger] part_taken(x.frame, x.ws, y, run.spec_bytes())
}

/// **Listed record `up.0.0` is of update plan `on.0` and sends `on.1`**, and `up` is one of its
/// uploads. `words`: the table's after the update.
// verus-lint: allow(bytes): the copy's code and the slot's bytes, as the log and the record keep them
pub(super) open spec fn run_on_list<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    up: ((int, int), (Seq<u8>, DevRange, DevRange, Seq<u8>)),
    on: (int, TableRun),
    words: Seq<u32>,
) -> bool {
    let ((qi, c), (x, run)) = (up, on);
    let (rec, u, size) = (p.lists.0[qi.0], p.update@[ti][x], p.tables[ti].shape);
    &&& path_holds(p, d, r) && upload_of(p.lists, qi, c) && c.1.len() == c.2.len() && c.3.len()
        == c.1.len()
    &&& 0 <= ti < p.tables.len() && 0 <= x < p.update@[ti].len() && r.invocations[qi.0].plan
        == u.plan && run.spec_row_count() == u.rows
    &&& 0 <= run.spec_first_row() && run.spec_first_row() + run.spec_row_count() <= size.0
        && run.spec_bytes().len() == 4 * (size.1 * run.spec_row_count())
    &&& run_right(run, size.1, words) && words_below(words, p.tables[ti].page_count)
    &&& frame_args(rec.frame).ints == ints_den(run_ints(u, size.1, run.spec_first_row()))
    &&& forall|n: int| 0 <= n < u.copies@.len() ==> inbox_has(rec, #[trigger] u.copies@[n], run)
}

/// **An upload of a listed update record is that of one copy `out.0` of the plan**
/// (`uploads_listed`): its launch copies from the copy's slot to the run's place in the table there
/// (`lemma_run_call`), its fill is the plan's (`fill_alone`), and the copy's inbox was given the
/// run's bytes as part `out.1`. So `lemma_upload_sent` gives what the upload sends.
pub(super) proof fn lemma_run_placed<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    up: ((int, int), (Seq<u8>, DevRange, DevRange, Seq<u8>)),
    on: (int, TableRun),
    words: Seq<u32>,
) -> (out: (int, InboxPart))
    requires
        run_on_list(ti, p, d, r, up, on, words),
    ensures
        ({
            let ((qi, c), (x, run), n) = (up, on, out.0);
            let (w, u, args, width) = (
                p.lists.0[qi.0].ws[qi.1],
                p.update@[ti][x],
                r.invocations[qi.0].args,
                p.tables[ti].shape.1,
            );
            let (copy, rec) = (u.copies@[n], p.lists.0[qi.0]);
            let table = BufferId(copy.dst.0 as nat);
            &&& 0 <= n < u.copies@.len() && w.unit == copy.upload && w.local == 0 && args
                == frame_args(rec.frame)
            &&& c.1.addr() == args.base[BufferId(copy.slot.0 as nat)] && c.1.len() == copy.len
                && copy.len == 4 * (width * u.rows)
            &&& args.base.contains_key(table) && c.2.addr() == addr_plus(
                args.base[table],
                4 * (width * run.spec_first_row()),
            ) && params_are(run_ints(u, width, run.spec_first_row()), args)
            &&& fill_alone(
                FillAt {
                    d: p.opened.1.raw,
                    at: (u.plan as int, copy.fill as int),
                    slot: copy.slot,
                    inbox: copy.inbox,
                    n: copy.len as int,
                    args,
                },
            )
            &&& out.1.buffer == copy.inbox && out.1.start == 0 && out.1.end
                == run.spec_bytes().len() && inbox_given(
                rec.frame,
                rec.ws,
                seq![out.1],
                run.spec_bytes(),
            )
        }),
{
    let ((qi, c), (x, run), raw) = (up, on, p.opened.1.raw);
    let (size, u, st) = (p.tables[ti].shape, p.update@[ti][x], r.invocations[qi.0]);
    let (w, plan, rec) = (p.lists.0[qi.0].ws[qi.1], u.plan as int, p.lists.0[qi.0]);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_update_plan(ti, p, d, x);
    lemma_raw_plans(p, d);
    let dev = lemma_upload_unit(p, d, r, up);
    let n = lemma_copy_of(raw, u, size, w.unit as int);
    let copy = u.copies@[n];
    let words = size.1 * u.rows;
    lemma_const_bytes(raw, plan as nat, st.args, copy.slot.0, 4 * words);
    lemma_const_bytes(raw, plan as nat, st.args, copy.dst.0, 4 * (size.1 * size.0));
    lemma_run_call::<B>(raw, u, size, run.spec_first_row(), (n, dev), (st.args, c.1, c.2));
    lemma_updates_kept(p, d, ti);
    lemma_copy_keeps(raw, p.update@[ti], size, p.tables[ti].page_count, x, n);
    assert(run_filled(raw, plan, copy, words)) by {
        reveal(copy_keeps);
    }
    assert(run_copy(raw, plan, copy, u.first, 4 * words, 4 * (size.1 * size.0)) && plan
        < raw.plans@.len()) by {
        reveal(update_opened);
    }
    reveal(fill_alone);
    reveal(run_filled);
    reveal(run_copy);
    reveal(staged_copy);
    reveal(inbox_has);
    reveal(params_are);
    assert(inbox_has(rec, copy, run));
    let y = choose|y: InboxPart|
        y.buffer == copy.inbox && y.start == 0 && y.end == run.spec_bytes().len()
            && #[trigger] part_taken(rec.frame, rec.ws, y, run.spec_bytes());
    assert(inbox_given(rec.frame, rec.ws, seq![y], run.spec_bytes())) by {
        reveal(inbox_given);
    }
    (n, y)
}

/// The plans as the path keeps them are the deployment's.
pub(super) proof fn lemma_raw_plans<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        p.opened.1.raw.den() == d && input_bounds_ok(p.opened.1.raw),
{
    lemma_state(p, d);
    reveal(opened_ok);
}

/// The copy whose upload unit `unit` of an update plan is, if that copies from another device; and
/// what the plan says of the copy.
proof fn lemma_copy_of(raw: DeploymentData, u: UpdatePlan, size: (int, int), unit: int) -> (n: int)
    requires
        update_opened(raw, u, size.0, size.1),
        0 <= unit < raw.plans@[u.plan as int].units@.len() && from_peer(
            contract_at(raw, u.plan as int, unit),
        ),
    ensures
        0 <= n < u.copies@.len() && u.copies@[n].upload == unit && contract_at(
            raw,
            u.plan as int,
            unit,
        ).events@.len() == 1,
        const_len(
            raw.plans@[u.plan as int].frame,
            u.copies@[n].slot.0 as int,
            4 * (size.1 * u.rows),
        ),
        const_len(
            raw.plans@[u.plan as int].frame,
            u.copies@[n].dst.0 as int,
            4 * (size.1 * size.0),
        ),
{
    reveal(update_opened);
    reveal(uploads_listed);
    let n = choose|n: int| 0 <= n < u.copies@.len() && (#[trigger] u.copies@[n]).upload == unit;
    assert(run_copy(
        raw,
        u.plan as int,
        u.copies@[n],
        u.first,
        4 * (size.1 * u.rows),
        4 * (size.1 * size.0),
    ));
    reveal(run_copy);
    reveal(staged_copy);
    reveal(moves);
    n
}

/// The unit of an upload's item copies from another device, and `dev` runs its one launch: what the
/// call names is what the plan's launch says.
proof fn lemma_upload_unit<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    up: ((int, int), (Seq<u8>, DevRange, DevRange, Seq<u8>)),
) -> (dev: DeviceId)
    requires
        path_holds(p, d, r) && upload_of(p.lists, up.0, up.1),
        p.opened.1.raw.den() == d && input_bounds_ok(p.opened.1.raw),
    ensures
        ({
            let (w, st, raw) = (
                p.lists.0[up.0.0].ws[up.0.1],
                r.invocations[up.0.0],
                p.opened.1.raw,
            );
            let kd = contract_at(raw, st.plan as int, w.unit as int);
            &&& st.plan < raw.plans@.len() && w.unit < raw.plans@[st.plan as int].units@.len()
                && args_ok(d, st.plan, st.args)
            &&& w.local < kd.events@.len() && from_peer(kd) && st.args == frame_args(
                p.lists.0[up.0.0].frame,
            )
            &&& copy_right::<B>(
                kd.events@[w.local as int].den().launches,
                dev,
                st.args,
                up.1.1,
                up.1.2,
            )
        }),
{
    let (qi, c, l, raw) = (up.0, up.1, p.lists, p.opened.1.raw);
    let q = qi.0;
    let (w, st) = (l.0[q].ws[qi.1], r.invocations[q]);
    lemma_path(p, d, r);
    lemma_state(p, d);
    reveal(upload_of);
    lemma_item_built(p, d, r, qi);
    reveal(built_item);
    lemma_item_parts(p.sides, q as nat, w);
    let plan = st.plan as int;
    assert(raw.plans@.len() == d.plans.len()) by {
        reveal(DeploymentData::den);
    }
    assert(d.plans[plan] == raw.plans@[plan].den()) by {
        reveal(DeploymentData::den);
    }
    lemma_plan_den(raw.plans@[plan]);
    lemma_bounds_unit(raw, plan, w.unit as int);
    lemma_unit_contract(raw, plan, w.unit as int);
    let kd = contract_at(raw, plan, w.unit as int);
    lemma_contract_den(kd);
    let e = kd.events@[w.local as int];
    lemma_event_den(e);
    assert(from_peer(kd)) by {
        reveal(is_upload);
        lemma_launch_den(e.launches@[0]);
        reveal(from_peer);
        assert(e.launches@[0].peer is Some);
    }
    owner_id(p.sides, w.owner)
}

} // verus!
