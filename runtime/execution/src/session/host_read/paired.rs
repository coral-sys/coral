//! **The read-back named by a listed host read copies the block that this read needs**
//! (`lemma_listed_reads_copied_block`), which `host_read.rs` requires of each listed read
//! (`reads_copied_block`).
//!
//! Verified startup paired the plan's one read with one event of the plan's list (`reads_paired`):
//! a copy to the read's host, into the buffer that it reads. The list names its read-back by
//! the record's item, not by the plan's event. The two are the same: the record has an item for the
//! paired event (`covers_parts`), which is a `Read` (`item_copies`, `built_item`), and a record has
//! as many `Read` items as its plan has host reads, which is at most one.
use super::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::control::built::exits_listed,
    crate::session::control::planned::{item_copies, kept_by_kind, lemma_some_run, record_planned},
    crate::session::opened_ok::{lemma_kept_readbacks, opened_ok, plan_ok, OpenCtx},
    coral_runtime_runner::host_units::PlanRead,
    coral_runtime_runner::runner::plan_meet::readbacks::lemma_read_paired,
    coral_runtime_runner::runner::plan_meet::reads::{lemma_read_alone, reads_have_own_hosts},
    coral_runtime_runner::runner::plan_meet::{
        events_in, host_only, lemma_host_only_first, lemma_read_of, lemma_read_of_at, read_of,
        writes_read,
    },
    coral_runtime_runner::runner::record::between::{lemma_listed_step, listed_events},
    coral_runtime_runner::runner::record::listed::owners::lemma_listed_number,
    coral_runtime_runner::runner::record::logged_all::{covers_parts, has_item_on_device},
    coral_runtime_runner::runner::record::{occurrence, owner_in, EventWork},
};

verus! {

/// The first `n` items hold at least one `Read` if item `i` of them is one, and at least two if
/// item `j` is another.
proof fn lemma_reads_counted(ws: Seq<EventWork>, n: int, i: int, j: int)
    requires
        0 <= i <= j < n <= ws.len(),
        ws[i].work is Read && ws[j].work is Read,
    ensures
        listed_events(ws, true, n).len() >= if i == j {
            1int
        } else {
            2int
        },
    decreases n,
{
    lemma_listed_step(ws, n - 1);
    if j < n - 1 {
        lemma_reads_counted(ws, n - 1, i, j);
    } else if i < j {
        lemma_reads_counted(ws, n - 1, i, i);
    }
}

/// Event `at` of plan `q` is one copy from a GPU to a host, and it writes only host buffers.
#[verifier::opaque]
pub open spec fn copies_home(d: Deployment, q: nat, at: (int, int)) -> bool {
    let e = contract_of(d, q, at.0).events[at.1];
    &&& e.launches.len() == 1 && !is_host(d.devices, e.launches[0].device) && peer_is_host(
        d,
        e.launches[0],
    )
    &&& forall|w: int, b: BufferId|
        0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b) ==> is_host(
            d.devices,
            buffer_device(d.plans[q as int].frame, b),
        )
}

/// A unit that verified startup listed as a read of an exit fact has one event with one launch, on
/// its host `h`, and the launch names no peer.
proof fn lemma_exit_launch(dd: DeploymentData, q: (int, Seq<PlanRead>), u: int, h: u64)
    requires
        input_bounds_ok(dd),
        0 <= q.0 < dd.plans@.len(),
        reads_have_own_hosts(dd, q.0, q.1),
        exits_listed(dd.den(), q.0 as nat, q.1),
        read_of(q.1, u),
        0 <= u < dd.plans@[q.0].units@.len(),
        host_only(dd, event_at(dd, q.0, u, 0), h),
    ensures
        events_in(dd, q.0, u) == 1,
        is_host(dd.den().devices, DeviceId(h as nat)),
        ({
            let e = contract_of(dd.den(), q.0 as nat, u).events[0];
            e.launches.len() == 1 && e.launches[0].device == DeviceId(h as nat)
                && e.launches[0].peer is None
        }),
{
    let (p, xs) = q;
    let d = dd.den();
    lemma_plan_den(dd.plans@[p]);
    lemma_unit_data(dd, p, u);
    lemma_contract_den(dd.contracts@[dd.plans@[p].units@[u].contract.0 as int]);
    let ec = event_at(dd, p, u, 0);
    let _h = lemma_read_alone(dd, p, xs, u);
    lemma_host_only_first(dd, ec, h);
    lemma_event_den(ec);
    lemma_launch_den(ec.launches@[0]);
    let e = contract_of(d, p as nat, u).events[0];
    let host = DeviceId(h as nat);
    assert(d.devices[h as int] == dd.devices@[h as int].den());
    let y = lemma_read_of_at(xs, u);
    assert(unit_reads_copied_block(d, p as nat, u, host)) by {
        assert(e.launches[0].device == host);
        assert(launched_on(contract_of(d, p as nat, xs[y].0 as int).events[0], host));
        reveal(exits_listed);
    }
    reveal(unit_reads_copied_block);
    reveal(host_read_unit);
}

/// An event with one launch, on `host`, that names no peer touches only buffers of that host
/// (`events_touch_own_devices`).
proof fn lemma_touches_home(d: Deployment, q: int, u: int, host: DeviceId)
    requires
        events_touch_own_devices(d),
        0 <= q < d.plans.len(),
        plan_event(d, q as nat, u, 0),
        ({
            let e = contract_of(d, q as nat, u).events[0];
            e.launches.len() == 1 && e.launches[0].device == host && e.launches[0].peer is None
        }),
    ensures
        touches_only(d, q as nat, u, host),
{
    let e = contract_of(d, q as nat, u).events[0];
    let f = d.plans[q].frame;
    assert(event_on_devices(f, e));
    reveal(touches_only);
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies buffer_device(f, b)
        == host by {
        assert(may_touch(e, buffer_device(f, b)));
    }
}

/// The first event of unit `u` touches only buffers of `host`.
#[verifier::opaque]
spec fn touches_only(d: Deployment, q: nat, u: int, host: DeviceId) -> bool {
    forall|b: BufferId| #[trigger]
        event_touches(contract_of(d, q, u).events[0], b) ==> buffer_device(
            d.plans[q as int].frame,
            b,
        ) == host
}

/// A copy that writes what the first event of unit `u` reads (`writes_read`) is its unit's only
/// event, and writes one block of one buffer, which the read's event touches. `at` is the copy.
proof fn lemma_copy_buffer(dd: DeploymentData, p: int, at: (int, int), u: int)
    requires
        copies_ok(dd),
        input_bounds_ok(dd),
        0 <= p < dd.plans@.len(),
        0 <= u < dd.plans@[p].units@.len(),
        0 <= at.0 < dd.plans@[p].units@.len(),
        events_in(dd, p, u) == 1,
        0 <= at.1 < events_in(dd, p, at.0),
        event_at(dd, p, at.0, at.1).launches@.len() > 0,
        event_at(dd, p, at.0, at.1).launches@[0].peer is Some,
        writes_read(event_at(dd, p, at.0, at.1), event_at(dd, p, u, 0)),
    ensures
        ({
            let ws = contract_of(dd.den(), p as nat, at.0).events[at.1].writes;
            &&& ws.len() == 1 && ws[0].write_units.len() == 1
            &&& event_touches(
                contract_of(dd.den(), p as nat, u).events[0],
                ws[0].write_units[0].buffer,
            )
        }),
{
    lemma_plan_den(dd.plans@[p]);
    lemma_unit_data(dd, p, u);
    lemma_unit_data(dd, p, at.0);
    let (c, c1) = (
        dd.plans@[p].units@[u].contract.0 as int,
        dd.plans@[p].units@[at.0].contract.0 as int,
    );
    lemma_contract_den(dd.contracts@[c]);
    lemma_contract_den(dd.contracts@[c1]);
    let (ea, ec) = (event_at(dd, p, at.0, at.1), event_at(dd, p, u, 0));
    lemma_event_den(ec);
    lemma_peer_one_event(dd, c1, at.1, 0);
    lemma_peer_one_write(dd, p, at.0);
    let e = contract_of(dd.den(), p as nat, u).events[0];
    let ((i, n), (i2, n2)) = lemma_writes_read_at(ea, ec);
    assert(i == 0 && n == 0);
    let b = BufferId(ec.reads@[i2].cells@[n2].buffer.0 as nat);
    assert(e.reads[i2] == ec.reads@[i2].den());
    assert(e.reads[i2].cells[n2] == ec.reads@[i2].cells@[n2].den() && n2 < e.reads[i2].cells.len())
        by {
        reveal(ViewData::den);
    }
    assert(view_touches(e.reads[i2], b));
}

/// The event that the plan's third case for a host read (`read_case`) joins to it is such a copy:
/// the buffer that it writes is one that the read reads, and the read touches only memory of its
/// own host. The event is not itself in a unit that reads an exit fact. `q` is the plan with its
/// reads of exit facts, `at` the event, `u` the read's unit and `h` its host.
proof fn lemma_paired_event(
    dd: DeploymentData,
    q: (int, Seq<PlanRead>),
    at: (int, int),
    u: int,
    h: u64,
)
    requires
        copies_ok(dd),
        input_bounds_ok(dd),
        0 <= q.0 < dd.plans@.len(),
        reads_have_own_hosts(dd, q.0, q.1),
        exits_listed(dd.den(), q.0 as nat, q.1),
        read_of(q.1, u),
        0 <= u < dd.plans@[q.0].units@.len(),
        0 <= at.0 < dd.plans@[q.0].units@.len(),
        0 <= at.1 < events_in(dd, q.0, at.0),
        read_case(dd, q.0, q.1, at, (u, 0), h),
        touches_only(dd.den(), q.0 as nat, u, DeviceId(h as nat)),
    ensures
        plan_event(dd.den(), q.0 as nat, at.0, at.1),
        copies_home(dd.den(), q.0 as nat, at),
        !read_of(q.1, at.0),
{
    let (p, xs) = q;
    let d = dd.den();
    lemma_plan_den(dd.plans@[p]);
    lemma_unit_data(dd, p, u);
    lemma_unit_data(dd, p, at.0);
    lemma_contract_den(dd.contracts@[dd.plans@[p].units@[at.0].contract.0 as int]);
    let ea = event_at(dd, p, at.0, at.1);
    lemma_exit_launch(dd, q, u, h);
    lemma_event_den(ea);
    lemma_launch_den(ea.launches@[0]);
    let e1 = contract_of(d, p as nat, at.0).events[at.1];
    assert(e1 == ea.den());
    let host = DeviceId(h as nat);
    let g = ea.launches@[0].device;
    assert(!is_host(d.devices, DeviceId(g as nat))) by {
        if g < dd.devices@.len() {
            assert(d.devices[g as int] == dd.devices@[g as int].den());
        }
    }
    lemma_copy_buffer(dd, p, at, u);
    let b = e1.writes[0].write_units[0].buffer;
    assert(buffer_device(d.plans[p].frame, b) == host) by {
        reveal(touches_only);
    }
    reveal(copies_home);
    if read_of(xs, at.0) {
        let z = lemma_read_of_at(xs, at.0);
        assert(e1.launches[0].device == DeviceId(g as nat));
        assert(launched_on(
            contract_of(d, p as nat, xs[z].0 as int).events[at.1],
            DeviceId(g as nat),
        ));
        reveal(exits_listed);
    }
}

/// Item `i` of a record that follows its plan is a `Read` if its event copies from a GPU to a host,
/// and a `Keep` if the plan is one that copies. `rec` is the record's number, what was submitted
/// and its work list.
pub(crate) proof fn lemma_item_reads<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    rec: (nat, SubmittedInvocation, Seq<EventWork>),
    i: int,
)
    requires
        record_planned(d, s, host, o, rec.0, rec.1, rec.2),
        0 <= i < rec.2.len(),
        copies_home(d, rec.1.plan, (rec.2[i].unit as int, rec.2[i].local as int)),
    ensures
        if o.spec_plans()[rec.1.plan as int].spec_plan_invocation_kind() is Copies {
            rec.2[i].work is Keep
        } else {
            rec.2[i].work is Read
        },
{
    let (k, x, ws) = rec;
    let r = lemma_some_run(k, x);
    assert(built::<B, K>(d, r, s, host, k, ws) && item_copies(d, x.plan, ws[i]) && kept_by_kind(
        o,
        x.plan,
        ws[i],
    )) by {
        reveal(record_planned);
    }
    assert(built_item::<B, K>(d, r, s, host, k, ws, i)) by {
        reveal(built);
    }
    lemma_item_parts(s, k, ws[i]);
    let at = occurrence(k, ws[i]);
    assert(event_of(d, r, at) == contract_of(
        d,
        x.plan,
        ws[i].unit as int,
    ).events[ws[i].local as int]);
    reveal(copies_home);
    assert(!is_upload(d, r, at)) by {
        reveal(is_upload);
    }
    reveal(built_item);
    reveal(item_copies);
    reveal(kept_by_kind);
}

/// The record has an item for event `at` of its plan, a copy from a GPU to a host, and the item is
/// a `Read`.
proof fn lemma_paired_item<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    rec: (nat, SubmittedInvocation, Seq<EventWork>),
    at: (int, int),
) -> (i: int)
    requires
        record_planned(d, s, host, o, rec.0, rec.1, rec.2),
        plan_event(d, rec.1.plan, at.0, at.1),
        !read_of(exits_of(o)(rec.1.plan as int), at.0),
        copies_home(d, rec.1.plan, at),
        !(o.spec_plans()[rec.1.plan as int].spec_plan_invocation_kind() is Copies),
    ensures
        0 <= i < rec.2.len(),
        rec.2[i].unit == at.0 && rec.2[i].local == at.1,
        rec.2[i].work is Read,
{
    let ws = rec.2;
    let e = contract_of(d, rec.1.plan, at.0).events[at.1];
    let dev = e.launches[0].device;
    assert(has_item_on_device(s, ws, at.0, at.1, dev)) by {
        assert(launched_on(e, dev)) by {
            reveal(copies_home);
        }
        reveal(record_planned);
        reveal(covers_parts);
    }
    reveal(has_item_on_device);
    let i = choose|i: int|
        0 <= i < ws.len() && (#[trigger] ws[i]).unit == at.0 && ws[i].local == at.1 && owner_in(
            s,
            ws[i].owner,
        ) && owner_id(s, ws[i].owner) == dev;
    lemma_item_reads(d, s, host, o, rec, i);
    i
}

/// `reads_copied_block`, from the host that shows it.
proof fn lemma_brings(dd: DeploymentData, p: (int, Seq<PlanRead>), at: (int, (int, int)), h: u64)
    requires
        read_case(dd, p.0, p.1, at.1, (at.0, 0), h),
    ensures
        reads_copied_block(dd, p, at),
{
    reveal(reads_copied_block);
}

/// **The one `Read` item of a record is the read-back that its plan's one host read waits for**:
/// item `ni.1` of record `ni.0`. It copies from a GPU to a host (`copies_home`) what the read reads
/// (`read_case`), and no other event of the plan does. `c` is what the plans were opened over. A
/// premise is that the record has as many `Read` items as its plan has host reads, which the path
/// maintains. The read need not be listed yet.
pub(crate) proof fn lemma_read_item_paired<'a, B: Backend, K: HostKernel<B>>(
    c: OpenCtx,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    ni: (int, int),
)
    requires
        opened_ok::<B, K>(o, c, host.0),
        copies_ok(c.raw),
        input_bounds_ok(c.raw),
        events_touch_own_devices(c.deployment),
        listed(host, s, l, c.deployment),
        works_planned(c.deployment, s, host, o, (l.0, l.2)),
        0 <= ni.0 < l.0.len(),
        0 <= ni.1 < l.0[ni.0].ws.len(),
        l.0[ni.0].ws[ni.1].work is Read,
        l.2[ni.0].plan < c.deployment.plans.len(),
        exits_listed(c.deployment, l.2[ni.0].plan, exits_of(o)(l.2[ni.0].plan as int)),
        forall|y: int|
            0 <= y < exits_of(o)(l.2[ni.0].plan as int).len() ==> (#[trigger] exits_of(o)(
                l.2[ni.0].plan as int,
            )[y]).0 < c.deployment.plans[l.2[ni.0].plan as int].units.len(),
        ({
            let ws = l.0[ni.0].ws;
            listed_events(ws, true, ws.len() as int).len() == exits_of(o)(
                l.2[ni.0].plan as int,
            ).len()
        }),
    ensures
        ({
            let (w, p) = (l.0[ni.0].ws[ni.1], l.2[ni.0].plan as int);
            let xs = exits_of(o)(p);
            &&& xs.len() == 1 && copies_home(
                c.deployment,
                p as nat,
                (w.unit as int, w.local as int),
            )
            &&& exists|h: u64| #[trigger]
                read_case(c.raw, p, xs, (w.unit as int, w.local as int), (xs[0].0 as int, 0), h)
            &&& forall|v: int, j: int, h: u64|
                0 <= v < c.raw.plans@[p].units@.len() && 0 <= j < events_in(c.raw, p, v)
                    && #[trigger] read_case(c.raw, p, xs, (v, j), (xs[0].0 as int, 0), h) ==> v
                    == w.unit && j == w.local
        }),
{
    let (d, dd, (n, i)) = (c.deployment, c.raw, ni);
    let p = l.2[n].plan as int;
    let xs = exits_of(o)(p);
    let ws = l.0[n].ws;
    lemma_listed_number(host, s, l, d);
    assert(dd.den() == d && o.spec_plans().len() == dd.plans@.len()) by {
        reveal(opened_ok);
    }
    assert(dd.den().plans.len() == dd.plans@.len());
    let pe = o.spec_plans()[p].spec_events();
    assert(xs == o.spec_plans()[p].spec_plan_host_reads());
    assert(reads_have_own_hosts(dd, p, xs)) by {
        reveal(opened_ok);
        assert(plan_ok::<B, K>(o.spec_plans()[p], c, host.0, o.spec_hosts(), p));
        reveal(plan_ok);
    }
    lemma_kept_readbacks::<B, K>(o, c, host.0, p);
    lemma_reads_counted(ws, ws.len() as int, i, i);
    assert(xs.len() == 1);
    lemma_read_paired(dd, p, xs, pe, 0);
    let t = pe.reads@[0].readback as int;
    let ev = pe.events@[t];
    let (at, u) = ((ev.unit as int, ev.local as int), xs[0].0 as int);
    let h = choose|h: u64| #[trigger] read_case(dd, p, xs, at, (u, 0), h);
    lemma_plan_den(dd.plans@[p]);
    assert(read_of(xs, u)) by {
        lemma_read_of(xs, u, 0);
    }
    assert(0 <= u < dd.plans@[p].units@.len());
    lemma_exit_launch(dd, (p, xs), u, h);
    lemma_unit_data(dd, p, u);
    assert(plan_event(d, p as nat, u, 0)) by {
        lemma_contract_den(dd.contracts@[dd.plans@[p].units@[u].contract.0 as int]);
    }
    lemma_touches_home(d, p, u, DeviceId(h as nat));
    lemma_paired_event(dd, (p, xs), at, u, h);
    assert(record_planned(d, s, host, o, n as nat, l.2[n], ws)) by {
        reveal(works_planned);
        let g = (l.0, l.2);
        assert(record_planned(d, s, host, o, g.0[n].k, g.1[n], g.0[n].ws));
    }
    assert(!(o.spec_plans()[p].spec_plan_invocation_kind() is Copies)) by {
        assert(kept_by_kind(o, l.2[n].plan, ws[i])) by {
            reveal(record_planned);
        }
        reveal(kept_by_kind);
    }
    let i2 = lemma_paired_item(d, s, host, o, (n as nat, l.2[n], ws), at);
    if i < i2 {
        lemma_reads_counted(ws, ws.len() as int, i, i2);
    } else if i2 < i {
        lemma_reads_counted(ws, ws.len() as int, i2, i);
    }
    assert(i == i2);
}

/// **The read-back that listed read `q` names copies the block that the read needs**
/// (`reads_copied_block`), and no other event of the plan does. `c` is what the plans were opened
/// over. Besides what the session keeps of its list, the lemma takes two facts that the path keeps
/// of the host reads: the read's unit is one that verified startup listed, and the record has as
/// many `Read` items as its plan has host reads.
pub proof fn lemma_listed_reads_copied_block<'a, B: Backend, K: HostKernel<B>>(
    c: OpenCtx,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    q: int,
)
    requires
        opened_ok::<B, K>(o, c, host.0),
        copies_ok(c.raw),
        input_bounds_ok(c.raw),
        events_touch_own_devices(c.deployment),
        listed(host, s, l, c.deployment),
        works_planned(c.deployment, s, host, o, (l.0, l.2)),
        0 <= q < l.1.len(),
        ({
            let n = l.1[q].at.step as int;
            let (xs, ws) = (exits_of(o)(l.2[n].plan as int), l.0[n].ws);
            read_of(xs, l.1[q].at.unit as int) && listed_events(ws, true, ws.len() as int).len()
                == xs.len()
        }),
    ensures
        ({
            let (x, p) = (l.1[q], l.2[l.1[q].at.step as int].plan as int);
            let (xs, rb) = (exits_of(o)(p), x.rb.0);
            &&& reads_copied_block(
                c.raw,
                (p, xs),
                (x.at.unit as int, (rb.unit as int, rb.local as int)),
            )
            &&& forall|v: int, j: int, h: u64|
                0 <= v < c.raw.plans@[p].units@.len() && 0 <= j < events_in(c.raw, p, v)
                    && #[trigger] read_case(c.raw, p, xs, (v, j), (x.at.unit as int, 0), h) ==> v
                    == rb.unit && j == rb.local
        }),
{
    let x = l.1[q];
    let n = x.at.step as int;
    assert(reads_named(s, l.0, l.1) && reads_planned(c.deployment, s, l.2, l.1)) by {
        reveal(listed);
    }
    lemma_reads_planned_at(c.deployment, s, l.2, l.1, q);
    lemma_read_planned_terms(c.deployment, s, l.2, x);
    lemma_reads_named_at(s, l.0, l.1, q);
    let (n2, i) = lemma_read_listed_terms(s, l.0, x);
    lemma_listed_number(host, s, l, c.deployment);
    assert(n2 == n);
    let (dd, p, u, h) = (c.raw, l.2[n].plan as int, x.at.unit as int, s.hosts()[x.j as int].host());
    let xs = exits_of(o)(p);
    assert(dd.den() == c.deployment && o.spec_plans().len() == dd.plans@.len()) by {
        reveal(opened_ok);
    }
    assert(dd.den().plans.len() == dd.plans@.len());
    lemma_kept_readbacks::<B, K>(o, c, host.0, p);
    let y = lemma_read_of_at(xs, u);
    assert(xs.len() == 1 && y == 0 && xs[0].0 == u);
    assert(is_host(c.deployment.devices, h)) by {
        reveal(unit_reads_copied_block);
        reveal(host_read_unit);
    }
    assert(exits_listed(c.deployment, p as nat, xs)) by {
        reveal(exits_listed);
        assert forall|m: int, j: int, dev: DeviceId|
            #![trigger xs[m], launched_on(contract_of(c.deployment, p as nat, xs[m].0 as int).events[j], dev)]
            0 <= m < xs.len() && 0 <= j < contract_of(
                c.deployment,
                p as nat,
                xs[m].0 as int,
            ).events.len() && launched_on(
                contract_of(c.deployment, p as nat, xs[m].0 as int).events[j],
                dev,
            ) implies is_host(c.deployment.devices, dev) && unit_reads_copied_block(
            c.deployment,
            p as nat,
            xs[m].0 as int,
            dev,
        ) by {
            assert(m == 0 && xs[m].0 as int == u && j == 0);
            assert(launched_on(contract_of(c.deployment, p as nat, u).events[0], dev));
            assert(dev == h);
        }
    }
    lemma_read_item_paired::<B, K>(c, s, host, o, l, (n, i));
    let (w, rb) = (l.0[n].ws[i], x.rb.0);
    lemma_item_parts(s, n as nat, w);
    assert(rb.unit == w.unit && rb.local == w.local);
    let at = (rb.unit as int, rb.local as int);
    let g = choose|g: u64| #[trigger]
        read_case(dd, p, xs, (w.unit as int, w.local as int), (xs[0].0 as int, 0), g);
    assert(read_case(dd, p, xs, at, (u, 0), g));
    lemma_brings(dd, (p, xs), (u, at), g);
    assert forall|v: int, j: int, g: u64|
        0 <= v < dd.plans@[p].units@.len() && 0 <= j < events_in(dd, p, v) && #[trigger] read_case(
            dd,
            p,
            xs,
            (v, j),
            (u, 0),
            g,
        ) implies v == rb.unit && j == rb.local by {
        assert(read_case(dd, p, xs, (v, j), (xs[0].0 as int, 0), g));
    }
}

/// Control: a record with two `Read` items has two read-backs, more than the one host read of its
/// plan, so the path's count refuses it.
proof fn lemma_two_reads_refused(ws: Seq<EventWork>, i: int, j: int)
    requires
        0 <= i < j < ws.len(),
        ws[i].work is Read && ws[j].work is Read,
    ensures
        listed_events(ws, true, ws.len() as int).len() > 1,
{
    lemma_reads_counted(ws, ws.len() as int, i, j);
}

} // verus!
