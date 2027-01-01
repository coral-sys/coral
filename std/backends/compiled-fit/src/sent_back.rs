//! **Whether some plan sends a kept slot back to a device, asked of the plans' data**
//! (`check_none_sent_back`). Such a slot is filled by the readbacks of another plan, and only
//! driver copies name it there. So there is none if host code reads each host buffer that a
//! readback fills.
//!
//! A start of a device that runs compiled programs asks it, since the story of such a device is
//! written down for copies of the step's own alone. It shuts out a page cache on the host there.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;

verus! {

/// Event `j` of unit `u` of plan `q`, as the core has it.
spec fn event_there(d: Deployment, q: nat, u: int, j: int) -> AtomicEvent {
    contract_of(d, q, u).events[j]
}

/// Host code of plan `q` names buffer `b`.
spec fn named_by_host_code(d: Deployment, q: nat, b: BufferId) -> bool {
    exists|u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && host_run(d, event_there(d, q, u, j)) && event_touches(
            event_there(d, q, u, j),
            b,
        )
}

/// If event `e` of plan `q` is a driver copy, host code names each host buffer that it writes.
spec fn copy_named(d: Deployment, q: nat, e: AtomicEvent) -> bool {
    driver_copy(d, e) ==> forall|b: BufferId| #[trigger]
        event_writes_buffer(e, b) && is_host(d.devices, buffer_device(d.plans[q as int].frame, b))
            ==> named_by_host_code(d, q, b)
}

/// `copy_named`, of each event of plan `q`.
#[verifier::opaque]
spec fn copies_named(d: Deployment, q: nat) -> bool {
    forall|u: int, j: int| #[trigger]
        plan_event(d, q, u, j) ==> copy_named(d, q, event_there(d, q, u, j))
}

/// **No plan sends a kept slot back to a device**: `none_sent_back` of the session, in the core's
/// own word, for a crate below it.
#[verifier::opaque]
pub open spec fn no_kept_source(d: Deployment) -> bool {
    forall|q: nat, b: BufferId| !#[trigger] kept_source(d, q, b)
}

/// Then no plan's buffer is a kept slot.
proof fn lemma_none_sent_back(d: Deployment)
    requires
        forall|q: nat| q < d.plans.len() ==> #[trigger] copies_named(d, q),
    ensures
        no_kept_source(d),
{
    assert forall|q: nat, b: BufferId| !#[trigger] kept_source(d, q, b) by {
        if kept_source(d, q, b) {
            reveal(kept_source);
            let s = choose|s: ReadbackBuffer| #[trigger] copies_fit(d, q, b, s);
            reveal(copies_fit);
            assert(copies_only(d, s.q, s.b, s.dev, true) && copies_named(d, s.q));
            lemma_not_a_slot(d, s.q, s.b, s.dev);
        }
    }
    reveal(no_kept_source);
}

/// A buffer that readbacks alone name is none that host code names.
proof fn lemma_not_a_slot(d: Deployment, q: nat, b: BufferId, dev: DeviceId)
    requires
        copies_only(d, q, b, dev, true) && copies_named(d, q),
    ensures
        false,
{
    reveal(copies_only);
    reveal(names_host_buffer);
    reveal(copies_named);
    let (u, j) = choose|u: int, j: int| #[trigger] names_host_buffer(d, q, u, j, b);
    assert(plan_event(d, q, u, j) && copy_named(d, q, event_there(d, q, u, j)));
    assert(event_writes_buffer(event_there(d, q, u, j), b));
    assert(named_by_host_code(d, q, b));
    let (v, i) = choose|v: int, i: int| #[trigger]
        plan_event(d, q, v, i) && host_run(d, event_there(d, q, v, i)) && event_touches(
            event_there(d, q, v, i),
            b,
        );
    assert(names_host_buffer(d, q, v, i, b));
}

/// The core's event is the one that the data has.
proof fn lemma_event_there(d: DeploymentData, q: int, u: int)
    requires
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len(),
        d.plans@[q].units@[u].contract.0 < d.contracts@.len(),
    ensures
        ({
            let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
            &&& contract_of(d.den(), q as nat, u).events.len() == k.events@.len()
            &&& forall|j: int|
                0 <= j < k.events@.len() ==> #[trigger] event_there(d.den(), q as nat, u, j)
                    == k.events@[j].den()
        }),
        d.den().plans[q].units.len() == d.plans@[q].units@.len(),
        d.den().plans[q].frame == d.plans@[q].frame.den(),
{
    reveal(DeploymentData::den);
    reveal(PlanData::den);
    reveal(ContractData::den);
}

/// `is_host`, of a device of the table.
fn on_host(d: &DeploymentData, x: u64) -> (r: bool)
    ensures
        r == is_host(d.den().devices, DeviceId(x as nat)),
{
    proof {
        reveal(DeploymentData::den);
    }
    x < d.devices.len() as u64 && matches!(d.devices[x as usize].kind, DeviceKindData::Host)
}

/// `host_run`.
fn is_host_code(d: &DeploymentData, e: &EventData) -> (r: bool)
    ensures
        r == host_run(d.den(), e.den()),
{
    proof {
        reveal(EventData::den);
        reveal(LaunchData::den);
    }
    e.launches.len() == 1 && e.launches[0].peer.is_none() && on_host(d, e.launches[0].device)
}

/// `driver_copy`.
fn is_driver_copy(d: &DeploymentData, e: &EventData) -> (r: bool)
    ensures
        r == driver_copy(d.den(), e.den()),
{
    proof {
        reveal(EventData::den);
        reveal(LaunchData::den);
    }
    if e.launches.len() != 1 || on_host(d, e.launches[0].device) {
        return false;
    }
    match e.launches[0].peer {
        Some(h) => on_host(d, h),
        None => false,
    }
}

/// Whether a cell of a view that the event reads is in buffer `b`.
fn reads_buffer(e: &EventData, b: BufferIx) -> (r: bool)
    ensures
        r ==> event_touches(e.den(), BufferId(b.0 as nat)),
{
    let mut k: usize = 0;
    while k < e.reads.len()
        invariant
            k <= e.reads@.len(),
        decreases e.reads@.len() - k,
    {
        let cs = &e.reads[k].cells;
        let mut c: usize = 0;
        while c < cs.len()
            invariant
                c <= cs@.len() && k < e.reads@.len() && *cs == e.reads@[k as int].cells,
            decreases cs@.len() - c,
        {
            if cs[c].buffer.0 == b.0 {
                proof {
                    reveal(EventData::den);
                    reveal(ViewData::den);
                    let v = e.den().reads[k as int];
                    assert(v == e.reads@[k as int].den());
                    assert(v.cells[c as int] == cs@[c as int].den());
                    assert(v.cells[c as int].buffer == BufferId(b.0 as nat));
                    assert(cells_touch(v.cells, BufferId(b.0 as nat)));
                    assert(view_touches(e.den().reads[k as int], BufferId(b.0 as nat)));
                }
                return true;
            }
            c += 1;
        }
        k += 1;
    }
    false
}

/// `named_by_host_code`.
fn check_named(d: &DeploymentData, q: usize, b: BufferIx) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> named_by_host_code(d.den(), q as nat, BufferId(b.0 as nat)),
{
    let us = &d.plans[q].units;
    let mut u: usize = 0;
    while u < us.len()
        invariant
            u <= us@.len() && q < d.plans@.len() && *us == d.plans@[q as int].units,
        decreases us@.len() - u,
    {
        let c = us[u].contract.0;
        if c < d.contracts.len() as u64 {
            let es = &d.contracts[c as usize].events;
            let mut j: usize = 0;
            while j < es.len()
                invariant
                    j <= es@.len() && u < us@.len() && q < d.plans@.len(),
                    *us == d.plans@[q as int].units && c == us@[u as int].contract.0,
                    c < d.contracts@.len() && *es == d.contracts@[c as int].events,
                decreases es@.len() - j,
            {
                if is_host_code(d, &es[j]) && reads_buffer(&es[j], b) {
                    proof {
                        lemma_event_there(*d, q as int, u as int);
                        assert(event_there(d.den(), q as nat, u as int, j as int)
                            == es@[j as int].den());
                        assert(plan_event(d.den(), q as nat, u as int, j as int));
                    }
                    return true;
                }
                j += 1;
            }
        }
        u += 1;
    }
    false
}

/// If each cell that the event writes is named, `copy_named` holds of it.
proof fn lemma_cells_named(d: DeploymentData, q: nat, e: EventData)
    requires
        forall|x: int, c: int|
            0 <= x < e.writes@.len() && 0 <= c < e.writes@[x].write_units@.len()
                ==> #[trigger] cell_named(d, q, e.writes@[x].write_units@[c]),
    ensures
        copy_named(d.den(), q, e.den()),
{
    let dd = d.den();
    assert forall|b: BufferId| #[trigger]
        event_writes_buffer(e.den(), b) && is_host(
            dd.devices,
            buffer_device(dd.plans[q as int].frame, b),
        ) implies named_by_host_code(dd, q, b) by {
        reveal(EventData::den);
        reveal(ViewData::den);
        reveal(event_writes_buffer);
        let x = choose|x: int|
            0 <= x < e.den().writes.len() && cells_in(#[trigger] e.den().writes[x].write_units, b);
        let vs = e.den().writes[x].write_units;
        let c = choose|c: int| 0 <= c < vs.len() && (#[trigger] vs[c]).buffer == b;
        assert(vs[c] == e.writes@[x].write_units@[c].den());
        assert(cell_named(d, q, e.writes@[x].write_units@[c]));
    }
}

/// `copy_named`, of the event `e` of plan `q`.
fn check_event(d: &DeploymentData, q: usize, e: &EventData) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> copy_named(d.den(), q as nat, e.den()),
{
    if !is_driver_copy(d, e) {
        return true;
    }
    let mut k: usize = 0;
    while k < e.writes.len()
        invariant
            k <= e.writes@.len() && q < d.plans@.len(),
            forall|x: int, c: int|
                0 <= x < k && 0 <= c < e.writes@[x].write_units@.len() ==> #[trigger] cell_named(
                    *d,
                    q as nat,
                    e.writes@[x].write_units@[c],
                ),
        decreases e.writes@.len() - k,
    {
        let cs = &e.writes[k].write_units;
        let mut c: usize = 0;
        while c < cs.len()
            invariant
                c <= cs@.len() && q < d.plans@.len(),
                forall|y: int| 0 <= y < c ==> #[trigger] cell_named(*d, q as nat, cs@[y]),
            decreases cs@.len() - c,
        {
            if !check_cell(d, q, &cs[c]) {
                return false;
            }
            c += 1;
        }
        k += 1;
    }
    proof {
        lemma_cells_named(*d, q as nat, *e);
    }
    true
}

/// Host code of plan `q` names the cell's buffer, or it is on no host.
spec fn cell_named(d: DeploymentData, q: nat, c: CellData) -> bool {
    let b = BufferId(c.buffer.0 as nat);
    is_host(d.den().devices, buffer_device(d.den().plans[q as int].frame, b))
        ==> named_by_host_code(d.den(), q, b)
}

/// `cell_named`.
fn check_cell(d: &DeploymentData, q: usize, c: &CellData) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> cell_named(*d, q as nat, *c),
{
    let f = &d.plans[q].frame;
    let b = c.buffer.0;
    if b < f.buffers.len() as u64 {
        let a = f.buffers[b as usize].alloc;
        if a < f.allocs.len() as u64 && !on_host(d, f.allocs[a as usize].device) {
            proof {
                reveal(DeploymentData::den);
                reveal(PlanData::den);
                reveal(FrameData::den);
                assert(d.den().plans[q as int].frame == f.den());
                assert(buffer_device(f.den(), BufferId(b as nat)) == DeviceId(
                    f.allocs@[a as int].device as nat,
                ));
            }
            return true;
        }
    }
    check_named(d, q, c.buffer)
}

/// `copies_named`.
fn check_plan(d: &DeploymentData, q: usize) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> copies_named(d.den(), q as nat),
{
    let us = &d.plans[q].units;
    let mut u: usize = 0;
    while u < us.len()
        invariant
            u <= us@.len() && q < d.plans@.len() && *us == d.plans@[q as int].units,
            forall|x: int, j: int|
                0 <= x < u && #[trigger] plan_event(d.den(), q as nat, x, j) ==> copy_named(
                    d.den(),
                    q as nat,
                    event_there(d.den(), q as nat, x, j),
                ),
        decreases us@.len() - u,
    {
        let c = us[u].contract.0;
        if c >= d.contracts.len() as u64 {
            return false;
        }
        let es = &d.contracts[c as usize].events;
        let mut j: usize = 0;
        while j < es.len()
            invariant
                j <= es@.len() && q < d.plans@.len(),
                forall|x: int|
                    0 <= x < j ==> copy_named(d.den(), q as nat, (#[trigger] es@[x]).den()),
            decreases es@.len() - j,
        {
            if !check_event(d, q, &es[j]) {
                return false;
            }
            j += 1;
        }
        proof {
            lemma_event_there(*d, q as int, u as int);
            assert forall|x: int, i: int|
                0 <= x < u + 1 && #[trigger] plan_event(d.den(), q as nat, x, i) implies copy_named(
                d.den(),
                q as nat,
                event_there(d.den(), q as nat, x, i),
            ) by {
                if x == u {
                    assert(copy_named(d.den(), q as nat, es@[i].den()));
                }
            }
        }
        u += 1;
    }
    proof {
        assert(d.den().plans[q as int].units.len() == us@.len()) by {
            reveal(DeploymentData::den);
            reveal(PlanData::den);
        }
        reveal(copies_named);
    }
    true
}

/// **Whether no plan sends a kept slot back to a device.** A no says only that host code does not
/// read each buffer that a readback fills, so it may refuse plans that send nothing back. That is
/// safe at a start, and all plans of the served targets pass.
pub fn check_none_sent_back(d: &DeploymentData) -> (r: bool)
    ensures
        r ==> no_kept_source(d.den()),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|x: nat| x < q ==> #[trigger] copies_named(d.den(), x),
        decreases d.plans@.len() - q,
    {
        if !check_plan(d, q) {
            return false;
        }
        q += 1;
    }
    proof {
        assert(d.den().plans.len() == d.plans@.len()) by {
            reveal(DeploymentData::den);
        }
        lemma_none_sent_back(d.den());
    }
    true
}

} // verus!
