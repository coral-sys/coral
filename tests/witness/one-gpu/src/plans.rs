//! **What the run reads of a deployment** (`runs_on`): for each of its events the row it runs on,
//! what its call receives, and which bytes it reads and writes at this run's arguments, at any
//! memory that has what the event decides by (`stated`); and where each record's buffers lie. Every
//! lemma about the run alone rests on this and on nothing else of the plans, so none of them
//! unfolds a view.
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::plan_verifier::*, coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*, coral_spec::execution::run::*, super::like::*, super::run::*,
    super::stated::*, super::world::*,
};
use vstd::prelude::*;

verus! {

/// Event `j` as its contract states it.
pub open spec fn event_in(d: Deployment, j: nat) -> AtomicEvent {
    contract_of(d, plan_of(record_of(j)), unit_of(j) as int).events[0]
}

/// The slot of buffer `b` where event `j` runs.
pub open spec fn slot_for(j: nat, b: nat) -> nat {
    slot_at(record_of(j), b)
}

/// The bytes that event `j` states it reads: those that it loads, and for an upload its staging
/// slot.
pub open spec fn stated_reads(j: nat) -> ISet<Addr> {
    if is_upload_at(j) {
        slot_bytes(slot_for(j, staging_buffer()))
    } else {
        loads_of(j)
    }
}

/// The call of launch `l`, at any memory, is the one that event `j` made.
pub open spec fn calls_as(l: Launch, j: nat) -> bool {
    let a = run_args(record_of(j));
    let s = sent_of(j);
    &&& l.device == row_of(j) && l.peer == peer_of(j) && l.comm is None && l.digest == s.code
    &&& forall|m: Mem| #[trigger]
        received(l, a, m) == s.words && dims_eval(m, a, l.grid, s.grid) && dims_eval(
            m,
            a,
            l.block,
            s.block,
        )
}

/// **Event `j` of the run is the plan's**: one launch, whose call is the one that was made; no
/// earlier event of its unit to wait for; its integer facts hold of the record's arguments, those
/// before it at any memory with what it decides by, those after it at any with what it says it
/// leaves; and it reads the slots that the run says, at any memory with what it decides by, and
/// writes them at any.
#[verifier::opaque]
pub open spec fn event_right(d: Deployment, j: nat) -> bool {
    let e = event_in(d, j);
    let a = run_args(record_of(j));
    &&& contract_of(d, plan_of(record_of(j)), unit_of(j) as int).events.len() == 1
    &&& d.contracts.contains_key(plan_unit(d, plan_of(record_of(j)), unit_of(j) as int).contract)
    &&& e.launches.len() == 1 && calls_as(e.launches[0], j)
    &&& e.preds.len() == 0
    &&& forall|m: Mem| decides_by(j, m) ==> #[trigger] ints_hold(e.int_pre, m, a)
    &&& forall|m: Mem| leaves_there(j, m) ==> #[trigger] ints_hold(e.int_post, m, a)
    &&& forall|i: int| 0 <= i < e.int_pre.len() ==> !((#[trigger] e.int_pre[i]) is Apart)
    &&& forall|m: Mem|
        decides_by(j, m) ==> #[trigger] views_footprint(m, a, e.reads) == stated_reads(j)
    &&& forall|m: Mem| #[trigger] views_write_bytes(m, a, e.writes) == stores_of(j)
    &&& forall|b: BufferId| #[trigger] event_touches(e, b) <==> names_buffer(j, b.0)
    &&& forall|w: int, b: BufferId|
        0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b) ==> b.0
            == written_buffer(j)
    &&& !is_read_at(j) ==> e.writes.len() > 0 && cells_in(
        e.writes[0].write_units,
        BufferId(written_buffer(j)),
    )
}

/// Where record `k`'s buffers lie, by the frame of its plan: each has its slot, on the slot's row.
#[verifier::opaque]
pub open spec fn frame_right(d: Deployment, k: nat) -> bool {
    let f = d.plans[plan_of(k) as int].frame;
    forall|b: BufferId|
        #![trigger buffer_bytes(run_args(k), f, b)]
        b.0 < n_buffers(k) ==> slot_bytes(slot_at(k, b.0)).subset_of(
            buffer_bytes(run_args(k), f, b),
        ) && buffer_device(f, b) == slot_row(slot_at(k, b.0))
}

/// Event `j` and the one before it are of one record, run on the GPU and meet, and the plan orders
/// their units.
pub open spec fn waits_for_last(d: Deployment, j: nat) -> bool {
    let i = (j - 1) as nat;
    &&& j > 0 && record_of(i) == record_of(j) && unit_of(i) + 1 == unit_of(j) && row_of(i)
        == DeviceId(1) && row_of(j) == DeviceId(1)
    &&& d.plans[plan_of(record_of(j)) as int].sync.contains((unit_of(i), unit_of(j)))
    &&& events_meet(d.plans[plan_of(record_of(j)) as int].frame, event_in(d, i), event_in(d, j))
}

/// **What the run reads of the deployment.**
pub open spec fn runs_on(d: Deployment) -> bool {
    &&& d.devices.len() == 3 && forall|x: DeviceId| #[trigger]
        is_host(d.devices, x) <==> x.0 == 0 || x.0 == 2
    &&& d.plans.len() == n_plans() && forall|k: nat|
        k < n_records() ==> d.plans[#[trigger] plan_of(k) as int].units.len() == n_units(k)
    &&& forall|j: nat| j < n_events() ==> #[trigger] event_right(d, j)
    &&& forall|k: nat| k < n_records() ==> #[trigger] frame_right(d, k)
    &&& forall|q: int, a: nat, b: nat|
        0 <= q < n_plans() && #[trigger] d.plans[q].sync.contains((a, b)) ==> a
            < b
        // An event that decides by a word of memory waits for the one before it in its record,
        // which writes that word.
    &&& forall|j: nat| j < n_events() && #[trigger] decides(j) ==> waits_for_last(d, j)
}

// ---------------------------------------------------------------- What it gives of one event
/// Event `j` in the run: it is one, its launches run on its own row alone, and its contract's event
/// is `event_in`.
pub proof fn lemma_event_in(d: Deployment, r: Run, j: nat)
    requires
        runs_on(d) && steps_like(r),
        j < n_events(),
    ensures
        is_event(d, r, ref_of(j)),
        event_of(d, r, ref_of(j)) == event_in(d, j),
        event_in(d, j).launches.len() == 1 && calls_as(event_in(d, j).launches[0], j),
        forall|x: DeviceId| #[trigger] parts(d, r, ref_of(j)).contains(x) <==> x == row_of(j),
        r.invocations[record_of(j) as int] == run_invocation(record_of(j)),
        r.invocations[record_of(j) as int].args == run_args(record_of(j))
            && r.invocations[record_of(j) as int].plan == plan_of(record_of(j)),
        r.invocations[record_of(j) as int].units[unit_of(j) as int].events[0].m0 == run_mem(j),
{
    lemma_event_at(j);
    lemma_op_event(j);
    lemma_run_record(record_of(j));
    assert(event_right(d, j));
    reveal(event_right);
    let e = event_in(d, j);
    assert forall|x: DeviceId| #[trigger]
        parts(d, r, ref_of(j)).contains(x) <==> x == row_of(j) by {
        if x == row_of(j) {
            assert(e.launches[0].device == x);
        }
    }
}

/// The bytes that event `j` states it reads, at a memory that has what it decides by, and those it
/// states it writes, at any.
pub proof fn lemma_event_bytes(d: Deployment, j: nat, m: Mem)
    requires
        runs_on(d),
        j < n_events(),
    ensures
        decides_by(j, m) ==> views_footprint(m, run_args(record_of(j)), event_in(d, j).reads)
            == stated_reads(j),
        views_write_bytes(m, run_args(record_of(j)), event_in(d, j).writes) == stores_of(j),
{
    assert(event_right(d, j));
    reveal(event_right);
}

/// The uploads are the events of unit 1.
pub proof fn lemma_uploads(d: Deployment, r: Run, j: nat)
    requires
        runs_on(d) && steps_like(r),
        j < n_events(),
    ensures
        is_upload(d, r, ref_of(j)) <==> is_upload_at(j),
{
    lemma_event_in(d, r, j);
    lemma_event_at(j);
    let k = record_of(j);
    assert(event_right(d, j) && frame_right(d, k));
    reveal(event_right);
    let (e, f) = (event_in(d, j), d.plans[plan_of(k) as int].frame);
    let b = BufferId(written_buffer(j));
    reveal(is_upload);
    reveal(frame_right);
    assert(b.0 < n_buffers(k));
    let bytes = buffer_bytes(run_args(k), f, b);
    assert(buffer_device(f, b) == slot_row(slot_at(k, b.0)));
    if is_upload_at(j) {
        assert(cells_in(e.writes[0].write_units, b) && !is_host(d.devices, buffer_device(f, b)));
    }
    if !is_upload_at(j) && is_upload(d, r, ref_of(j)) {
        // The copy to the outbox names a host too, but it writes the host's memory alone.
        let (w, b2) = choose|w: int, b2: BufferId|
            0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b2) && !is_host(
                d.devices,
                buffer_device(f, b2),
            );
        assert(b2 == b);
    }
}

} // verus!
