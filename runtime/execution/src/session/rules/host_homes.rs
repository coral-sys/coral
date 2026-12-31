//! **Host memory shared in the session's run** (`lemma_session_host_parts`): two logged parts of
//! different records that share host memory are joined by the runner's waits. `host_parts.rs`
//! derives this from the buffer history (which part used which slot or outbox, and what it waited
//! for) and the four facts of `host_cover.rs`. This file proves those four from the session's one
//! list of memory and that history.
//!
//! `readers_one_log`: the uses of one kind of one range are on one log (`one_entry`), so two that
//! only read it are not on two.
//!
//! `ranges_from_table`: every range that the history names is a whole entry of the list
//! (`touches_listed`), and the entries share no address.
//!
//! `host_touch_bound`: the slot or outbox that an occurrence used holds the home that its record
//! gives that buffer (`touch_is_record_range`), and a buffer's bytes lie in its home.
//!
//! `unwritten_one_record`: a host buffer that no unit of its plan writes is an inbox or a weight.
//! Its home is a name at or above `start` (`sources_placed`), which no other record has
//! (`names_of_one_record`). A written buffer, and one that a copy of an earlier record filled
//! (`kept_source`), lies in memory made at startup, which ends below `start`.
//!
//! `host_logs_ops` comes from the sides' invariant (`lemma_host_logs`).
//!
//! The other premises are proved elsewhere. `range_waits` and `one_entry` come from the runner's
//! uses of each slot, read off the session's list, which includes a record that stopped half way.
//! `touches_listed` and `touch_is_record_range` hold because a record takes a slot as a whole entry
//! of the list, and its frame names it. `sources_placed` comes from the check at startup
//! (`host_writes/placed.rs`), and `names_of_one_record` holds because the session gives each
//! record's inboxes new names (`inbox_log.rs`). All of them speak only of submitted records and
//! logged parts. So of a record in flight, or of one that stopped half way, they cover what it has
//! logged.
//!
//! `logs_name_events` is a premise too: a logged occurrence is an event of its record's plan. It is
//! weaker than `submitted_launches_ok`, which the session concludes from the whole invariant, this
//! file's conclusion included.
#[cfg(verus_keep_ghost)]
use super::host_cover::{
    host_touch_bound, in_written, lemma_host_cover, ranges_from_table, readers_one_log,
    unwritten_one_record,
};
#[cfg(verus_keep_ghost)]
use super::host_parts::lemma_host_parts_ordered;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::host_logs_ops;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::host_live::host_parts_ordered;
#[cfg(verus_keep_ghost)]
use super::slots_kept::one_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::parts::logs_on_streams;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::{Sides, STEPS};
#[cfg(verus_keep_ghost)]
use crate::session::args_given::{home_at, offsets_apart};
#[cfg(verus_keep_ghost)]
use crate::session::homes::{
    allocation_bytes, allocation_ranges_ok, lemma_in_home, lemma_placed_named, one_memory_apart,
    placed, AllocationRange,
};
#[cfg(verus_keep_ghost)]
use crate::session::host_writes::{
    buffer_written, in_range, host_buffer_made_at_open, records_placed, written_ranges_listed,
    SessionPlaces,
};
#[cfg(verus_keep_ghost)]
use crate::session::inbox_names::allocation_ranges_below;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::FrameData;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{is_device, Backend};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, BufferId, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{host_buffer_written, kept_source, names_host_buffer};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the session gives
/// The home that record `k` gives buffer `b` of its plan.
// verus-lint: allow(no-new-open-spec): three lookups, named
pub open spec fn buffer_allocation(
    r: Run,
    p: SessionPlaces,
    k: int,
    b: BufferId,
) -> AllocationRange {
    let q = r.invocations[k].plan as int;
    home_at(p, k, q, p.frames[q].buffers@[b.0 as int].alloc as int)
}

/// Host buffer `b` of plan `q` lies in a slot: some unit of the plan writes it (a staging slot, an
/// outbox or a host cache slot that is filled), or it is a host cache slot from which the plan's
/// copies restore (`kept_source`), which an earlier record filled.
// verus-lint: allow(no-new-open-spec): one disjunction, the two writers and the host cache slot that is read, as `in_written` counts them
pub open spec fn slot_or_outbox(d: Deployment, q: nat, b: BufferId) -> bool {
    host_buffer_written(d, q, b, true) || host_buffer_written(d, q, b, false) || kept_source(
        d,
        q,
        b,
    )
}

/// **Every logged occurrence is an event of its record's plan**: a launch, each launch of a replay,
/// and the units and reads of a host.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; the slots' giver shows it from the session's list
#[verifier::opaque]
pub open spec fn logs_name_events(d: Deployment, r: Run) -> bool {
    forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) ==> is_event(d, r, e)
}

/// Every range the history names is a whole entry of `list`.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; the history's giver shows it
#[verifier::opaque]
pub open spec fn touches_listed(t: Touches, list: Seq<AllocationRange>) -> bool {
    forall|e: EventRef|
        (#[trigger] t(e)) is Some ==> exists|l: int|
            0 <= l < list.len() && t(e)->Some_0.range == allocation_bytes(#[trigger] list[l])
}

/// **The slot or outbox that an occurrence used holds the home that its record gives that buffer**:
/// for each logged part, and each host buffer that its event touches and that lies in a slot
/// (`slot_or_outbox`), the home lies in the history's range of the occurrence. The two are equal
/// where a record takes a slot's whole entry of the list as the home (`with_slots`); the proof
/// needs only that the range holds the home. The history has one range per occurrence, so an event
/// that touched written buffers in two slots would make this false. A fill, an upload, a readback
/// and a host read each touch one.
// verus-lint: allow(no-new-open-spec): opaque: the record writer's fact; the proof here reveals it
#[verifier::opaque]
pub open spec fn touch_is_record_range(
    d: Deployment,
    r: Run,
    p: SessionPlaces,
    t: Touches,
) -> bool {
    forall|a: Part, b: BufferId| #[trigger]
        part_logged(r.logs, a) && #[trigger] event_touches(event_of(d, r, a.0), b)
            && r.invocations[a.0.step as int].args.base.contains_key(b) && slot_or_outbox(
            d,
            r.invocations[a.0.step as int].plan,
            b,
        ) ==> t(a.0) is Some && allocation_bytes(
            buffer_allocation(r, p, a.0.step as int, b),
        ).subset_of(t(a.0)->Some_0.range)
}

/// **A host buffer that its plan uses but never writes, and that is no kept source, is an inbox or
/// a weight**: its home is a name at or above `start`.
// verus-lint: allow(no-new-open-spec): opaque: the opener's and the record writer's fact; the proof here reveals it
#[verifier::opaque]
pub open spec fn sources_placed(d: Deployment, r: Run, p: SessionPlaces) -> bool {
    forall|k: int, u: int, j: int, b: BufferId|
        0 <= k < r.invocations.len() && #[trigger] names_host_buffer(
            d,
            r.invocations[k].plan,
            u,
            j,
            b,
        ) && !slot_or_outbox(d, r.invocations[k].plan, b) ==> p.start <= buffer_allocation(
            r,
            p,
            k,
            b,
        ).first
}

/// The names of two records share no address.
// verus-lint: allow(no-new-open-spec): one comparison of two ranges, named for its planted control
pub open spec fn own_names_apart(h: AllocationRange, h2: AllocationRange) -> bool {
    let ok = offsets_apart(h, h2);
    ok
}

/// **No two records have one inbox name**: homes that two records give to allocations of their own
/// plans, both at or above `start`, share no address. This says nothing about a home that a
/// record's plan does not use, whose name may be an earlier record's.
// verus-lint: allow(no-new-open-spec): opaque: HostAddresses' fact at the session's records; the proof here reveals it
#[verifier::opaque]
pub open spec fn names_of_one_record(r: Run, p: SessionPlaces) -> bool {
    forall|k: int, k2: int, a: int, a2: int|
        #![trigger home_at(p, k, r.invocations[k].plan as int, a), home_at(p, k2, r.invocations[k2].plan as int, a2)]
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && k != k2 && 0 <= a
            < p.frames[r.invocations[k].plan as int].allocs@.len() && 0 <= a2
            < p.frames[r.invocations[k2].plan as int].allocs@.len() && p.start <= home_at(
            p,
            k,
            r.invocations[k].plan as int,
            a,
        ).first && p.start <= home_at(p, k2, r.invocations[k2].plan as int, a2).first
            ==> own_names_apart(
            home_at(p, k, r.invocations[k].plan as int, a),
            home_at(p, k2, r.invocations[k2].plan as int, a2),
        )
}

/// **Where the session's host memory is**: every record's buffers lie in the homes that it gives
/// them. A written host buffer and a kept source lie in memory made at startup, the others at the
/// names of inboxes and weights, which lie above it.
// verus-lint: allow(no-new-open-spec): opaque: five named facts under one name; the lemmas here reveal it
#[verifier::opaque]
pub open spec fn host_homes(d: Deployment, r: Run, p: SessionPlaces) -> bool {
    &&& records_placed(d, r, p) && written_ranges_listed(d, r, p)
    &&& allocation_ranges_below(p.host_homes, p.start)
    &&& sources_placed(d, r, p) && names_of_one_record(r, p)
}

// ---------------------------------------------------------------- The four facts of the cover
/// A logged occurrence is an event of its record's plan.
proof fn lemma_logged_event(d: Deployment, r: Run, a: Part)
    requires
        logs_name_events(d, r),
        part_logged(r.logs, a),
    ensures
        is_event(d, r, a.0),
{
    reveal(part_logged);
    reveal(logs_name_events);
    let n = choose|n: int| #[trigger] logged(r.logs, a.1, n, a.0);
    assert(logged(r.logs, a.1, n, a.0));
}

/// A host byte of an event lies in the home that its record gives to some host buffer that the
/// event touches, on a host. The buffer has an address and belongs to the plan's frame.
proof fn lemma_host_byte_home(d: Deployment, r: Run, p: SessionPlaces, a: Part, x: Addr) -> (b:
    BufferId)
    requires
        records_placed(d, r, p),
        is_event(d, r, a.0),
        host_bytes(d, r, a.0).contains(x),
    ensures
        ({
            let k = a.0.step as int;
            let q = r.invocations[k].plan;
            &&& event_touches(event_of(d, r, a.0), b) && r.invocations[k].args.base.contains_key(b)
            &&& names_host_buffer(d, q, a.0.unit as int, a.0.local as int, b)
            &&& buffer_bytes(r.invocations[k].args, d.plans[q as int].frame, b).contains(x)
            &&& allocation_bytes(buffer_allocation(r, p, k, b)).contains(x)
            &&& b.0 < p.frames[q as int].buffers@.len()
                && p.frames[q as int].buffers@[b.0 as int].alloc < p.frames[q as int].allocs@.len()
            &&& is_host(d.devices, buffer_device(d.plans[q as int].frame, b))
        }),
{
    reveal(host_bytes);
    let k = a.0.step as int;
    let q = r.invocations[k].plan as int;
    let args = r.invocations[k].args;
    let f = d.plans[q].frame;
    let b = choose|b: BufferId| #[trigger]
        event_touches(event_of(d, r, a.0), b) && buffer_bytes(args, f, b).contains(x);
    reveal(records_placed);
    let fd = p.frames[q];
    assert(fd.den() == f);
    assert(args.base.contains_key(b));
    lemma_placed_named(fd, (p.invocation_homes)(k), (p.allocation_homes)(q), args, b);
    let bi = b.0 as int;
    assert(BufferId(bi as nat) == b);
    lemma_in_home(fd, (p.invocation_homes)(k), (p.allocation_homes)(q), args, bi);
    lemma_buffer_row(d, r, p, k, b);
    assert(names_host_buffer(d, q as nat, a.0.unit as int, a.0.local as int, b)) by {
        reveal(names_host_buffer);
    }
    b
}

/// For a buffer of a record that has an address: its allocation is one of the plan's, and the
/// address is on the allocation's device.
proof fn lemma_buffer_row(d: Deployment, r: Run, p: SessionPlaces, k: int, b: BufferId)
    requires
        records_placed(d, r, p),
        0 <= k < r.invocations.len(),
        r.invocations[k].args.base.contains_key(b),
        b.0 < p.frames[r.invocations[k].plan as int].buffers@.len(),
    ensures
        p.frames[r.invocations[k].plan as int].buffers@[b.0 as int].alloc
            < p.frames[r.invocations[k].plan as int].allocs@.len(),
        r.invocations[k].args.base[b].device == buffer_device(
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ),
{
    let q = r.invocations[k].plan as int;
    reveal(records_placed);
    let (fd, bi) = (p.frames[q], b.0 as int);
    assert(fd.den() == d.plans[q].frame);
    assert(BufferId(bi as nat) == b);
    reveal(placed);
    assert(crate::session::homes::buffer_placed(
        fd,
        (p.invocation_homes)(k),
        (p.allocation_homes)(q),
        r.invocations[k].args,
        bi,
    ));
    reveal(crate::session::homes::buffer_placed);
    reveal(allocation_ranges_ok);
    assert(crate::session::homes::allocation_fits_range(
        fd,
        (p.invocation_homes)(k),
        (p.allocation_homes)(q),
        fd.buffers@[bi].alloc as int,
    ));
    reveal(FrameData::den);
}

/// **`host_touch_bound`**: a host byte in a written buffer lies in the buffer's home, which lies in
/// the range that the history names.
pub proof fn lemma_touch_bound(d: Deployment, r: Run, p: SessionPlaces, t: Touches)
    requires
        logs_name_events(d, r),
        records_placed(d, r, p),
        touch_is_record_range(d, r, p, t),
    ensures
        host_touch_bound(d, r, t),
{
    reveal(host_touch_bound);
    assert forall|a: Part, x: Addr| #[trigger]
        part_logged(r.logs, a) && host_bytes(d, r, a.0).contains(x) && #[trigger] in_written(
            d,
            r,
            a.0,
            x,
        ) implies t(a.0) is Some && t(a.0)->Some_0.range.contains(x) by {
        lemma_logged_event(d, r, a);
        super::host_cover::lemma_in_written(d, r, a.0, x);
        let k = a.0.step as int;
        let (args, f) = (r.invocations[k].args, d.plans[r.invocations[k].plan as int].frame);
        let b = choose|b: BufferId| #[trigger]
            event_touches(event_of(d, r, a.0), b) && buffer_bytes(args, f, b).contains(x)
                && slot_or_outbox(d, r.invocations[k].plan, b);
        reveal(touch_is_record_range);
        reveal(records_placed);
        let q = r.invocations[k].plan as int;
        assert(p.frames[q].den() == f);
        assert(args.base.contains_key(b));
        lemma_placed_named(p.frames[q], (p.invocation_homes)(k), (p.allocation_homes)(q), args, b);
        assert(BufferId(b.0 as int as nat) == b);
        lemma_in_home(
            p.frames[q],
            (p.invocation_homes)(k),
            (p.allocation_homes)(q),
            args,
            b.0 as int,
        );
    }
}

/// **`ranges_from_table`**: two whole entries of a list without overlaps are the same or share no
/// byte.
pub proof fn lemma_ranges_table(t: Touches, list: Seq<AllocationRange>)
    requires
        touches_listed(t, list),
        one_memory_apart(list),
    ensures
        ranges_from_table(t),
{
    reveal(ranges_from_table);
    reveal(touches_listed);
    assert forall|e1: EventRef, e2: EventRef|
        (#[trigger] t(e1)) is Some && (#[trigger] t(e2)) is Some implies same_or_apart(
        t(e1)->Some_0.range,
        t(e2)->Some_0.range,
    ) by {
        let l1 = choose|l: int|
            0 <= l < list.len() && t(e1)->Some_0.range == allocation_bytes(#[trigger] list[l]);
        let l2 = choose|l: int|
            0 <= l < list.len() && t(e2)->Some_0.range == allocation_bytes(#[trigger] list[l]);
        reveal(one_memory_apart);
        if l1 < l2 {
            assert(list[l1].first + list[l1].size <= list[l2].first || list[l2].first
                + list[l2].size <= list[l1].first);
        } else if l2 < l1 {
            assert(list[l2].first + list[l2].size <= list[l1].first || list[l1].first
                + list[l1].size <= list[l2].first);
        }
        if l1 != l2 {
            assert(allocation_bytes(list[l1]).disjoint(allocation_bytes(list[l2])));
        }
    }
}

/// **`readers_one_log`**: the uses of one kind of one range are on one log, so two that only read
/// it are on one.
proof fn lemma_readers(r: Run, t: Touches, uses: SlotUses)
    requires
        one_entry(r.logs, t, uses),
    ensures
        readers_one_log(r, t),
{
    reveal(readers_one_log);
    reveal(part_logged);
    reveal(one_entry);
    assert forall|a: Part, b: Part| #[trigger]
        part_logged(r.logs, a) && #[trigger] part_logged(r.logs, b) && t(a.0) is Some && t(
            b.0,
        ) is Some && t(a.0)->Some_0.range == t(b.0)->Some_0.range && !t(a.0)->Some_0.writes && !t(
            b.0,
        )->Some_0.writes implies a.1 == b.1 by {
        let n = choose|n: int| #[trigger] logged(r.logs, a.1, n, a.0);
        let m = choose|n: int| #[trigger] logged(r.logs, b.1, n, b.0);
        assert(logged(r.logs, a.1, n, a.0) && logged(r.logs, b.1, m, b.0));
    }
}

/// A host byte of a buffer that its plan does not write, and that is no kept source, is no host
/// byte of another record, whether that record's buffer is written or not.
proof fn lemma_unwritten_pair(d: Deployment, r: Run, p: SessionPlaces, a: Part, b: Part, x: Addr)
    requires
        host_homes(d, r, p),
        is_event(d, r, a.0) && is_event(d, r, b.0),
        a.0.step != b.0.step,
        host_bytes(d, r, a.0).contains(x),
        !in_written(d, r, a.0, x),
    ensures
        !host_bytes(d, r, b.0).contains(x),
{
    if !host_bytes(d, r, b.0).contains(x) {
        return;
    }
    reveal(host_homes);
    let ba = lemma_host_byte_home(d, r, p, a, x);
    let bb = lemma_host_byte_home(d, r, p, b, x);
    let (ka, kb) = (a.0.step as int, b.0.step as int);
    let (qa, qb) = (r.invocations[ka].plan, r.invocations[kb].plan);
    let (ha, hb) = (buffer_allocation(r, p, ka, ba), buffer_allocation(r, p, kb, bb));
    assert(!slot_or_outbox(d, qa, ba)) by {
        super::host_cover::lemma_not_in_written(d, r, a.0, x, ba);
    }
    assert(in_range(ha, x.offset) && in_range(hb, x.offset));
    assert(p.start <= ha.first) by {
        reveal(sources_placed);
    }
    reveal(allocation_ranges_below);
    if slot_or_outbox(d, qb, bb) {
        lemma_slot_made(d, qb, bb);
        assert(BufferId(bb.0 as int as nat) == bb);
        let l = lemma_mem_entry(d, r, p, kb, bb);
        assert(allocation_bytes(p.host_homes[l]).contains(x));
        assert(p.host_homes[l].first + p.host_homes[l].size <= p.start);
    } else {
        assert(p.start <= hb.first) by {
            reveal(sources_placed);
        }
        reveal(names_of_one_record);
        let (aa, ab) = (
            p.frames[qa as int].buffers@[ba.0 as int].alloc as int,
            p.frames[qb as int].buffers@[bb.0 as int].alloc as int,
        );
        assert(offsets_apart(home_at(p, ka, qa as int, aa), home_at(p, kb, qb as int, ab)));
    }
}

/// A host buffer that lies in a slot (`slot_or_outbox`) is one that an event of its plan writes, or
/// a kept source.
proof fn lemma_slot_made(d: Deployment, q: nat, b: BufferId)
    requires
        slot_or_outbox(d, q, b),
    ensures
        host_buffer_made_at_open(d, q, b),
{
    if kept_source(d, q, b) {
        return;
    }
    reveal(host_buffer_written);
    reveal(names_host_buffer);
    reveal(buffer_written);
    let h = host_buffer_written(d, q, b, true);
    let (u, j) = choose|u: int, j: int| #[trigger]
        names_host_buffer(d, q, u, j, b) && event_writes_buffer(contract_of(d, q, u).events[j], b)
            && (if h {
            coral_spec::execution::run::host_static::host_run(d, contract_of(d, q, u).events[j])
        } else {
            coral_spec::execution::run::host_static::driver_copy(d, contract_of(d, q, u).events[j])
        });
    assert(plan_event(d, q, u, j) && event_writes_buffer(contract_of(d, q, u).events[j], b));
}

/// The entry of `mem` that holds the home of a written host buffer, or of a kept source.
proof fn lemma_mem_entry(d: Deployment, r: Run, p: SessionPlaces, k: int, b: BufferId) -> (l: int)
    requires
        written_ranges_listed(d, r, p),
        0 <= k < r.invocations.len(),
        b.0 < p.frames[r.invocations[k].plan as int].buffers@.len(),
        is_host(d.devices, buffer_device(d.plans[r.invocations[k].plan as int].frame, b)),
        host_buffer_made_at_open(d, r.invocations[k].plan, b),
    ensures
        0 <= l < p.host_homes.len(),
        allocation_bytes(buffer_allocation(r, p, k, b)).subset_of(
            allocation_bytes(p.host_homes[l]),
        ),
{
    reveal(written_ranges_listed);
    let bi = b.0 as int;
    assert(BufferId(bi as nat) == b);
    assert(host_buffer_made_at_open(d, r.invocations[k].plan, BufferId(bi as nat)));
    choose|l: int|
        0 <= l < p.host_homes.len() && allocation_bytes(buffer_allocation(r, p, k, b)).subset_of(
            allocation_bytes(#[trigger] p.host_homes[l]),
        )
}

/// **`unwritten_one_record`**: an inbox and a weight have a name that only their own record has.
proof fn lemma_unwritten(d: Deployment, r: Run, p: SessionPlaces)
    requires
        logs_name_events(d, r),
        host_homes(d, r, p),
    ensures
        unwritten_one_record(d, r),
{
    reveal(unwritten_one_record);
    assert forall|a: Part, b: Part, x: Addr|
        #![trigger part_logged(r.logs, a), part_logged(r.logs, b), host_bytes(d, r, a.0).contains(x)]
        part_logged(r.logs, a) && part_logged(r.logs, b) && a.0.step != b.0.step && host_bytes(
            d,
            r,
            a.0,
        ).contains(x) && !in_written(d, r, a.0, x) implies !host_bytes(d, r, b.0).contains(x) by {
        lemma_logged_event(d, r, a);
        lemma_logged_event(d, r, b);
        if host_bytes(d, r, b.0).contains(x) {
            lemma_unwritten_pair(d, r, p, a, b, x);
        }
    }
}

// ---------------------------------------------------------------- The hosts' logs
/// **`host_logs_ops`** for the sides' logs: the log of a host belongs to a host side, since
/// every handle belongs to a device, and the sides keep one occurrence per entry in those logs.
pub proof fn lemma_host_logs<B: Backend>(d: Deployment, s: Sides<B>, r: Run)
    requires
        s.inv(),
        s.logs_are(r.logs),
        forall|i: int|
            0 <= i < s.devices().len() ==> is_device(d, (#[trigger] s.devices()[i]).view().device),
    ensures
        host_logs_ops(d, r),
{
    reveal(host_logs_ops);
    reveal(Sides::logs_are);
    s.lemma_logs_kept();
    assert forall|x: DeviceId, n: int|
        is_host(d.devices, x) && r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies ((
    #[trigger] r.logs[x][n]) is Op && entry_stream(r.logs[x][n]) == Some(STEPS as nat))
        || r.logs[x][n] is Saw by {
        if exists|i: int|
            0 <= i < s.devices().len() && #[trigger] s.devices()[i].view().device == x {
            let i = choose|i: int|
                0 <= i < s.devices().len() && #[trigger] s.devices()[i].view().device == x;
            assert(is_device(d, s.devices()[i].view().device));
        }
        let j = choose|j: int| 0 <= j < s.hosts().len() && #[trigger] s.hosts()[j].host() == x;
        assert(r.logs[s.hosts()[j].host()] == s.hosts()[j].log());
        assert(s.hosts()[j].log()[n] is Op || s.hosts()[j].log()[n] is Saw);
        if s.hosts()[j].log()[n] is Op {
            s.lemma_host_queue(j, n);
        }
    }
}

// ---------------------------------------------------------------- The join
/// **Host memory shared in the session's run**: logged parts of different records that share host
/// memory are joined by the runner's waits. `hist` is the runner's history of its slots and
/// outboxes, `p` is where the session puts host memory, and `list` is its one list of memory.
pub proof fn lemma_session_host_parts(
    d: Deployment,
    r: Run,
    hist: (Touches, SlotUses),
    p: SessionPlaces,
    list: Seq<AllocationRange>,
)
    requires
        logs_on_streams(r),
        logs_name_events(d, r),
        range_waits(r.logs, hist.0) && range_one_queue(r.logs, hist.0),
        one_entry(r.logs, hist.0, hist.1),
        touches_listed(hist.0, list),
        one_memory_apart(list),
        touch_is_record_range(d, r, p, hist.0),
        host_homes(d, r, p),
    ensures
        host_parts_ordered(d, r),
{
    assert(records_placed(d, r, p)) by {
        reveal(host_homes);
    }
    lemma_touch_bound(d, r, p, hist.0);
    lemma_unwritten(d, r, p);
    lemma_readers(r, hist.0, hist.1);
    lemma_ranges_table(hist.0, list);
    lemma_host_cover(d, r, hist.0);
    lemma_host_parts_ordered(d, r, hist);
}

} // verus!
