//! `host_cover`, the premise of `host_parts.rs` about each logged entry, from four facts about our
//! own code. Each is a named premise here and is proved elsewhere.
//!
//! `host_touch_bound` is the binding of each logged entry. A part's host byte lies in the runner's
//! touch of its occurrence, if it is in a buffer that some unit of its plan writes (a staging slot
//! or an outbox) or that a readback of an earlier record filled (a kept source, which counts as
//! written everywhere here). One range per occurrence is enough, since an event names at most one
//! written host buffer: the plan verifier accepts only one launch of host code or one copy
//! (`NOT_A_COPY`). This comes from the record builder's binding (`built`) and the runner's touches.
//!
//! `unwritten_one_record`: a host byte of a buffer that no unit of its plan writes (an inbox block,
//! a weight) is no host byte of an event of another record. This comes from the one list of host
//! memory made at startup (slots and outboxes do not overlap), from the session's names (no name is
//! an address of memory, and each block and each weight is named once), and from the fact that no
//! host memory is allocated after verified startup.
//!
//! `readers_one_log`: two touches of one range that both only read it are on one log. This comes
//! from the runner's list, in which a range's uses of one kind stay on one log, and from
//! `one_entry`, which puts a touched occurrence on the log of its kind's uses.
//!
//! `ranges_from_table`: any two touched ranges are equal or share no byte. This comes from the same
//! list of host memory.
//!
//! Suppose two parts of two records share a host byte. It lies in a written buffer for both (else
//! the other record could not touch it), so it is in both touches. The two ranges are then the
//! same, and if the parts are on two logs, one of the two writes it.
#[cfg(verus_keep_ghost)]
use super::host_parts::host_cover;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, BufferId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{host_buffer_written, kept_source};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Host byte `x` lies in a buffer that event `e` touches, and that some unit of its record's plan
/// writes or a readback of an earlier record filled (`kept_source`).
pub closed spec fn in_written(d: Deployment, r: Run, e: EventRef, x: Addr) -> bool {
    let k = e.step as int;
    exists|b: BufferId| #[trigger]
        event_touches(event_of(d, r, e), b) && buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(x) && (host_buffer_written(d, r.invocations[k].plan, b, true)
            || host_buffer_written(d, r.invocations[k].plan, b, false) || kept_source(
            d,
            r.invocations[k].plan,
            b,
        ))
}

/// What `in_written` says, for use outside this module: there is such a buffer.
pub proof fn lemma_in_written(d: Deployment, r: Run, e: EventRef, x: Addr)
    requires
        in_written(d, r, e, x),
    ensures
        exists|b: BufferId| #[trigger]
            event_touches(event_of(d, r, e), b) && buffer_bytes(
                r.invocations[e.step as int].args,
                d.plans[r.invocations[e.step as int].plan as int].frame,
                b,
            ).contains(x) && (host_buffer_written(d, r.invocations[e.step as int].plan, b, true)
                || host_buffer_written(d, r.invocations[e.step as int].plan, b, false)
                || kept_source(d, r.invocations[e.step as int].plan, b)),
{
}

/// If a byte is in no written buffer, each buffer of the event that holds it is written by no unit
/// of the plan, and is no kept source.
pub proof fn lemma_not_in_written(d: Deployment, r: Run, e: EventRef, x: Addr, b: BufferId)
    requires
        !in_written(d, r, e, x),
        event_touches(event_of(d, r, e), b),
        buffer_bytes(
            r.invocations[e.step as int].args,
            d.plans[r.invocations[e.step as int].plan as int].frame,
            b,
        ).contains(x),
    ensures
        !host_buffer_written(d, r.invocations[e.step as int].plan, b, true) && !host_buffer_written(
            d,
            r.invocations[e.step as int].plan,
            b,
            false,
        ) && !kept_source(d, r.invocations[e.step as int].plan, b),
{
}

/// **The binding of each logged entry**: a logged part's host byte in a written buffer lies in its
/// occurrence's touch.
#[verifier::opaque]
pub open spec fn host_touch_bound(d: Deployment, r: Run, t: Touches) -> bool {
    forall|a: Part, x: Addr| #[trigger]
        part_logged(r.logs, a) && host_bytes(d, r, a.0).contains(x) && #[trigger] in_written(
            d,
            r,
            a.0,
            x,
        ) ==> t(a.0) is Some && t(a.0)->Some_0.range.contains(x)
}

/// **An unwritten host byte belongs to one record**: a logged part's host byte that is in no
/// written buffer of its event is no host byte of a logged part of another record.
#[verifier::opaque]
pub open spec fn unwritten_one_record(d: Deployment, r: Run) -> bool {
    forall|a: Part, b: Part, x: Addr|
        #![trigger part_logged(r.logs, a), part_logged(r.logs, b), host_bytes(d, r, a.0).contains(x)]
        part_logged(r.logs, a) && part_logged(r.logs, b) && a.0.step != b.0.step && host_bytes(
            d,
            r,
            a.0,
        ).contains(x) && !in_written(d, r, a.0, x) ==> !host_bytes(d, r, b.0).contains(x)
}

/// **The readers of one range are on one log.**
#[verifier::opaque]
pub open spec fn readers_one_log(r: Run, t: Touches) -> bool {
    forall|a: Part, b: Part| #[trigger]
        part_logged(r.logs, a) && #[trigger] part_logged(r.logs, b) && t(a.0) is Some && t(
            b.0,
        ) is Some && t(a.0)->Some_0.range == t(b.0)->Some_0.range && !t(a.0)->Some_0.writes && !t(
            b.0,
        )->Some_0.writes ==> a.1 == b.1
}

/// The runner's ranges come from one table: any two are equal or share no byte.
#[verifier::opaque]
pub open spec fn ranges_from_table(t: Touches) -> bool {
    forall|e1: EventRef, e2: EventRef|
        (#[trigger] t(e1)) is Some && (#[trigger] t(e2)) is Some ==> same_or_apart(
            t(e1)->Some_0.range,
            t(e2)->Some_0.range,
        )
}

/// Two logged parts of two records that share a host byte used one range.
proof fn lemma_one_range(d: Deployment, r: Run, t: Touches, a: Part, b: Part)
    requires
        host_touch_bound(d, r, t),
        unwritten_one_record(d, r),
        ranges_from_table(t),
        part_logged(r.logs, a) && part_logged(r.logs, b),
        a.0.step != b.0.step,
        !host_bytes(d, r, a.0).disjoint(host_bytes(d, r, b.0)),
    ensures
        t(a.0) is Some && t(b.0) is Some && t(a.0)->Some_0.range == t(b.0)->Some_0.range,
{
    let x = choose|x: Addr| host_bytes(d, r, a.0).contains(x) && host_bytes(d, r, b.0).contains(x);
    reveal(unwritten_one_record);
    if !in_written(d, r, a.0, x) {
        assert(!host_bytes(d, r, b.0).contains(x));
    }
    if !in_written(d, r, b.0, x) {
        assert(!host_bytes(d, r, a.0).contains(x));
    }
    reveal(host_touch_bound);
    assert(t(a.0) is Some && t(a.0)->Some_0.range.contains(x));
    assert(t(b.0) is Some && t(b.0)->Some_0.range.contains(x));
    reveal(ranges_from_table);
    assert(same_or_apart(t(a.0)->Some_0.range, t(b.0)->Some_0.range));
    assert(!t(a.0)->Some_0.range.disjoint(t(b.0)->Some_0.range));
}

/// **`host_cover` follows from the four facts**: the binding, one record for unwritten bytes, one
/// log for the readers of a range, and ranges from one table.
pub proof fn lemma_host_cover(d: Deployment, r: Run, t: Touches)
    requires
        host_touch_bound(d, r, t),
        unwritten_one_record(d, r),
        readers_one_log(r, t),
        ranges_from_table(t),
    ensures
        host_cover(d, r, t),
{
    reveal(host_cover);
    assert forall|a: Part, b: Part| #[trigger]
        part_logged(r.logs, a) && #[trigger] part_logged(r.logs, b) && a.0.step != b.0.step
            && !host_bytes(d, r, a.0).disjoint(host_bytes(d, r, b.0)) implies t(a.0) is Some && t(
        b.0,
    ) is Some && t(a.0)->Some_0.range == t(b.0)->Some_0.range && (a.1 != b.1 ==> t(
        a.0,
    )->Some_0.writes || t(b.0)->Some_0.writes) by {
        lemma_one_range(d, r, t, a, b);
        reveal(readers_one_log);
    }
}

} // verus!
