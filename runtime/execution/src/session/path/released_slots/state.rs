//! **`slots_right` and `seen_right`, split and joined again** around a wait or a read: the part
//! that reads the logs (`stands`), the part that does not (`still`), and what was seen
//! (`lemma_seen_join`).
#[cfg(verus_keep_ghost)]
use super::all_seen::*;
#[cfg(verus_keep_ghost)]
use super::wait_or_read_applied;
#[cfg(verus_keep_ghost)]
use super::moves::*;
#[cfg(verus_keep_ghost)]
use super::seen::lemma_seen_kept;
#[cfg(verus_keep_ghost)]
use super::stands::*;
#[cfg(verus_keep_ghost)]
use crate::session::homes::AllocationRange;
#[cfg(verus_keep_ghost)]
use crate::session::path::graphs::{lemma_graphs_later, lemma_replayed_later};
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::*;
#[cfg(verus_keep_ghost)]
use crate::session::path::lists::lemma_lists_stay;
#[cfg(verus_keep_ghost)]
use crate::session::path::names::lemma_names_later;
#[cfg(verus_keep_ghost)]
use crate::session::path::rows::lemma_rows_later;
#[cfg(verus_keep_ghost)]
use crate::session::path::slots::counts::lemma_enough_devs;
#[cfg(verus_keep_ghost)]
use crate::session::path::outs::steps_in_flight;
#[cfg(verus_keep_ghost)]
use crate::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use crate::session::path::{busy_ranges, InFlightSubmission};
#[cfg(verus_keep_ghost)]
use crate::session::records_seen::seen_upto;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::{
    finished_from, grew, lemma_grew_facts, lemma_grew_stay, lemma_slots_len, FinishedReadback,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::LoggedHostRead;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::steps::lemma_last_kept;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::{slots_apart, slot_uses_knew_earlier};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{lemma_log_of_owners, listed};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{owner_id, LogOwner, TransferSlots};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{same_handle, Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::session::path::ends::ends_right;
#[cfg(verus_keep_ghost)]
use crate::session::path::ends_kept::lemma_ends_back;

verus! {

/// **The clauses of `slots_right` that read no log.**
#[verifier::opaque]
pub(super) open spec fn still<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    o: SlotCountContext<B>,
) -> bool {
    &&& p.depth >= 1 && steps_in_flight(p.in_flight) <= p.depth && slots_at_ranges(
        o.count_inputs.0,
        p.lists.0,
        o.made,
    )
    &&& slots_owned(o.count_inputs.0, p.free, p.busy, o.given, o.made) && slots_apart(p.free)
        && p.free.len() == o.devs.len()
    &&& slots_on_rows(o.count_inputs.0, o.devs, p.free, p.in_flight, p.landed) && reads_last(
        o.count_inputs.0.den(),
        p.in_flight,
    )
    &&& slots_enough(o.count_inputs, o.devs, p.free, (p.in_flight, p.landed), (p.depth, p.next))
        && out_in_order(p.in_flight, p.next)
}

/// `slots_right` of a live path, split into its two parts.
pub(super) proof fn lemma_parts_open<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d) && p.sides.live(),
    ensures
        stands(p, d, p.sides, p.free) && still(p, over_path(p, p.sides)) && p.sides.inv(),
        landed_right(p.sides, p.lists, p.landed, first_waiting(p.in_flight, p.next)),
{
    lemma_state(p, d);
    reveal(path_state);
    reveal(slots_right);
    assert(forall|i: int|
        0 <= i < p.landed.len() ==> #[trigger] outbox_of(p.sides, p.lists.0, p.landed[i]));
    lemma_slots_len(p.sides, p.free, p.next);
    reveal(stands);
    reveal(still);
}

/// The handles are for the same GPUs as before.
proof fn lemma_same_gpus<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        grew(s0, s1),
    ensures
        s1.devices().len() == s0.devices().len() && s1.arena() == s0.arena(),
        forall|x: int|
            0 <= x < s0.devices().len() ==> (#[trigger] s1.devices()[x]).view().device
                == s0.devices()[x].view().device,
{
    lemma_grew_facts(s0, s1);
    reveal(same_handle);
    assert forall|x: int| 0 <= x < s0.devices().len() implies (
    #[trigger] s1.devices()[x]).view().device == s0.devices()[x].view().device by {
        assert(same_handle(s0.devices()[x].view(), s1.devices()[x].view()));
    }
}

/// `slots_on_rows` depends on the handles only through which GPUs they are.
proof fn lemma_rows_devs<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    s0: Sides<B>,
    s1: Sides<B>,
)
    requires
        slots_on_rows(p.opened.1.raw, s0.devices(), p.free, p.in_flight, p.landed),
        p.free.len() == s0.devices().len(),
        grew(s0, s1),
        forall|i: int, j: int, m: int|
            0 <= i < p.in_flight.len() && 0 <= j < p.in_flight[i].tickets_by_record@.len() && 0 <= m
                < p.in_flight[i].tickets_by_record@[j].reads@.len() ==> (
            #[trigger] p.in_flight[i].tickets_by_record@[j].reads@[m]).0 < s0.devices().len(),
        forall|i: int, j: int, m: int|
            0 <= i < p.in_flight.len() && 0 <= j < p.in_flight[i].tickets_by_record@.len() && 0 <= m
                < p.in_flight[i].tickets_by_record@[j].uploads@.len() ==> (
            #[trigger] p.in_flight[i].tickets_by_record@[j].uploads@[m]).0 < s0.devices().len(),
        forall|m: int|
            0 <= m < p.landed.len() ==> (#[trigger] p.landed[m]).1.dev < s0.devices().len(),
    ensures
        slots_on_rows(p.opened.1.raw, s1.devices(), p.free, p.in_flight, p.landed),
{
    lemma_same_gpus(s0, s1);
    reveal(slots_on_rows);
}

/// Each ticket in flight and each outbox that waits is on one of the path's GPUs.
proof fn lemma_on_gpus<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    free: Seq<TransferSlots<B>>,
)
    requires
        stands(p, d, s, free) && out_in_order(p.in_flight, p.next),
    ensures
        forall|i: int, j: int, m: int|
            0 <= i < p.in_flight.len() && 0 <= j < p.in_flight[i].tickets_by_record@.len() && 0 <= m
                < p.in_flight[i].tickets_by_record@[j].reads@.len() ==> (
            #[trigger] p.in_flight[i].tickets_by_record@[j].reads@[m]).0 < s.devices().len(),
        forall|i: int, j: int, m: int|
            0 <= i < p.in_flight.len() && 0 <= j < p.in_flight[i].tickets_by_record@.len() && 0 <= m
                < p.in_flight[i].tickets_by_record@[j].uploads@.len() ==> (
            #[trigger] p.in_flight[i].tickets_by_record@[j].uploads@[m]).0 < s.devices().len(),
        forall|m: int|
            0 <= m < p.landed.len() ==> (#[trigger] p.landed[m]).1.dev < s.devices().len(),
{
    reveal(stands);
    reveal(submission_tickets_current);
    reveal(out_in_order);
    assert forall|i: int, j: int, m: int|
        0 <= i < p.in_flight.len() && 0 <= j < p.in_flight[i].tickets_by_record@.len() && 0 <= m
            < p.in_flight[i].tickets_by_record@[j].reads@.len() implies (
    #[trigger] p.in_flight[i].tickets_by_record@[j].reads@[m]).0 < s.devices().len() by {
        let k = first_of(p.in_flight[i]) + j;
        super::over::lemma_all_of(s, p.lists.0, k, p.in_flight[i].tickets_by_record@[j]);
        reveal(super::over::all_of);
        let _at = coral_runtime_runner::runner::record::between::lemma_of_record(
            s,
            k as nat,
            p.in_flight[i].tickets_by_record@[j].reads@[m],
        );
    }
    assert forall|i: int, j: int, m: int|
        0 <= i < p.in_flight.len() && 0 <= j < p.in_flight[i].tickets_by_record@.len() && 0 <= m
            < p.in_flight[i].tickets_by_record@[j].uploads@.len() implies (
    #[trigger] p.in_flight[i].tickets_by_record@[j].uploads@[m]).0 < s.devices().len() by {
        let k = first_of(p.in_flight[i]) + j;
        super::over::lemma_all_of(s, p.lists.0, k, p.in_flight[i].tickets_by_record@[j]);
        reveal(super::over::all_of);
        let _at = coral_runtime_runner::runner::record::between::lemma_of_record(
            s,
            k as nat,
            p.in_flight[i].tickets_by_record@[j].uploads@[m],
        );
    }
    assert forall|m: int| 0 <= m < p.landed.len() implies (#[trigger] p.landed[m]).1.dev
        < s.devices().len() by {
        assert(outbox_of(s, p.lists.0, p.landed[m]));
        reveal(outbox_of);
        let ((k, i), l) = p.landed[m];
        coral_runtime_runner::runner::record::between::lemma_finished_readback_view(
            s,
            l,
            coral_runtime_runner::runner::record::occurrence(k, p.lists.0[k as int].ws[i]),
            B::slot(&l.slot),
        );
    }
}

/// **`slots_right` from its two parts**, for sides that grew since the slots were counted.
pub(super) proof fn lemma_parts_close<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s0: Sides<B>,
)
    requires
        stands(p, d, p.sides, p.free) && still(p, over_path(p, s0)),
        grew(s0, p.sides),
        landed_right(p.sides, p.lists, p.landed, first_waiting(p.in_flight, p.next)),
    ensures
        slots_right(
            (p.opened.1.raw, p.opened.1.load_plan, p.shapes()),
            p.sides,
            p.lists,
            p.free,
            (p.in_flight, p.busy, p.landed),
            (p.depth, p.next),
            p.homes.at_open(),
        ),
{
    reveal(still);
    lemma_same_gpus(s0, p.sides);
    lemma_on_gpus(p, d, p.sides, p.free);
    lemma_rows_devs(p, s0, p.sides);
    lemma_enough_devs(
        (p.opened.1.raw, p.opened.1.load_plan, p.shapes()),
        s0.devices(),
        p.sides.devices(),
        p.free,
        (p.in_flight, p.landed),
        (p.depth, p.next),
    );
    reveal(stands);
    reveal(slots_right);
}

/// **`slots_right` of a path that ended**: only what the uses in the list knew.
pub(super) proof fn lemma_slots_ended<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d) && p0.sides.live(),
        wait_or_read_applied(p0, p1, d, None) && !p1.sides.live(),
    ensures
        slots_right(
            (p1.opened.1.raw, p1.opened.1.load_plan, p1.shapes()),
            p1.sides,
            p1.lists,
            p1.free,
            (p1.in_flight, p1.busy, p1.landed),
            (p1.depth, p1.next),
            p1.homes.at_open(),
        ),
{
    lemma_parts_open(p0, d);
    reveal(wait_or_read_applied);
    reveal(still);
    reveal(stands);
    let l = (p0.lists.0, p0.lists.1);
    lemma_grew_stay(p0.sides, p1.sides);
    p0.sides.lemma_counts();
    lemma_last_kept((p0.sides, p1.sides), l, p0.free);
    reveal(slots_right);
}

/// The same for a path that ended after the read `y` was noted. `s1`: the sides between the two.
pub(super) proof fn lemma_slots_lost<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    s1: Sides<B>,
    p2: PathView<B, K>,
    d: Deployment,
    y: LoggedHostRead,
)
    requires
        path_state(p0, d) && p0.sides.live(),
        stands(super::reads::with_first_outbox_read(p0, y), d, s1, p0.free) && grew(s1, p2.sides),
        wait_or_read_applied(p0, p2, d, Some(y)) && !p2.sides.live(),
    ensures
        slots_right(
            (p2.opened.1.raw, p2.opened.1.load_plan, p2.shapes()),
            p2.sides,
            p2.lists,
            p2.free,
            (p2.in_flight, p2.busy, p2.landed),
            (p2.depth, p2.next),
            p2.homes.at_open(),
        ),
{
    lemma_parts_open(p0, d);
    reveal(wait_or_read_applied);
    reveal(still);
    reveal(stands);
    lemma_grew_stay(s1, p2.sides);
    p0.sides.lemma_counts();
    lemma_last_kept((s1, p2.sides), (p0.lists.0, p0.lists.1.push(y)), p0.free);
    reveal(slots_right);
}

/// `seen_right` of a path with longer logs and the same records, reads and outboxes.
pub(super) proof fn lemma_seen_same<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    s: Sides<B>,
    d: Deployment,
)
    requires
        path_state(p0, d) && p0.sides.live() && grew(p0.sides, s),
    ensures
        seen_right(
            d,
            s,
            p0.lists,
            (p0.finished_records, p0.next),
            (p0.landed.len(), first_waiting(p0.in_flight, p0.next)),
        ),
{
    lemma_state(p0, d);
    assert(p0.lists.0.is_prefix_of(p0.lists.0) && p0.lists.2.is_prefix_of(p0.lists.2)) by {
        assert(p0.lists.0.subrange(0, p0.lists.0.len() as int) =~= p0.lists.0);
        assert(p0.lists.2.subrange(0, p0.lists.2.len() as int) =~= p0.lists.2);
    }
    reveal(path_state);
    lemma_seen_kept(
        d,
        p0.host,
        (p0.sides, s),
        (p0.lists, p0.lists),
        (p0.finished_records, (p0.next, p0.next)),
        (p0.landed.len(), first_waiting(p0.in_flight, p0.next)),
    );
}

/// **`seen_right` after more records finished, or one more outbox was read.** `first0` was the
/// first record that nobody had waited for. If no outbox waits, every record below the new first
/// one counts as seen.
pub(super) proof fn lemma_seen_join<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    y: Option<LoggedHostRead>,
)
    requires
        ({
            let (first0, first1) = (
                first_waiting(p0.in_flight, p0.next),
                first_waiting(p1.in_flight, p1.next),
            );
            &&& path_state(p0, d) && p0.sides.live() && p1.sides.live() && wait_or_read_applied(
                p0,
                p1,
                d,
                y,
            )
            &&& stands(p1, d, p1.sides, p1.free) && landed_right(
                p1.sides,
                p1.lists,
                p1.landed,
                first1,
            )
            &&& first0 <= first1 <= p1.next
            &&& forall|q: int|
                first0 <= q < first1 ==> record_done(p1.sides, #[trigger] p1.lists.0[q])
            &&& y matches Some(x) ==> finished_from(p1.sides, LogOwner::Host(x.j), x.n as int)
            &&& p1.finished_records == if p1.landed.len() == 0 {
                first1
            } else {
                p0.finished_records
            }
        }),
        lists_right(d, p1.host, p1.opened, p1.sides, p1.lists, p1.next),
    ensures
        seen_right(
            d,
            p1.sides,
            p1.lists,
            (p1.finished_records, p1.next),
            (p1.landed.len(), first_waiting(p1.in_flight, p1.next)),
        ),
{
    let (s, l, first0, first1) = (
        p1.sides,
        p1.lists,
        first_waiting(p0.in_flight, p0.next),
        first_waiting(p1.in_flight, p1.next),
    );
    let r = run_of(d, s, l.2);
    reveal(wait_or_read_applied);
    lemma_grew_facts(p0.sides, s);
    lemma_seen_same(p0, s, d);
    lemma_state(p0, d);
    reveal(seen_right);
    assert forall|q: int| p0.finished_records <= q < first1 implies record_seen(
        r,
        s,
        #[trigger] l.0[q],
    ) by {
        if q < first0 {
            assert(record_seen(r, s, p0.lists.0[q]));
        } else {
            lemma_done_seen(d, s, l, l.0[q]);
        }
    }
    assert forall|q: int| 0 <= q < l.1.len() implies seen_from_on(
        r,
        owner_id(s, LogOwner::Host((#[trigger] l.1[q]).j)),
        l.1[q].n as int,
    ) by {
        if q < p0.lists.1.len() {
            assert(l.1[q] == p0.lists.1[q]);
        } else {
            lemma_from_run(d, s, l, LogOwner::Host(l.1[q].j), l.1[q].n as int);
        }
    }
    if p1.landed.len() == 0 && first1 >= 1 {
        let q1 = PathView { finished_records: p0.finished_records, ..p1 };
        assert(all_read(q1, d, s, first1)) by {
            reveal(lists_right);
            reveal(stands);
            reveal(landed_right);
            reveal(all_read);
        }
        lemma_seen_all(q1, d, s, first1);
    }
}

/// **`path_state` after a wait or a read**, from the groups that the call changed.
pub(super) proof fn lemma_state_back<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    x: Option<LoggedHostRead>,
)
    requires
        path_state(p0, d) && wait_or_read_applied(p0, p1, d, x),
        slots_right(
            (p1.opened.1.raw, p1.opened.1.load_plan, p1.shapes()),
            p1.sides,
            p1.lists,
            p1.free,
            (p1.in_flight, p1.busy, p1.landed),
            (p1.depth, p1.next),
            p1.homes.at_open(),
        ),
        seen_right(
            d,
            p1.sides,
            p1.lists,
            (p1.finished_records, p1.next),
            (p1.landed.len(), first_waiting(p1.in_flight, p1.next)),
        ),
        lists_right(d, p1.host, p1.opened, p1.sides, p1.lists, p1.next),
        // The ends of the queues are right too, or the call returned nothing and they are
        // unchanged.
        ends_right(p1.sides, p1.lists.0, p1.ends, (p1.next, first_waiting(p1.in_flight, p1.next)))
            || p1.ends == p0.ends && p1.in_flight == p0.in_flight,
    ensures
        path_state(p1, d),
{
    lemma_ends_back(p0, p1, d, x);
    super::lemma_came_back_ran(p0, p1, d, x);
    reveal(wait_or_read_applied);
    // The handles are unchanged, and so is the queue that the copies use.
    lemma_same_gpus(p0.sides, p1.sides);
    lemma_rows_later(p0, p1, d);
    lemma_names_later(p0, p1, d, x);
    reveal(path_state);
    lemma_graphs_later::<B, K>(p0, p1);
    lemma_replayed_later::<B, K>(p0, p1);
}

} // verus!
