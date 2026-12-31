//! **The table of the host cache slots during one record** (`send`): what preparing the record
//! gives, that a record submitted whole leaves none of the host cache slots that it took, and the
//! table afterwards.
#[cfg(verus_keep_ghost)]
use {
    super::slots::in_flight_tickets::{lemma_facts, path_slots_valid, records_and_reads},
    crate::session::homes::opened::SessionAllocations,
    crate::session::homes::AllocationRange,
    crate::session::path::restored_from_slot::fills_slot,
    crate::session::path::host_cache_slots::host_cache_slots_valid,
    crate::session::path::host_cache_slot_table::*,
    crate::session::path::host_cache_slot_changes::*,
    crate::session::path::groups::*,
    crate::session::path::prepare::{plan_ready, ready_for},
    crate::session::path::send::*,
    crate::session::path::take::host_cache_slots::{
        dev_of, take_has_named_slot, took_named_slots, is_named,
    },
    crate::session::path::take::{take_right, takes_right, took_listed, SlotTake},
    crate::session::path::view::PathView,
    coral_runtime_table_checks::staged_facts::record_open::const_len,
    coral_runtime_runner::runner::event_work::SideIndices,
    coral_runtime_runner::runner::record::between::kept_rest::lemma_kept_left_all,
    coral_runtime_runner::runner::record::last_use::kept_last::{
        lemma_backs_all, lemma_filled_used, lemma_no_back, lemma_work_of_is,
    },
    coral_runtime_runner::runner::record::last_use::{backs_filled, lemma_item_uses},
    coral_runtime_runner::runner::record::{
        kept_good, host_cache_copies_before, record_start, EventWork, TrackedHostCacheSlot,
        LogOwner, TransferSlots,
    },
    coral_runtime_runner::runner::record::between::kept_rest::lemma_kept_part,
    coral_runtime_plugin::plugin::backend::{frame_args, Backend, HostKernel},
    coral_spec::execution::plan_verifier::Deployment,
};
use vstd::prelude::*;

verus! {

/// Each slot that a copy needs is in the table, both as it was before the record and as it is
/// before the runner.
pub(super) proof fn lemma_takes_mapped(
    of: (coral_plan_ir::data::DeploymentData, int),
    homes: (Seq<AllocationRange>, Seq<usize>),
    t: (Seq<SlotTake>, SideIndices, Seq<HostCacheSlot>),
    table: (Seq<HostCacheSlots>, Seq<HostCacheSlots>),
    at: Seq<(int, AllocationRange)>,
)
    requires
        takes_right(of, homes.0, homes.1, t.1, t.0) && took_listed(t.0, at) && t.2.len()
            == t.0.len() && homes_and_fills_same(table.0, table.1),
        forall|j: int|
            0 <= j < at.len() ==> take_has_named_slot(
                t.1,
                table.0,
                t.0[t.0.len() - 1 - j],
                t.2[t.0.len() - 1 - j],
                (#[trigger] at[j]).1,
            ),
    ensures
        required_slots_exist((t.1, table.0, t.0, t.2)) && required_slots_exist(
            (t.1, table.1, t.0, t.2),
        ),
{
    reveal(took_listed);
    reveal(required_slots_exist);
    let (u, v) = ((t.1, table.0, t.0, t.2), (t.1, table.1, t.0, t.2));
    assert forall|m: int| 0 <= m < t.0.len() implies required_slot_exists(
        u,
        #[trigger] t.0[m],
        t.2[m],
    ) && required_slot_exists(v, t.0[m], t.2[m]) by {
        assert(take_right(of, homes.0, homes.1, t.1, t.0[m])) by {
            reveal(takes_right);
        }
        reveal(take_right);
        let j = t.0.len() - 1 - m;
        assert(take_has_named_slot(t.1, table.0, t.0[m], t.2[m], at[j].1));
        assert(table.1[dev_of(t.1, t.0[m])].homes@ == table.0[dev_of(t.1, t.0[m])].homes@);
    }
}

/// The host cache slots that a record took were free.
pub(super) proof fn lemma_took_free<B: Backend>(
    of: (coral_plan_ir::data::DeploymentData, int),
    devs: Seq<B>,
    homes: SessionAllocations,
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    took: Seq<TransferSlots<B>>,
    frames: (
        coral_runtime_plugin::plugin::backend::InvocationFrame,
        coral_runtime_plugin::plugin::backend::InvocationFrame,
    ),
    at: Seq<(int, AllocationRange)>,
)
    requires
        slots_give(of, devs, homes, free, took, frames, at),
    ensures
        took.len() == free.0.len(),
        forall|d: int, j: int|
            0 <= d < took.len() && 0 <= j < took[d].kept@.len() ==> free.0[d].kept@.contains(
                #[trigger] took[d].kept@[j],
            ),
{
    broadcast use vstd::multiset::group_multiset_axioms;

    reveal(slots_give);
    assert forall|d: int, j: int|
        0 <= d < took.len() && 0 <= j < took[d].kept@.len() implies free.0[d].kept@.contains(
        #[trigger] took[d].kept@[j],
    ) by {
        assert(slots_split(free.0[d], free.1[d], took[d]));
        crate::session::path::slots::lists::lemma_part_has(
            free.0[d].kept@,
            took[d].kept@,
            took[d].kept@[j],
        );
    }
}

/// `copies_named` still holds with a table whose slots have the same homes.
proof fn lemma_items_same(t: Names, b: Seq<HostCacheSlots>, ws: Seq<EventWork>)
    requires
        copies_named(t, ws) && required_slots_exist(t) && b.len() == t.1.len() && forall|d: int|
            0 <= d < b.len() ==> (#[trigger] b[d]).homes@ == t.1[d].homes@,
    ensures
        copies_named((t.0, b, t.2, t.3), ws),
{
    let u = (t.0, b, t.2, t.3);
    assert forall|w: EventWork, m: int|
        0 <= m < t.3.len() && #[trigger] is_copy(w, t, m) implies is_copy(w, u, m) by {
        reveal(is_copy);
        assert(required_slot_exists(t, t.2[m], t.3[m])) by {
            reveal(required_slots_exist);
        }
        assert(b[dev_of(t.0, t.2[m])].homes@ == t.1[dev_of(t.0, t.2[m])].homes@);
    }
    reveal(copies_named);
    assert forall|m: int| 0 <= m < u.3.len() implies #[trigger] has_item(ws, u, m) by {
        let i = lemma_copy_of(t, ws, m);
        assert(is_copy(ws[i], u, m));
    }
    assert forall|i: int|
        0 <= i < ws.len() && touches_host_cache_slot(#[trigger] ws[i]) implies has_entry(
        ws[i],
        u,
        u.3.len() as int,
    ) by {
        let m = lemma_entry_of(t, ws, i);
        assert(is_copy(ws[i], u, m));
    }
}

/// The host cache slots that a record took still fit its devices.
pub(super) proof fn lemma_took_good<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    took: Seq<TransferSlots<B>>,
)
    requires
        path_slots_valid(p) && p.sides.live() && took.len() == p.free.len(),
        forall|d: int, j: int|
            0 <= d < took.len() && 0 <= j < took[d].kept@.len() ==> p.free[d].kept@.contains(
                #[trigger] took[d].kept@[j],
            ),
    ensures
        kept_good(p.sides, took, record_start(p.next)),
{
    reveal(slots_right);
    reveal(host_cache_slots_valid);
    lemma_kept_part(p.sides, records_and_reads(p), (p.free, took), record_start(p.next));
}

/// **Each slot that a restore reads was filled by some record**, and carries the evidence of it.
proof fn lemma_named_filled<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    t: (Seq<SlotTake>, SideIndices, Seq<HostCacheSlot>),
    table: Seq<HostCacheSlots>,
    at: Seq<(int, AllocationRange)>,
    took: Seq<TransferSlots<B>>,
    d: int,
    j: int,
)
    requires
        path_slots_valid(p) && p.sides.live() && table_filled(table, (p.lists.0, p.lists.2)),
        took_named_slots::<B>(t.1, table, t.0, t.2, at, took) && took_listed(t.0, at) && took.len()
            == p.free.len() && p.free.len() <= usize::MAX,
        forall|m: int| 0 <= m < t.2.len() ==> (#[trigger] t.2[m]).last_fill is Some,
        0 <= d < took.len() && 0 <= j < took[d].kept@.len() && p.free[d].kept@.contains(
            took[d].kept@[j],
        ),
    ensures
        took[d].kept@[j].filled@ is Some,
{
    let y = took[d].kept@[j];
    reveal(took_named_slots);
    reveal(took_listed);
    assert(is_named::<B>(t.1, table, t.0, t.2, d, y));
    let m = choose|m: int|
        0 <= m < t.0.len() && m < t.2.len() && dev_of(t.1, #[trigger] t.0[m]) == d && B::slot(
            &y.slot,
        ).range == table[d].homes@[t.2[m].slot as int];
    let a = t.0.len() - 1 - m;
    assert(take_has_named_slot(t.1, table, t.0[m], t.2[m], at[a].1));
    let (n, by) = (t.2[m].slot as int, t.2[m].last_fill->Some_0);
    let r = table[d].homes@[n];
    assert(was_last_fill((p.lists.0, p.lists.2), r, by)) by {
        reveal(table_filled);
        assert(table[d].last_fill@[n] == Some(by));
    }
    reveal(was_last_fill);
    let i = choose|i: int| #[trigger] fills_slot(p.lists.0, r.addrs(), (by.0 as int, i));
    let u = (by.0 as int, i);
    lemma_item_uses(p.lists.0, u);
    lemma_work_of_is(p.lists.0, u);
    reveal(slots_right);
    reveal(host_cache_slots_valid);
    lemma_filled_used(p.sides, records_and_reads(p), p.free, d, y, u);
}

/// **What preparing a copy establishes about the host cache slots.**
pub(super) proof fn lemma_copy_made<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    t: (Seq<SlotTake>, SideIndices, Seq<HostCacheSlot>),
    table: (Seq<HostCacheSlots>, Seq<HostCacheSlots>),
    took: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    at: Seq<(int, AllocationRange)>,
)
    requires
        path_slots_valid(p) && p.sides.live() && host_cache_table_right(table.0, p)
            && homes_and_fills_same(table.0, table.1) && table.0.len() > 0,
        took_named_slots::<B>(t.1, table.0, t.0, t.2, at, took) && took_listed(t.0, at)
            && took.len() == p.free.len() && p.free.len() <= usize::MAX,
        forall|d: int, j: int|
            0 <= d < took.len() && 0 <= j < took[d].kept@.len() ==> p.free[d].kept@.contains(
                #[trigger] took[d].kept@[j],
            ),
        copies_named((t.1, table.1, t.0, t.2), ws) && one_copy_direction(t.2)
            && required_slots_exist((t.1, table.1, t.0, t.2)),
        forall|d: usize|
            d < took.len() ==> #[trigger] host_cache_copies_before(ws, d, ws.len() as int)
                == took[d as int].kept@.len(),
    ensures
        host_cache_slots_prepared::<B>(true, t, table, took, ws, at) && all_used(took, ws)
            && backs_filled(took, ws, ws.len() as int),
{
    assert(all_used(took, ws)) by {
        reveal(all_used);
    }
    lemma_items_same((t.1, table.1, t.0, t.2), table.0, ws);
    assert(host_cache_slots_prepared::<B>(true, t, table, took, ws, at)) by {
        reveal(host_cache_slots_prepared);
    }
    if forall|m: int| 0 <= m < t.2.len() ==> (#[trigger] t.2[m]).last_fill is None {
        assert forall|i: int| 0 <= i < ws.len() implies !((
        #[trigger] ws[i]).work is RestoreCopy) by {
            if ws[i].work is RestoreCopy {
                let m = lemma_entry_of((t.1, table.1, t.0, t.2), ws, i);
                reveal(is_copy);
            }
        }
        lemma_no_back(took, ws, ws.len() as int);
    } else {
        reveal(one_copy_direction);
        assert(table_filled(table.0, (p.lists.0, p.lists.2))) by {
            reveal(host_cache_table_right);
        }
        assert forall|d: int, j: int| 0 <= d < took.len() && 0 <= j < took[d].kept@.len() implies (
        #[trigger] took[d].kept@[j]).filled@ is Some by {
            lemma_named_filled(p, t, table.0, at, took, d, j);
        }
        assert forall|i: int| 0 <= i < ws.len() && (#[trigger] ws[i]).work is RestoreCopy implies (
        ws[i].owner matches LogOwner::Device(d) && d < took.len()) by {
            let u = (t.1, table.1, t.0, t.2);
            let m = lemma_entry_of(u, ws, i);
            reveal(is_copy);
            reveal(required_slots_exist);
            assert(required_slot_exists(u, u.2[m], u.3[m]));
            assert(table.1.len() == took.len()) by {
                reveal(host_cache_table_right);
                reveal(table_right);
            }
        }
        lemma_backs_all(took, ws);
    }
}

/// The same for any other record.
pub(super) proof fn lemma_plain_made<B: Backend>(
    t: (Seq<SlotTake>, SideIndices, Seq<HostCacheSlot>),
    table: Seq<HostCacheSlots>,
    took: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    at: Seq<(int, AllocationRange)>,
)
    requires
        no_host_cache_slot(ws) && forall|d: int|
            0 <= d < took.len() ==> (#[trigger] took[d]).kept@.len() == 0,
    ensures
        host_cache_slots_prepared::<B>(false, t, (table, table), took, ws, at) && all_used(took, ws)
            && backs_filled(took, ws, ws.len() as int),
{
    reveal(host_cache_slots_prepared);
    reveal(all_used);
    assert forall|i: int| 0 <= i < ws.len() implies !((#[trigger] ws[i]).work is RestoreCopy) by {
        reveal(no_host_cache_slot);
    }
    lemma_no_back(took, ws, ws.len() as int);
}

/// **A record that was submitted whole returned none of the host cache slots that it took**: the
/// free ones are the same as just before the runner.
pub(super) proof fn lemma_none_left<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w) && w.runner_call.tickets is Some && w.free.len()
            <= usize::MAX,
    ensures
        p1.free.len() == w.free.len(),
        forall|e: int| 0 <= e < w.free.len() ==> (#[trigger] p1.free[e]).kept@ == w.free[e].kept@,
{
    let (h, t) = (w.runner_call, w.runner_call.tickets->Some_0);
    reveal(submitted_record_applied);
    reveal(runner_said);
    reveal(whole_said);
    reveal(rest_back);
    reveal(slots_give);
    reveal(all_used);
    lemma_kept_left_all(h.sides.1, h.slots, (h.record.k, h.record.ws), h.record.placed, t.0);
    assert forall|e: int| 0 <= e < w.free.len() implies (#[trigger] p1.free[e]).kept@
        == w.free[e].kept@ by {
        let u = e as usize;
        let _ = h.slots.1[u as int];
        assert(host_cache_copies_before(h.record.ws, u, h.record.ws.len() as int)
            >= h.slots.0[u as int].kept@.len());
        assert(h.slots.1[e].kept@.len() == 0);
        assert(w.free[e].kept@ + h.slots.1[e].kept@ =~= w.free[e].kept@);
    }
}

/// The table still matches the free lists if only the entries about fills change.
proof fn lemma_rows_noted<B: Backend>(
    a: Seq<HostCacheSlots>,
    b: Seq<HostCacheSlots>,
    free: Seq<TransferSlots<B>>,
)
    requires
        table_right::<B>(a, free) && b.len() == a.len(),
        forall|d: int|
            0 <= d < a.len() ==> (#[trigger] b[d]).homes@ == a[d].homes@ && b[d].nums@ == a[d].nums@
                && b[d].free_index@ == a[d].free_index@ && b[d].last_fill@.len()
                == a[d].last_fill@.len(),
    ensures
        table_right::<B>(b, free),
{
    reveal(table_right);
    assert forall|d: int| 0 <= d < b.len() implies row_right::<B>(
        #[trigger] b[d],
        free[d].kept@,
    ) by {
        assert(row_right::<B>(a[d], free[d].kept@));
        reveal(row_right);
    }
}

/// What the table says about each slot does not depend on where the slot is in the free list.
pub(super) proof fn lemma_same_said(
    a: Seq<HostCacheSlots>,
    b: Seq<HostCacheSlots>,
    l: (
        Seq<coral_runtime_runner::runner::record::kept::InvocationSubmission<'static>>,
        Seq<coral_spec::execution::run::written::SubmittedInvocation>,
    ),
)
    requires
        homes_and_fills_same(a, b) && table_filled(a, l) && slot_ranges_distinct(a),
    ensures
        table_filled(b, l) && slot_ranges_distinct(b),
{
    assert(table_filled(b, l)) by {
        reveal(table_filled);
        assert forall|d: int, n: int| 0 <= d < b.len() && 0 <= n < b[d].last_fill@.len() implies n
            < b[d].homes@.len() && ((#[trigger] b[d].last_fill@[n]) matches Some(by)
            ==> was_last_fill(l, b[d].homes@[n], by)) by {
            assert(b[d].last_fill@ == a[d].last_fill@);
            let _ = a[d].last_fill@[n];
        }
    }
    reveal(slot_ranges_distinct);
    assert forall|d: int, n: int, e: int, m: int|
        0 <= d < b.len() && 0 <= e < b.len() && 0 <= n < b[d].homes@.len() && 0 <= m
            < b[e].homes@.len() && (#[trigger] b[d].homes@[n]).addrs() == (
        #[trigger] b[e].homes@[m]).addrs() implies d == e && n == m by {
        assert(a[d].homes@[n].addrs() == a[e].homes@[m].addrs());
    }
}

/// **The table is still right after a record that is not a copy.**
pub(super) proof fn lemma_host_cache_table_after_step<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    host_cache_slots: Seq<HostCacheSlots>,
)
    requires
        path_state(p0, d) && submitted_record_applied(p0, p1, d, w)
            && w.runner_call.tickets is Some,
        host_cache_table_right(host_cache_slots, p0) && (host_cache_slots.len() > 0
            ==> table_right::<B>(host_cache_slots, p1.free)) && no_host_cache_slot(
            w.runner_call.record.ws,
        ),
    ensures
        host_cache_table_right(host_cache_slots, p1),
{
    reveal(submitted_record_applied);
    reveal(ask_right);
    reveal(host_cache_table_right);
    if host_cache_slots.len() > 0 {
        lemma_table_quiet(
            host_cache_slots,
            (p0.lists.0, p0.lists.2),
            w.runner_call.record,
            sub_of(w.request, w.runner_call.record.frame),
        );
    }
}

/// **After a copy the table is right**: it names this record for the slots that the copy filled,
/// and each slot that it restored had what the named record left there. `table`: before the record,
/// before the runner, and after the record.
pub(super) proof fn lemma_host_cache_table_after_copy<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    t: (Seq<SlotTake>, SideIndices, Seq<HostCacheSlot>),
    table: (Seq<HostCacheSlots>, Seq<HostCacheSlots>, Seq<HostCacheSlots>),
    homes: (Seq<AllocationRange>, Seq<usize>),
)
    requires
        path_state(p0, d) && path_slots_valid(p0) && submitted_record_applied(p0, p1, d, w)
            && w.runner_call.tickets is Some,
        host_cache_table_right(table.0, p0) && (table.1.len() > 0 ==> table_right::<B>(
            table.1,
            p1.free,
        )) && host_cache_slots_prepared::<B>(
            true,
            t,
            (table.0, table.1),
            w.runner_call.slots.0,
            w.runner_call.record.ws,
            w.slot_homes,
        ),
        took_listed(t.0, w.slot_homes) && takes_right(
            (p0.opened.1.raw, w.request.plan),
            homes.0,
            homes.1,
            t.1,
            t.0,
        ),
        filled_by_now(t.1, t.0, t.2, p0.next as u64, t.2.len() as int, table.1, table.2),
    ensures
        host_cache_table_right(table.2, p1) && restored_from_named_slots(
            p1,
            p0.lists.0.len() as int,
            w.request.plan,
            t.2,
        ),
{
    let (x, l, args) = (w.runner_call.record, (p0.lists.0, p0.lists.2), frame_args(w.framed.0));
    let s = sub_of(w.request, x.frame);
    let g = SentCopy {
        slot_context: t,
        slot_homes: w.slot_homes,
        lists_before: l,
        sent_record: x,
        submitted_record: s,
        args,
    };
    lemma_state(p0, d);
    lemma_facts(p0, p1, d, w);
    assert(p0.sides.live() && p1.lists.0 == l.0.push(x) && p1.lists.2 == l.1.push(s) && s.args
        == coral_args(args, w.slot_homes) && p1.opened == p0.opened && p0.next < u64::MAX
        && x.placed.len() == x.ws.len()) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
        reveal(slots_give);
        reveal(runner_said);
        reveal(whole_said);
    }
    assert(l.0.len() == p0.next && l.1.len() == p0.next) by {
        lemma_lists_len(p0, d);
    }
    assert(homes_and_fills_same(table.0, table.1) && took_named_slots::<B>(
        t.1,
        table.0,
        t.0,
        t.2,
        w.slot_homes,
        w.runner_call.slots.0,
    ) && copies_named((t.1, table.0, t.0, t.2), x.ws) && table.0.len() > 0) by {
        reveal(host_cache_slots_prepared);
    }
    assert(table_filled(table.0, l) && slot_ranges_distinct(table.0)) by {
        reveal(host_cache_table_right);
    }
    lemma_same_said(table.0, table.1, l);
    assert(copy_fits_table(g, table.1)) by {
        reveal(took_named_slots);
        reveal(took_listed);
        assert forall|j: int| 0 <= j < w.slot_homes.len() implies take_has_named_slot(
            t.1,
            table.1,
            t.0[t.0.len() - 1 - j],
            t.2[t.0.len() - 1 - j],
            (#[trigger] w.slot_homes[j]).1,
        ) by {
            assert(take_has_named_slot(
                t.1,
                table.0,
                t.0[t.0.len() - 1 - j],
                t.2[t.0.len() - 1 - j],
                w.slot_homes[j].1,
            ));
            let _ = table.1[dev_of(t.1, t.0[t.0.len() - 1 - j])];
        }
        assert forall|a: int, b: int| 0 <= a < b < t.0.len() implies (#[trigger] t.0[a]).buffer != (
        #[trigger] t.0[b]).buffer by {
            reveal(takes_right);
        }
        lemma_takes_mapped(
            (p0.opened.1.raw, w.request.plan),
            homes,
            t,
            (table.0, table.1),
            w.slot_homes,
        );
        lemma_items_same((t.1, table.0, t.0, t.2), table.1, x.ws);
    }
    lemma_table_copied(g, (table.1, table.2), p0.next as u64);
    assert(table_right::<B>(table.2, p1.free)) by {
        reveal(filled_by_now);
        lemma_rows_noted::<B>(table.1, table.2, p1.free);
    }
    assert(host_cache_table_right(table.2, p1)) by {
        reveal(host_cache_table_right);
    }
    lemma_take_lengths((p0.opened.1.raw, w.request.plan), homes, t, table.1, w.slot_homes);
    lemma_sent_back(p1, w.request.plan, g, table.1);
}

/// The slot for a buffer is as long as the buffer.
proof fn lemma_take_lengths(
    of: (coral_plan_ir::data::DeploymentData, int),
    homes: (Seq<AllocationRange>, Seq<usize>),
    t: (Seq<SlotTake>, SideIndices, Seq<HostCacheSlot>),
    table: Seq<HostCacheSlots>,
    at: Seq<(int, AllocationRange)>,
)
    requires
        takes_right(of, homes.0, homes.1, t.1, t.0) && at.len() == t.0.len() && t.2.len()
            == t.0.len(),
        forall|j: int|
            0 <= j < at.len() ==> take_has_named_slot(
                t.1,
                table,
                t.0[t.0.len() - 1 - j],
                t.2[t.0.len() - 1 - j],
                (#[trigger] at[j]).1,
            ),
    ensures
        forall|m: int, n: int|
            0 <= m < t.0.len() && #[trigger] const_len(
                of.0.plans@[of.1].frame,
                (#[trigger] t.0[m]).buffer as int,
                n,
            ) ==> n == range_of_take(t.1, table, t.0, t.2, m).len() && n > 0,
{
    assert forall|m: int, n: int|
        0 <= m < t.0.len() && #[trigger] const_len(
            of.0.plans@[of.1].frame,
            (#[trigger] t.0[m]).buffer as int,
            n,
        ) implies n == range_of_take(t.1, table, t.0, t.2, m).len() && n > 0 by {
        reveal(takes_right);
        reveal(take_right);
        reveal(takes_slot);
        reveal(const_len);
        assert(take_right(of, homes.0, homes.1, t.1, t.0[m]));
        assert(const_len(of.0.plans@[of.1].frame, t.0[m].buffer as int, t.0[m].len as int));
        assert(take_has_named_slot(t.1, table, t.0[m], t.2[m], at[t.0.len() - 1 - m].1));
    }
}

/// The record's arguments with its slots in place.
spec fn coral_args(
    args: coral_spec::execution::memory::Args,
    at: Seq<(int, AllocationRange)>,
) -> coral_spec::execution::memory::Args {
    crate::session::homes::slots::args_with_slots(args, at)
}

/// A live path has a record for each number below `next`.
proof fn lemma_lists_len<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d) && p.sides.live(),
    ensures
        p.lists.0.len() == p.next && p.lists.2.len() == p.next,
{
    reveal(path_state);
    reveal(lists_right);
    reveal(coral_runtime_runner::runner::record::listed::listed);
    reveal(coral_runtime_runner::runner::record::listed::subs_fit);
}

} // verus!
