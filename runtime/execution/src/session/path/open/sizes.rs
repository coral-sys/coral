//! **What is refused before a device is asked for anything**: the slots that each plan's records
//! take, the number needed of each kind, the homes that the caller proposes, and the caches. Each
//! check states its result in the terms of the path's groups.
//!
//! **The number of slots**: for each of `depth` submissions the runs of a table update and the most
//! that a record of any plan takes, except the load plan and the plans that copy; and once the
//! load's own (`groups::slots_enough`). The groups count an update's slots on every GPU, so a GPU
//! without a copy of the table has them too, on its home row. With several tables the count is the
//! sum over the tables, since one submission may update each of them.
use super::refusal::PathRefused;
use crate::session::homes::kept::Ragged;
use crate::session::homes::opened::AllocationRangesRefusal;
use crate::session::path::place::{is_host_row, AllocationRangeRequest};
use crate::session::path::table_slots::SlotCountInputs;
use crate::session::path::take::retire::none_takes;
use crate::session::path::take::{PlanTakes, SlotTake};
use crate::session::homes::slots::check_alone_first;
use crate::session::opened_ok::OpenCtx;
use crate::session::opened_plans::OpenedPlans;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::record_open::find_const_len;
use coral_runtime_table_checks::staged_facts::table_open::UpdatePlan;
use coral_runtime_table_checks::staged_facts::table_runs::RUNS_MOST;
use coral_runtime_runner::host_units::PlanRead;
use coral_runtime_runner::runner::plan_events::sources::PlanSources;
use coral_runtime_runner::runner::plan_events::{Doing, PlanEvent, PlanEvents, PlanOwner};
use coral_runtime_session_tables::ids::StoreShape;
use coral_plan_ir::data::DeploymentData;
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::caches_listed;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::fresh::lemma_opened_len,
    super::memory::needs_listed,
    crate::session::homes::opened::host_row,
    crate::session::homes::pools::pools_den,
    crate::session::homes::slots::alone_first,
    crate::session::names::plan_takes::copies_plan,
    crate::session::opened_ok::{lemma_copies_plan, lemma_load_copies_none, opened_ok},
    crate::session::path::groups::{
        copies_slot, max_submission_slots, plan_slot_count, pools_sized, pools_whole, takes_slot,
    },
    crate::session::path::table_slots::{
        lemma_some_table, lemma_table_more, is_partial_run_len, sizes_are, table_update_slot_count,
        all_tables_slot_count,
    },
    crate::session::path::take::retire::load_alone,
    crate::session::path::take::{kind_count, of_kind, take_asked, takes_asked},
    coral_runtime_table_checks::staged_facts::record_open::const_len,
    coral_runtime_table_checks::staged_facts::table_open::{
        has_length, update_opened, updates_opened,
    },
    coral_runtime_table_checks::staged_facts::table_runs::slot_rows,
    coral_runtime_runner::runner::plan_events::listed::{lemma_copy_entered, lemma_entry_copies},
    coral_runtime_runner::runner::plan_events::sources::{lemma_sources_take, sources_match},
    coral_runtime_runner::runner::plan_events::{events_match, pairs_ok},
    coral_runtime_runner::runner::plan_meet::reads::reads_have_own_hosts,
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_devices::copy::copies_ok,
    vstd::arithmetic::mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_strictly_positive,
    },
};

verus! {

// ---------------------------------------------------------------- What the checks give
/// The plans, the load plan's index, and the shape (rows, entries per row) of each block table, as
/// the groups take them.
pub(super) type PlansAt = SlotCountInputs;

/// Slots of one kind, and the number of them.
pub(super) struct SlotNeed {
    pub(super) slot: SlotTake,
    pub(super) count: usize,
}

/// The number of slots of `n` bytes that the needs ask for on the GPU of row `x`.
pub(super) open spec fn needs_count(needs: Seq<SlotNeed>, x: u64, n: int, back: bool) -> nat
    decreases needs.len(),
{
    if needs.len() == 0 {
        0
    } else {
        needs_count(needs.drop_last(), x, n, back) + if of_kind(needs.last().slot, x, n, back) {
            needs.last().count as nat
        } else {
            0
        }
    }
}

/// `enough_for`, for the needs. `of` is as in `slots_right`; `key` is the row of a GPU, a length
/// and the plan of a token record.
#[verifier::opaque]
pub(super) open spec fn kind_enough(
    of: PlansAt,
    needs: Seq<SlotNeed>,
    depth: nat,
    key: (u64, int, int),
) -> bool {
    let (x, n, q) = key;
    &&& needs_count(needs, x, n, false) >= depth * max_submission_slots(of, q, x, n, false)
        + plan_slot_count(of.0, of.1, x, n, false)
    &&& needs_count(needs, x, n, true) >= (depth + 1) * max_submission_slots(of, q, x, n, true)
}

/// **The needs are enough on every GPU of `gpus`**, each lies on the host where every plan
/// has such a buffer, and none has length zero.
#[verifier::opaque]
pub(super) open spec fn needs_enough(
    of: PlansAt,
    needs: Seq<SlotNeed>,
    depth: nat,
    gpus: Seq<u64>,
) -> bool {
    &&& forall|g: int, n: int, q: int|
        0 <= g < gpus.len() && 0 <= q < of.0.plans@.len() && q != of.1 ==> #[trigger] kind_enough(
            of,
            needs,
            depth,
            (gpus[g], n, q),
        )
    &&& forall|i: int| 0 <= i < needs.len() ==> need_placed(of.0, (#[trigger] needs[i]).slot)
    &&& !copies_plan(of.0, of.1)
}

/// Row `x` of the device table is a GPU.
pub(super) open spec fn on_gpu(raw: DeploymentData, x: u64) -> bool {
    x < raw.devices@.len() && !host_row(raw, x)
}

/// Every home, and every slot that a plan takes, is on a GPU of the device table, so startup never
/// asks a row that has no handle.
#[verifier::opaque]
pub(super) open spec fn asked_of_gpus(
    raw: DeploymentData,
    homes: Seq<AllocationRangeRequest>,
    needs: Seq<SlotNeed>,
) -> bool {
    &&& forall|h: int| 0 <= h < homes.len() ==> on_gpu(raw, (#[trigger] homes[h]).device)
    &&& forall|i: int| 0 <= i < needs.len() ==> on_gpu(raw, (#[trigger] needs[i]).slot.gpu)
}

/// `t` has at least one byte and lies on a host, and every buffer that a plan puts in a slot
/// of its GPU, length and direction is on that host, except for the plans that copy.
#[verifier::opaque]
pub(super) open spec fn need_placed(raw: DeploymentData, t: SlotTake) -> bool {
    &&& t.len > 0 && host_row(raw, t.host)
    &&& forall|q: int, b: int|
        0 <= q < raw.plans@.len() && !copies_plan(raw, q) && #[trigger] takes_slot(
            raw,
            q,
            t.gpu,
            t.len as int,
            t.is_outbox,
            b,
        ) ==> raw.plans@[q].frame.allocs@[raw.plans@[q].frame.buffers@[b].alloc as int].device
            == t.host
}

/// The needs include slots of `n` bytes on the GPU of row `x`.
pub(super) open spec fn has_need(needs: Seq<SlotNeed>, x: u64, n: int, back: bool) -> bool {
    exists|i: int| 0 <= i < needs.len() && of_kind((#[trigger] needs[i]).slot, x, n, back)
}

/// The number of slots of `n` bytes that `depth` submissions with token plan `q` may take on the
/// GPU of row `x`: the bounds of `kind_enough`.
#[verifier::opaque]
pub(super) open spec fn slot_count_bound(
    of: PlansAt,
    depth: nat,
    q: int,
    x: u64,
    n: int,
    back: bool,
) -> nat {
    if back {
        (depth + 1) * max_submission_slots(of, q, x, n, true)
    } else {
        depth * max_submission_slots(of, q, x, n, false) + plan_slot_count(of.0, of.1, x, n, false)
    }
}

/// `need` alone is enough for its kind, whichever plan the token records have.
#[verifier::opaque]
pub(super) open spec fn need_covers_bound(of: PlansAt, depth: nat, need: SlotNeed) -> bool {
    forall|q: int|
        0 <= q < of.0.plans@.len() && q != of.1 ==> need.count >= #[trigger] slot_count_bound(
            of,
            depth,
            q,
            need.slot.gpu,
            need.slot.len as int,
            need.slot.is_outbox,
        )
}

/// **The needs of the plans** (`needs_of`): every kind of slot that a plan takes is present, and
/// each need is enough for its kind, including the slots of a table update. Still missing are the
/// update's slots on a GPU where no plan takes a slot of that length (`with_table_slots`).
#[verifier::opaque]
pub(super) open spec fn plans_counted(of: PlansAt, needs: Seq<SlotNeed>, depth: nat) -> bool {
    &&& forall|i: int|
        0 <= i < needs.len() ==> need_placed(of.0, (#[trigger] needs[i]).slot) && need_covers_bound(
            of,
            depth,
            needs[i],
        )
    &&& forall|q: int, x: u64, n: int, back: bool, b: int|
        0 <= q < of.0.plans@.len() && !copies_plan(of.0, q) && #[trigger] takes_slot(
            of.0,
            q,
            x,
            n,
            back,
            b,
        ) ==> has_need(needs, x, n, back)
    &&& !copies_plan(of.0, of.1)
}

/// `copying` says for each plan whether it copies between the GPU and the host's memory. The
/// records of such a plan take host cache slots by name, and none of the slots counted here. The
/// load plan is not one of them.
#[verifier::opaque]
pub(super) open spec fn copying_are(copying: Seq<bool>, of: PlansAt) -> bool {
    &&& copying.len() == of.0.plans@.len() && !copies_plan(of.0, of.1)
    &&& forall|q: int| 0 <= q < copying.len() ==> #[trigger] copying[q] == copies_plan(of.0, q)
}

/// Which of the opened plans copy. The load plan does not: verified startup refused a load plan
/// that would (`lemma_load_copies_none`).
pub(super) fn copying_of<B: Backend, K: HostKernel<B>>(
    d: &DeploymentData,
    o: &OpenedPlans<K::Unit>,
    at: Ghost<(OpenCtx, K)>,
    of: Ghost<PlansAt>,
) -> (r: Vec<bool>)
    requires
        opened_ok::<B, K>(*o, at@.0, at@.1) && at@.0.raw == *d && of@.0 == *d && of@.1
            == at@.0.load_plan,
    ensures
        copying_are(r@, of@),
{
    let mut r: Vec<bool> = Vec::with_capacity(d.plans.len());
    let mut q: usize = 0;
    proof {
        lemma_opened_len::<B, K>(*o, at@.0, at@.1);
        lemma_load_copies_none::<B, K>(*o, at@.0, at@.1);
    }
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() == o.spec_plans().len() && r@.len() == q,
            opened_ok::<B, K>(*o, at@.0, at@.1) && at@.0.raw == *d && of@.0 == *d && of@.1
                == at@.0.load_plan,
            !copies_plan(of@.0, of@.1) && forall|p: int|
                0 <= p < q ==> #[trigger] r@[p] == copies_plan(of@.0, p),
        decreases d.plans@.len() - q,
    {
        proof {
            lemma_copies_plan::<B, K>(*o, at@.0, at@.1, q as int);
        }
        r.push(matches!(o.plan(q).plan_invocation_kind(), InvocationKind::Copies));
        q += 1;
    }
    proof {
        reveal(copying_are);
    }
    r
}

/// `update` holds the update plans of each table, and `sizes` its rows and the entries per row, as
/// in `shapes`.
#[verifier::opaque]
pub(super) open spec fn update_fits(
    raw: DeploymentData,
    update: Ragged<UpdatePlan>,
    sizes: Seq<(usize, usize)>,
    shapes: Seq<(int, int)>,
) -> bool {
    &&& update@.len() == shapes.len() && sizes.len() == shapes.len()
    &&& forall|t: int|
        0 <= t < shapes.len() ==> #[trigger] shapes[t] == (sizes[t].0 as int, sizes[t].1 as int)
            && updates_opened(raw, update@[t], shapes[t].0, shapes[t].1)
}

/// `takes` lists the slots of each plan.
pub(super) open spec fn takes_listed(raw: DeploymentData, takes: Seq<PlanTakes>) -> bool {
    takes.len() == raw.plans@.len() && forall|q: int|
        0 <= q < takes.len() ==> takes_asked((raw, q), (#[trigger] takes[q]).takes@)
}

/// `ev` is an event of plan `q` in the device table's row that `events_match` gives it.
pub(super) open spec fn event_listed(d: DeploymentData, q: int, ev: PlanEvent) -> bool {
    exists|xs: Seq<PlanRead>, evs: Seq<PlanEvent>| #[trigger]
        events_match(d, q, xs, evs) && evs.contains(ev)
}

// ---------------------------------------------------------------- The slots of a plan
/// `t` is the slot of event `ev`: on its device, of its buffer.
spec fn slot_of(ev: PlanEvent, t: SlotTake) -> bool {
    ev.owner == PlanOwner::Device(t.gpu) && if t.is_outbox {
        ev.doing == Doing::Read { buffer: t.buffer }
    } else {
        ev.doing matches Doing::Upload { buffer, .. } && buffer == t.buffer
    }
}

/// The direction of event `ev`: a copy to the GPU or, if `read`, to the host.
// verus-lint: allow(no-new-open-spec): one case of an enum
spec fn is_way(ev: PlanEvent, read: bool) -> bool {
    if read {
        ev.doing is Read
    } else {
        ev.doing is Upload
    }
}

/// `ks` lists copies between a GPU and the host by their index in the event list. It has every
/// upload among the first `up` events and every readback among the first `back`. The copy of a
/// restore is one of them, though no staging slot is filled for it.
#[verifier::opaque]
spec fn copies_listed_below(evs: Seq<PlanEvent>, ks: Seq<usize>, up: int, back: int) -> bool {
    &&& forall|i: int|
        0 <= i < ks.len() ==> (#[trigger] ks[i]) < evs.len() && (evs[ks[i] as int].doing is Upload
            || evs[ks[i] as int].doing is Read)
    &&& forall|k: int|
        0 <= k < up && (#[trigger] evs[k]).doing is Upload ==> ks.contains(k as usize)
    &&& forall|k: int|
        0 <= k < back && (#[trigger] evs[k]).doing is Read ==> ks.contains(k as usize)
}

/// The indices of all those copies, the uploads first.
fn copies_of(evs: &PlanEvents) -> (ks: Vec<usize>)
    ensures
        copies_listed_below(evs.events@, ks@, evs.events@.len() as int, evs.events@.len() as int),
{
    let mut ks: Vec<usize> = Vec::new();
    let n = evs.events.len();
    assert(copies_listed_below(evs.events@, ks@, 0, 0)) by {
        reveal(copies_listed_below);
    }
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n == evs.events@.len() && copies_listed_below(evs.events@, ks@, k as int, 0),
        decreases n - k,
    {
        let ghost was = ks@;
        if let Doing::Upload { .. } = evs.events[k].doing {
            ks.push(k);
        }
        proof {
            lemma_copies_more(evs.events@, was, ks@, (k as int, 0), false);
        }
        k += 1;
    }
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n == evs.events@.len() && copies_listed_below(
                evs.events@,
                ks@,
                n as int,
                k as int,
            ),
        decreases n - k,
    {
        let ghost was = ks@;
        if let Doing::Read { .. } = evs.events[k].doing {
            ks.push(k);
        }
        proof {
            lemma_copies_more(evs.events@, was, ks@, (n as int, k as int), true);
        }
        k += 1;
    }
    ks
}

/// `copies_listed_below` after one more event, for the uploads or, if `read`, for the readbacks.
proof fn lemma_copies_more(
    evs: Seq<PlanEvent>,
    was: Seq<usize>,
    now: Seq<usize>,
    at: (int, int),
    read: bool,
)
    requires
        copies_listed_below(evs, was, at.0, at.1),
        ({
            let k = if read {
                at.1
            } else {
                at.0
            };
            0 <= k < evs.len() <= usize::MAX && now == if is_way(evs[k], read) {
                was.push(k as usize)
            } else {
                was
            }
        }),
    ensures
        copies_listed_below(
            evs,
            now,
            if read {
                at.0
            } else {
                at.0 + 1
            },
            if read {
                at.1 + 1
            } else {
                at.1
            },
        ),
{
    reveal(copies_listed_below);
    let k = if read {
        at.1
    } else {
        at.0
    };
    if is_way(evs[k], read) {
        assert(now[was.len() as int] == k as usize);
    }
    assert forall|x: usize| was.contains(x) implies #[trigger] now.contains(x) by {
        let i = choose|i: int| 0 <= i < was.len() && was[i] == x;
        assert(now[i] == x);
    }
}

/// `ts` holds the slots of the first of the copies `ks`, each belonging to its event.
#[verifier::opaque]
spec fn required_slots_of_copies(
    of: (DeploymentData, int),
    evs: Seq<PlanEvent>,
    ks: Seq<usize>,
    ts: Seq<SlotTake>,
) -> bool {
    &&& forall|i: int|
        0 <= i < ts.len() ==> take_asked(of, #[trigger] ts[i]) && ts[i].is_outbox == (
        evs[ks[i] as int].doing is Read) && slot_of(evs[ks[i] as int], ts[i])
    &&& forall|i: int, j: int|
        0 <= i < j < ts.len() ==> (#[trigger] ts[i]).buffer != (#[trigger] ts[j]).buffer
}

/// What verified startup found about the events of plan `q`, as far as its slots need it.
#[verifier::opaque]
spec fn events_right(
    raw: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    evs: Seq<PlanEvent>,
    from: PlanSources,
) -> bool {
    &&& 0 <= q < raw.plans@.len() && input_bounds_ok(raw) && copies_ok(raw)
    &&& events_match(raw, q, xs, evs) && pairs_ok(evs) && reads_have_own_hosts(raw, q, xs)
        && evs.len() <= usize::MAX
    &&& exists|bufs: Seq<u64>| #[trigger] sources_match(raw, q, bufs, evs, from)
}

/// The list that contains `ev`, and its index there.
proof fn lemma_event_from(d: DeploymentData, q: int, ev: PlanEvent) -> (r: (
    Seq<PlanRead>,
    Seq<PlanEvent>,
    int,
))
    requires
        event_listed(d, q, ev),
    ensures
        events_match(d, q, r.0, r.1) && 0 <= r.2 < r.1.len() && r.1[r.2] == ev,
{
    let (xs, evs) = choose|xs: Seq<PlanRead>, evs: Seq<PlanEvent>| #[trigger]
        events_match(d, q, xs, evs) && evs.contains(ev);
    (xs, evs, choose|i: int| 0 <= i < evs.len() && evs[i] == ev)
}

/// **The slots of all the copies are all the slots of the plan**: each copy that puts a buffer in a
/// slot has an entry in `ks`, and that entry has its slot in `ts`.
proof fn lemma_takes_whole(
    of: (DeploymentData, int),
    xs: Seq<PlanRead>,
    evs: Seq<PlanEvent>,
    from: PlanSources,
    ks: Seq<usize>,
    ts: Seq<SlotTake>,
)
    requires
        events_right(of.0, of.1, xs, evs, from) && copies_listed_below(
            evs,
            ks,
            evs.len() as int,
            evs.len() as int,
        ) && required_slots_of_copies(of, evs, ks, ts),
        ts.len() == ks.len(),
    ensures
        takes_asked(of, ts),
{
    let (raw, q) = of;
    reveal(events_right);
    reveal(copies_listed_below);
    reveal(required_slots_of_copies);
    assert forall|x: u64, n: int, back: bool, b: int| #[trigger]
        takes_slot(raw, q, x, n, back, b) implies exists|i: int|
        0 <= i < ts.len() && (#[trigger] ts[i]).buffer == b && of_kind(ts[i], x, n, back) by {
        reveal(takes_slot);
        reveal(const_len);
        assert(raw.plans@[q].frame.buffers.len() == raw.plans@[q].frame.buffers@.len());
        let (u, j) = choose|u: int, j: int| #[trigger] copies_slot(raw, q, x, b, back, u, j);
        let k = lemma_copy_entered(raw, q, xs, evs, (u, j), (x, b as u64, back));
        assert(is_way(evs[k], back));
        assert(ks.contains(k as usize));
        let i = choose|i: int| 0 <= i < ks.len() && ks[i] == k as usize;
        assert(take_asked(of, ts[i]) && slot_of(evs[k], ts[i]));
        reveal(take_asked);
        assert(ts[i].buffer == b && of_kind(ts[i], x, n, back));
    }
    reveal(takes_asked);
}

/// If the list has no outbox, no event reads back.
proof fn lemma_none_reads(
    of: (DeploymentData, int),
    xs: Seq<PlanRead>,
    evs: Seq<PlanEvent>,
    from: PlanSources,
)
    requires
        events_right(of.0, of.1, xs, evs, from) && from.outboxes@.len() == 0,
    ensures
        forall|k: int| 0 <= k < evs.len() ==> !((#[trigger] evs[k]).doing is Read),
{
    reveal(events_right);
    let bufs = choose|bufs: Seq<u64>| #[trigger] sources_match(of.0, of.1, bufs, evs, from);
    lemma_sources_take(of.0, of.1, bufs, evs, from);
}

// ---------------------------------------------------------------- Counts
/// The numbers below `m` that satisfy `p` are listed once each.
proof fn lemma_below(m: nat, p: spec_fn(int) -> bool)
    ensures
        ({
            let l = Seq::new(m, |b: int| b).filter(p);
            l.no_duplicates() && forall|b: int| #[trigger] l.contains(b) ==> 0 <= b < m && p(b)
        }),
    decreases m,
{
    reveal(Seq::filter);
    let s = Seq::new(m, |b: int| b);
    if m > 0 {
        let less = Seq::new((m - 1) as nat, |b: int| b);
        assert(s.drop_last() =~= less && s.last() == m - 1);
        lemma_below((m - 1) as nat, p);
        let (l, a) = (s.filter(p), less.filter(p));
        assert(l == if p(m - 1) {
            a.push(m - 1)
        } else {
            a
        });
        assert forall|b: int| #[trigger] l.contains(b) implies 0 <= b < m && p(b) by {
            let i = choose|i: int| 0 <= i < l.len() && l[i] == b;
            if i < a.len() {
                assert(a[i] == b && a.contains(b));
            }
        }
        assert forall|i: int, j: int| 0 <= i < l.len() && 0 <= j < l.len() && i != j implies l[i]
            != l[j] by {
            if i < a.len() {
                assert(a.contains(a[i]));
            }
            if j < a.len() {
                assert(a.contains(a[j]));
            }
        }
    }
}

/// If each buffer of `s` has a slot of one kind in `ts`, there are at most as many buffers as slots
/// of that kind.
proof fn lemma_count_covers(s: Set<int>, ts: Seq<SlotTake>, x: u64, n: int, back: bool)
    requires
        forall|b: int| #[trigger]
            s.contains(b) ==> exists|i: int|
                0 <= i < ts.len() && (#[trigger] ts[i]).buffer == b && of_kind(ts[i], x, n, back),
    ensures
        s.len() <= kind_count(ts, x, n, back),
    decreases ts.len(),
{
    reveal(kind_count);
    if ts.len() == 0 {
        assert(s =~= Set::<int>::empty());
    } else {
        let (less, t) = (ts.drop_last(), ts.last());
        let r = if of_kind(t, x, n, back) {
            s.remove(t.buffer as int)
        } else {
            s
        };
        assert forall|b: int| #[trigger] r.contains(b) implies exists|i: int|
            0 <= i < less.len() && (#[trigger] less[i]).buffer == b && of_kind(
                less[i],
                x,
                n,
                back,
            ) by {
            assert(s.contains(b));
            let i = choose|i: int|
                0 <= i < ts.len() && (#[trigger] ts[i]).buffer == b && of_kind(ts[i], x, n, back);
            assert(i < less.len());
            assert(less[i] == ts[i]);
        }
        lemma_count_covers(r, less, x, n, back);
    }
}

/// **A plan has at most as many slots of one kind as `ts` lists of that kind.**
pub(super) proof fn lemma_slots_counted(
    of: (DeploymentData, int),
    ts: Seq<SlotTake>,
    x: u64,
    n: int,
    back: bool,
)
    requires
        takes_asked(of, ts),
    ensures
        plan_slot_count(of.0, of.1, x, n, back) <= kind_count(ts, x, n, back),
{
    reveal(takes_asked);
    let m = of.0.plans@[of.1].frame.buffers@.len();
    let p = |b: int| takes_slot(of.0, of.1, x, n, back, b);
    let l = Seq::new(m, |b: int| b).filter(p);
    lemma_below(m, p);
    l.unique_seq_to_set();
    assert forall|b: int| #[trigger] l.to_set().contains(b) implies exists|i: int|
        0 <= i < ts.len() && (#[trigger] ts[i]).buffer == b && of_kind(ts[i], x, n, back) by {
        assert(l.contains(b));
        assert(takes_slot(of.0, of.1, x, n, back, b));
    }
    lemma_count_covers(l.to_set(), ts, x, n, back);
}

/// If no buffer of a plan takes a slot of a kind, the plan's count for that kind is zero.
proof fn lemma_no_slot(raw: DeploymentData, q: int, x: u64, n: int, back: bool)
    requires
        forall|b: int| !#[trigger] takes_slot(raw, q, x, n, back, b),
    ensures
        plan_slot_count(raw, q, x, n, back) == 0,
{
    let p = |b: int| takes_slot(raw, q, x, n, back, b);
    let l = Seq::new(raw.plans@[q].frame.buffers@.len(), |b: int| b).filter(p);
    lemma_below(raw.plans@[q].frame.buffers@.len(), p);
    if l.len() > 0 {
        assert(l.contains(l[0]));
        assert(p(l[0]));
    }
}

/// The count of a single need is at most the count of all needs of its kind.
proof fn lemma_one_need(needs: Seq<SlotNeed>, i: int, x: u64, n: int, back: bool)
    requires
        0 <= i < needs.len() && of_kind(needs[i].slot, x, n, back),
    ensures
        needs_count(needs, x, n, back) >= needs[i].count,
    decreases needs.len(),
{
    if i < needs.len() - 1 {
        assert(needs.drop_last()[i] == needs[i]);
        lemma_one_need(needs.drop_last(), i, x, n, back);
    }
}

/// The count that `most_used` computes is enough for its kind. `c`: the slots of a submission's
/// table runs, the most that a plan takes, and those of the load.
proof fn lemma_most_full(
    of: PlansAt,
    depth: nat,
    takes: Seq<PlanTakes>,
    need: SlotNeed,
    c: (nat, nat, nat),
)
    requires
        takes_listed(of.0, takes) && 0 <= of.1 < takes.len(),
        ({
            let t = need.slot;
            &&& forall|q: int|
                0 <= q < takes.len() && q != of.1 && !copies_plan(of.0, q) ==> kind_count(
                    (#[trigger] takes[q]).takes@,
                    t.gpu,
                    t.len as int,
                    t.is_outbox,
                ) <= c.1
            &&& kind_count(takes[of.1].takes@, t.gpu, t.len as int, t.is_outbox) <= c.2
            &&& all_tables_slot_count(of.2, t.len as int) <= c.0
            &&& need.count == if t.is_outbox {
                (depth + 1) * c.1
            } else {
                depth * (c.0 + c.1) + c.2
            }
        }),
    ensures
        need_covers_bound(of, depth, need),
{
    let t = need.slot;
    let (x, n) = (t.gpu, t.len as int);
    reveal(need_covers_bound);
    assert forall|q: int| 0 <= q < of.0.plans@.len() && q != of.1 implies need.count
        >= #[trigger] slot_count_bound(of, depth, q, x, n, t.is_outbox) by {
        reveal(slot_count_bound);
        reveal(max_submission_slots);
        assert(takes_asked((of.0, q), takes[q].takes@) && takes_asked(
            (of.0, of.1),
            takes[of.1].takes@,
        ));
        lemma_slots_counted((of.0, q), takes[q].takes@, x, n, t.is_outbox);
        lemma_slots_counted((of.0, of.1), takes[of.1].takes@, x, n, t.is_outbox);
        let g = max_submission_slots(of, q, x, n, t.is_outbox);
        if t.is_outbox {
            lemma_mul_inequality(g as int, c.1 as int, (depth + 1) as int);
            lemma_mul_is_commutative(g as int, (depth + 1) as int);
            lemma_mul_is_commutative(c.1 as int, (depth + 1) as int);
        } else {
            lemma_mul_inequality(g as int, (c.0 + c.1) as int, depth as int);
            lemma_mul_is_commutative(g as int, depth as int);
            lemma_mul_is_commutative((c.0 + c.1) as int, depth as int);
        }
    }
}

/// The entry of `ts` for a buffer that takes a slot.
proof fn lemma_take_at(
    raw: DeploymentData,
    q: int,
    ts: Seq<SlotTake>,
    key: (u64, int, bool),
    b: int,
) -> (i: int)
    requires
        takes_asked((raw, q), ts) && takes_slot(raw, q, key.0, key.1, key.2, b),
    ensures
        0 <= i < ts.len() && ts[i].buffer == b && of_kind(ts[i], key.0, key.1, key.2) && take_asked(
            (raw, q),
            ts[i],
        ),
{
    reveal(takes_asked);
    let of = (raw, q);
    let (x, n, back) = key;
    assert(takes_slot(of.0, of.1, x, n, back, b));
    choose|i: int| 0 <= i < ts.len() && (#[trigger] ts[i]).buffer == b && of_kind(ts[i], x, n, back)
}

/// A slot that plan `q` takes lies on the host where every plan has such a buffer.
proof fn lemma_take_placed(of: PlansAt, takes: Seq<PlanTakes>, copying: Seq<bool>, q: int, i: int)
    requires
        takes_listed(of.0, takes) && 0 <= q < takes.len() && 0 <= i < takes[q].takes@.len(),
        copying_are(copying, of) && slot_kind_has_one_host(takes, copying, takes[q].takes@[i]),
    ensures
        need_placed(of.0, takes[q].takes@[i]) && on_gpu(of.0, takes[q].takes@[i].gpu),
{
    let (raw, t) = (of.0, takes[q].takes@[i]);
    reveal(copying_are);
    reveal(need_placed);
    reveal(takes_asked);
    assert(takes_asked((raw, q), takes[q].takes@));
    assert(take_asked((raw, q), t));
    assert(on_gpu(raw, t.gpu)) by {
        reveal(take_asked);
    }
    assert forall|q2: int, b: int|
        0 <= q2 < raw.plans@.len() && !copies_plan(raw, q2) && #[trigger] takes_slot(
            raw,
            q2,
            t.gpu,
            t.len as int,
            t.is_outbox,
            b,
        ) implies raw.plans@[q2].frame.allocs@[raw.plans@[q2].frame.buffers@[b].alloc as int].device
        == t.host by {
        let ts = takes[q2].takes@;
        assert(takes_asked((raw, q2), ts));
        let i2 = lemma_take_at(raw, q2, ts, (t.gpu, t.len as int, t.is_outbox), b);
        reveal(slot_kind_has_one_host);
        assert(slots_share_host(t, takes[q2].takes@[i2]));
        assert(take_asked((raw, q2), ts[i2]));
        reveal(take_asked);
    }
    reveal(take_asked);
}

/// `plans_counted`, if every slot that a plan takes has a need of its kind.
proof fn lemma_plans_counted(of: PlansAt, takes: Seq<PlanTakes>, needs: Seq<SlotNeed>, depth: nat)
    requires
        takes_listed(of.0, takes) && !copies_plan(of.0, of.1),
        forall|i: int|
            0 <= i < needs.len() ==> need_placed(of.0, (#[trigger] needs[i]).slot)
                && need_covers_bound(of, depth, needs[i]),
        forall|q: int, i: int|
            0 <= q < takes.len() && !copies_plan(of.0, q) && 0 <= i < takes[q].takes@.len()
                ==> has_slot_kind(needs, #[trigger] takes[q].takes@[i]),
    ensures
        plans_counted(of, needs, depth),
{
    reveal(plans_counted);
    assert forall|q: int, x: u64, n: int, back: bool, b: int|
        0 <= q < of.0.plans@.len() && !copies_plan(of.0, q) && #[trigger] takes_slot(
            of.0,
            q,
            x,
            n,
            back,
            b,
        ) implies has_need(needs, x, n, back) by {
        let ts = takes[q].takes@;
        assert(takes_asked((of.0, q), ts));
        let i = lemma_take_at(of.0, q, ts, (x, n, back), b);
        assert(has_slot_kind(needs, takes[q].takes@[i]));
    }
}

/// The needs include slots of the kind of `t`.
spec fn has_slot_kind(needs: Seq<SlotNeed>, t: SlotTake) -> bool {
    has_need(needs, t.gpu, t.len as int, t.is_outbox)
}

/// Adding a need removes no kind of slot.
proof fn lemma_need_more(needs: Seq<SlotNeed>, y: SlotNeed)
    ensures
        forall|x: u64, n: int, back: bool| #[trigger]
            has_need(needs, x, n, back) ==> has_need(needs.push(y), x, n, back),
        has_slot_kind(needs.push(y), y.slot),
{
    let more = needs.push(y);
    assert forall|x: u64, n: int, back: bool| #[trigger]
        has_need(needs, x, n, back) implies has_need(more, x, n, back) by {
        let i = choose|i: int|
            0 <= i < needs.len() && of_kind((#[trigger] needs[i]).slot, x, n, back);
        assert(more[i] == needs[i]);
    }
    assert(more[needs.len() as int] == y);
}

/// **An update's slots of a length that no plan takes**: there only the update's own count is
/// needed.
proof fn lemma_table_need(of: PlansAt, needs: Seq<SlotNeed>, depth: nat, y: SlotNeed, runs: nat)
    requires
        plans_counted(of, needs, depth) && !has_slot_kind(needs, y.slot),
        !y.slot.is_outbox && y.slot.len > 0 && host_row(of.0, y.slot.host),
        0 <= of.1 < of.0.plans@.len(),
        all_tables_slot_count(of.2, y.slot.len as int) <= runs && y.count == depth * runs,
    ensures
        plans_counted(of, needs.push(y), depth),
{
    let (x, n) = (y.slot.gpu, y.slot.len as int);
    reveal(plans_counted);
    assert(need_placed(of.0, y.slot)) by {
        reveal(need_placed);
    }
    assert(need_covers_bound(of, depth, y)) by {
        reveal(need_covers_bound);
        reveal(slot_count_bound);
        reveal(max_submission_slots);
        lemma_no_slot(of.0, of.1, x, n, false);
        assert forall|q: int| 0 <= q < of.0.plans@.len() && q != of.1 implies y.count
            >= #[trigger] slot_count_bound(of, depth, q, x, n, false) by {
            if !copies_plan(of.0, q) {
                lemma_no_slot(of.0, q, x, n, false);
            }
            let g = max_submission_slots(of, q, x, n, false);
            lemma_mul_inequality(g as int, runs as int, depth as int);
            lemma_mul_is_commutative(g as int, depth as int);
            lemma_mul_is_commutative(runs as int, depth as int);
        }
    }
    lemma_need_more(needs, y);
    let more = needs.push(y);
    assert forall|i: int| 0 <= i < more.len() implies need_placed(of.0, (#[trigger] more[i]).slot)
        && need_covers_bound(of, depth, more[i]) by {
        if i < needs.len() {
            assert(more[i] == needs[i]);
        }
    }
}

/// A run that is counted for a table has an update plan of its length.
proof fn lemma_run_planned(
    raw: DeploymentData,
    update: Seq<UpdatePlan>,
    size: (usize, usize),
    n: int,
) -> (u: int)
    requires
        updates_opened(raw, update, size.0 as int, size.1 as int) && table_update_slot_count(
            (size.0 as int, size.1 as int),
            n,
        ) > 0,
    ensures
        0 <= u < update.len() && n == 4 * (size.1 * update[u].rows),
        n != 4 * (size.1 * size.0) ==> table_update_slot_count((size.0 as int, size.1 as int), n)
            == RUNS_MOST,
        n == 4 * (size.1 * size.0) ==> table_update_slot_count((size.0 as int, size.1 as int), n)
            == 1 && update[u].rows == size.0,
{
    reveal(table_update_slot_count);
    reveal(updates_opened);
    reveal(update_opened);
    reveal(has_length);
    let (rows, width) = (size.0 as int, size.1 as int);
    assert(update_opened(raw, update[0], rows, width));
    if n == 4 * (width * rows) {
        assert(slot_rows(rows, rows));
        assert(has_length(update, rows));
        choose|u: int| 0 <= u < update.len() && (#[trigger] update[u]).rows == rows
    } else {
        reveal(is_partial_run_len);
        let r = choose|r: int|
            0 < r < rows && #[trigger] slot_rows(r, rows) && n == 4 * (width * r);
        assert(has_length(update, r));
        choose|u: int| 0 <= u < update.len() && (#[trigger] update[u]).rows == r
    }
}

/// `needs_enough`, if each length of an update of each table has slots on every GPU.
proof fn lemma_needs_enough(
    of: PlansAt,
    needs: Seq<SlotNeed>,
    depth: nat,
    gpus: Seq<u64>,
    update: Ragged<UpdatePlan>,
    sizes: Seq<(usize, usize)>,
)
    requires
        plans_counted(of, needs, depth) && update_fits(of.0, update, sizes, of.2) && 0 <= of.1
            < of.0.plans@.len(),
        forall|g: int, t: int, u: int|
            #![trigger gpus[g], update@[t][u]]
            0 <= g < gpus.len() && 0 <= t < update@.len() && 0 <= u < update@[t].len() ==> has_need(
                needs,
                gpus[g],
                4 * (sizes[t].1 * update@[t][u].rows),
                false,
            ),
    ensures
        needs_enough(of, needs, depth, gpus),
{
    reveal(needs_enough);
    reveal(plans_counted);
    assert forall|g: int, n: int, q: int|
        0 <= g < gpus.len() && 0 <= q < of.0.plans@.len() && q
            != of.1 implies #[trigger] kind_enough(of, needs, depth, (gpus[g], n, q)) by {
        let x = gpus[g];
        lemma_kind_owed(of, needs, depth, (x, n, q), true);
        if all_tables_slot_count(of.2, n) > 0 {
            reveal(update_fits);
            let t = lemma_some_table(of.2, n);
            assert(of.2[t] == (sizes[t].0 as int, sizes[t].1 as int));
            let u = lemma_run_planned(of.0, update@[t], sizes[t], n);
            assert(gpus[g] == x && update@[t][u] == update@[t][u]);
        }
        lemma_kind_owed(of, needs, depth, (x, n, q), false);
        reveal(kind_enough);
        reveal(slot_count_bound);
    }
}

/// The needs of one kind cover what is owed for it: either one of them does, or nothing takes such
/// a slot.
proof fn lemma_kind_owed(
    of: PlansAt,
    needs: Seq<SlotNeed>,
    depth: nat,
    key: (u64, int, int),
    back: bool,
)
    requires
        plans_counted(of, needs, depth),
        0 <= key.2 < of.0.plans@.len() && key.2 != of.1 && 0 <= of.1 < of.0.plans@.len(),
        !back && all_tables_slot_count(of.2, key.1) > 0 ==> has_need(needs, key.0, key.1, false),
    ensures
        needs_count(needs, key.0, key.1, back) >= slot_count_bound(
            of,
            depth,
            key.2,
            key.0,
            key.1,
            back,
        ),
{
    let (x, n, q) = key;
    reveal(plans_counted);
    if has_need(needs, x, n, back) {
        let i = choose|i: int|
            0 <= i < needs.len() && of_kind((#[trigger] needs[i]).slot, x, n, back);
        lemma_one_need(needs, i, x, n, back);
        assert(need_covers_bound(of, depth, needs[i]));
        reveal(need_covers_bound);
        let t = needs[i].slot;
        assert(needs[i].count >= slot_count_bound(of, depth, q, t.gpu, t.len as int, t.is_outbox));
    } else {
        if !copies_plan(of.0, q) {
            lemma_no_slot(of.0, q, x, n, back);
        }
        lemma_no_slot(of.0, of.1, x, n, back);
        reveal(slot_count_bound);
        reveal(max_submission_slots);
        assert(max_submission_slots(of, q, x, n, back) == 0);
        lemma_mul_basics(depth as int);
        lemma_mul_basics((depth + 1) as int);
    }
}

// ---------------------------------------------------------------- The checks
/// The slot that event `ev` of plan `q` takes: an outbox if `read`. `None`: the event is not a copy
/// with one GPU, or its buffer cannot be a slot, because its length is zero or not a constant, or
/// because it shares its allocation.
fn required_slot_of_event(d: &DeploymentData, q: usize, ev: &PlanEvent, read: bool) -> (r: Option<
    SlotTake,
>)
    requires
        q < d.plans@.len(),
        event_listed(*d, q as int, *ev),
    ensures
        r matches Some(t) ==> take_asked((*d, q as int), t) && t.is_outbox == read && slot_of(
            *ev,
            t,
        ),
{
    let f = &d.plans[q].frame;
    let gpu = match ev.owner {
        PlanOwner::Device(x) => x,
        PlanOwner::Host(_) => return None,
    };
    let buffer = match (ev.doing, read) {
        (Doing::Upload { buffer, .. }, false) => buffer,
        (Doing::Read { buffer }, true) => buffer,
        _ => return None,
    };
    if buffer >= f.buffers.len() as u64 || !check_alone_first(f, buffer) {
        return None;
    }
    let len = find_const_len(f, buffer as usize)?;
    if len == 0 {
        return None;
    }
    proof {
        let (xs, evs, i) = lemma_event_from(*d, q as int, *ev);
        lemma_entry_copies(*d, q as int, xs, evs, i);
        assert(copies_slot(
            *d,
            q as int,
            gpu,
            buffer as int,
            read,
            ev.unit as int,
            ev.local as int,
        ));
        assert(takes_slot(*d, q as int, gpu, len as int, read, buffer as int)) by {
            reveal(takes_slot);
        }
    }
    assert(f.allocs.len() == f.allocs@.len());
    let t = SlotTake {
        gpu,
        host: f.allocs[f.buffers[buffer as usize].alloc as usize].device,
        buffer,
        len: len as u64,
        is_outbox: read,
    };
    proof {
        assert(slot_of(*ev, t));
        assert(alone_first(*f, t.buffer as int));
        assert(takes_slot(*d, q as int, t.gpu, t.len as int, t.is_outbox, t.buffer as int));
        assert(host_row(*d, t.host));
        assert(t.gpu < d.devices@.len() && !host_row(*d, t.gpu));
        assert(take_asked((*d, q as int), t)) by {
            reveal(take_asked);
        }
    }
    Some(t)
}

/// Whether `ts` already has the buffer of `t`.
fn has_buffer(ts: &[SlotTake], t: &SlotTake) -> (r: bool)
    ensures
        r == exists|i: int| 0 <= i < ts@.len() && (#[trigger] ts@[i]).buffer == t.buffer,
{
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] ts@[j]).buffer != t.buffer,
        decreases ts@.len() - i,
    {
        if ts[i].buffer == t.buffer {
            return true;
        }
        i += 1;
    }
    false
}

/// The slots that each record of plan `q` takes: first those of its uploads, in the order of the
/// events, then those of its readbacks. A plan that copies takes host cache slots by name instead,
/// and has the same list.
pub(super) fn required_slots_of_plan(
    d: &DeploymentData,
    q: usize,
    evs: &PlanEvents,
    from: &PlanSources,
    reads: Ghost<Seq<PlanRead>>,
) -> (r: Result<Vec<SlotTake>, PathRefused>)
    requires
        q < d.plans@.len() && input_bounds_ok(*d) && copies_ok(*d),
        events_match(*d, q as int, reads@, evs.events@) && pairs_ok(evs.events@)
            && reads_have_own_hosts(*d, q as int, reads@),
        exists|bufs: Seq<u64>| #[trigger] sources_match(*d, q as int, bufs, evs.events@, *from),
    ensures
        r matches Ok(ts) ==> takes_asked((*d, q as int), ts@) && (from.outboxes@.len() == 0
            ==> forall|i: int| 0 <= i < ts@.len() ==> !(#[trigger] ts@[i]).is_outbox),
{
    let ghost of = (*d, q as int);
    assert(evs.events.len() == evs.events@.len());
    assert(events_right(*d, q as int, reads@, evs.events@, *from)) by {
        reveal(events_right);
    }
    let ks = copies_of(evs);
    let mut out: Vec<SlotTake> = Vec::with_capacity(ks.len());
    let mut i: usize = 0;
    assert(required_slots_of_copies(of, evs.events@, ks@, out@)) by {
        reveal(required_slots_of_copies);
    }
    while i < ks.len()
        invariant
            of == (*d, q as int) && events_right(*d, q as int, reads@, evs.events@, *from),
            copies_listed_below(
                evs.events@,
                ks@,
                evs.events@.len() as int,
                evs.events@.len() as int,
            ),
            i == out@.len() && i <= ks@.len(),
            required_slots_of_copies(of, evs.events@, ks@, out@),
        decreases ks@.len() - i,
    {
        let event = ks[i];
        proof {
            reveal(copies_listed_below);
            reveal(events_right);
            assert(ks@[i as int] < evs.events@.len());
            assert(evs.events@.contains(evs.events@[event as int]));
        }
        let read = matches!(evs.events[event].doing, Doing::Read { .. });
        let ghost before = out@;
        match required_slot_of_event(d, q, &evs.events[event], read) {
            Some(t) if !has_buffer(out.as_slice(), &t) => out.push(t),
            _ => return Err(PathRefused::Copy { plan: q, event }),
        }
        assert(required_slots_of_copies(of, evs.events@, ks@, out@)) by {
            reveal(required_slots_of_copies);
            assert(forall|j: int| 0 <= j < before.len() ==> #[trigger] out@[j] == before[j]);
        }
        i = out.len();
    }
    proof {
        lemma_takes_whole(of, reads@, evs.events@, *from, ks@, out@);
        if from.outboxes@.len() == 0 {
            lemma_none_reads(of, reads@, evs.events@, *from);
            reveal(copies_listed_below);
        }
        reveal(required_slots_of_copies);
    }
    Ok(out)
}

/// The host, as an index into `hosts`, on which the plan's host units run: one host fills every
/// slot (`one_fill_owner`). For a plan without a host unit it is the first.
pub(super) fn filling_row(evs: &PlanEvents, hosts: &[u64]) -> (r: Option<usize>)
    ensures
        r matches Some(h) ==> h < hosts@.len(),
{
    let mut device: Option<u64> = None;
    let mut i: usize = 0;
    while i < evs.events.len() && device.is_none()
        decreases evs.events@.len() - i,
    {
        if let (Doing::Host { .. }, PlanOwner::Host(x)) = (
            evs.events[i].doing,
            evs.events[i].owner,
        ) {
            device = Some(x);
        }
        i += 1;
    }
    let x = match device {
        Some(x) => x,
        None => return if hosts.is_empty() {
            None
        } else {
            Some(0)
        },
    };
    let mut h: usize = 0;
    while h < hosts.len()
        decreases hosts@.len() - h,
    {
        if hosts[h] == x {
            return Some(h);
        }
        h += 1;
    }
    None
}

/// The number of slots in `ts` of the kind of `t`.
pub(super) fn count_of(ts: &[SlotTake], t: &SlotTake) -> (n: usize)
    ensures
        n <= ts@.len(),
        (forall|i: int| 0 <= i < ts@.len() ==> slots_share_host(*t, #[trigger] ts@[i])) ==> n
            == kind_count(ts@, t.gpu, t.len as int, t.is_outbox),
{
    let ghost alone = forall|i: int| 0 <= i < ts@.len() ==> slots_share_host(*t, #[trigger] ts@[i]);
    let mut n: usize = 0;
    let mut i: usize = 0;
    assert(kind_count(ts@.take(0), t.gpu, t.len as int, t.is_outbox) == 0) by {
        reveal(kind_count);
    }
    while i < ts.len()
        invariant
            i <= ts@.len(),
            n <= i,
            alone == forall|i: int| 0 <= i < ts@.len() ==> slots_share_host(*t, #[trigger] ts@[i]),
            alone ==> n == kind_count(ts@.take(i as int), t.gpu, t.len as int, t.is_outbox),
        decreases ts@.len() - i,
    {
        proof {
            reveal(kind_count);
            assert(ts@.take(i + 1).drop_last() =~= ts@.take(i as int) && ts@.take(i + 1).last()
                == ts@[i as int]);
        }
        if ts[i].same_kind(t) {
            n += 1;
        }
        i += 1;
    }
    assert(ts@.take(i as int) =~= ts@);
    n
}

/// The index of the need of the kind of `t` that is on the same host. `None`: there is none.
pub(super) fn find_need(needs: &[SlotNeed], t: &SlotTake) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < needs@.len() && of_kind(
            needs@[i as int].slot,
            t.gpu,
            t.len as int,
            t.is_outbox,
        ) && needs@[i as int].slot.host == t.host,
{
    let mut i: usize = 0;
    while i < needs.len()
        decreases needs@.len() - i,
    {
        if needs[i].slot.same_kind(t) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// The number of staging slots of `len` bytes that an update of every table may take on a GPU
/// (`table_update_slot_count::all_tables_slot_count`). It depends on the length alone, not on
/// whether that GPU has a copy of the table, as in the groups' count. `sizes`: the rows of each
/// table and the entries per row. `None`: the number overflows.
fn run_slots(
    update: &Ragged<UpdatePlan>,
    sizes: &[(usize, usize)],
    len: u64,
    of: Ghost<(DeploymentData, Seq<(int, int)>)>,
) -> (r: Option<usize>)
    requires
        update_fits(of@.0, *update, sizes@, of@.1),
    ensures
        r matches Some(n) ==> n >= all_tables_slot_count(of@.1, len as int),
{
    let ghost shapes = of@.1;
    let mut n: usize = 0;
    let mut t: usize = 0;
    proof {
        reveal(update_fits);
        assert(all_tables_slot_count(shapes.take(0), len as int) == 0) by {
            reveal(all_tables_slot_count);
        }
    }
    while t < update.rows()
        invariant
            t <= update@.len() && shapes == of@.1 && update_fits(of@.0, *update, sizes@, shapes),
            update@.len() == shapes.len() && sizes@.len() == shapes.len(),
            n >= all_tables_slot_count(shapes.take(t as int), len as int),
        decreases update@.len() - t,
    {
        proof {
            reveal(update_fits);
            lemma_table_more(shapes, t as int, len as int);
            assert(shapes[t as int] == (sizes@[t as int].0 as int, sizes@[t as int].1 as int));
        }
        n = n.checked_add(table_run_slots(update.row(t), sizes[t], len, Ghost(of@.0)))?;
        t += 1;
    }
    assert(shapes.take(t as int) =~= shapes);
    Some(n)
}

/// The number of slots that the runs of one table's update may take: one if a run is as long as the
/// whole table, else at most `RUNS_MOST`.
fn table_run_slots(
    update: &[UpdatePlan],
    size: (usize, usize),
    len: u64,
    raw: Ghost<DeploymentData>,
) -> (n: usize)
    requires
        updates_opened(raw@, update@, size.0 as int, size.1 as int),
    ensures
        n >= table_update_slot_count((size.0 as int, size.1 as int), len as int),
{
    let ghost shape = (size.0 as int, size.1 as int);
    let mut n: usize = 0;
    let mut u: usize = 0;
    while u < update.len()
        invariant
            u <= update@.len() && updates_opened(raw@, update@, size.0 as int, size.1 as int)
                && shape == (size.0 as int, size.1 as int),
            n == 0 || n == RUNS_MOST,
            forall|v: int|
                0 <= v < u && len == 4 * (size.1 * (#[trigger] update@[v]).rows) ==> n == RUNS_MOST
                    && update@[v].rows < size.0,
        decreases update@.len() - u,
    {
        if run_len(size.1, update[u].rows) == Some(len) {
            if update[u].rows >= size.0 {
                proof {
                    if table_update_slot_count(shape, len as int) > 0 {
                        reveal(updates_opened);
                        reveal(update_opened);
                        assert(update_opened(
                            raw@,
                            update@[u as int],
                            size.0 as int,
                            size.1 as int,
                        ));
                        let _ = lemma_run_planned(raw@, update@, size, len as int);
                    }
                }
                return 1;
            }
            n = RUNS_MOST;
        }
        u += 1;
    }
    proof {
        if table_update_slot_count(shape, len as int) > 0 {
            let v = lemma_run_planned(raw@, update@, size, len as int);
            assert(len == 4 * (size.1 * update@[v].rows));
        }
    }
    n
}

/// The length in bytes of a run of `rows` rows of `width` entries. `None`: it overflows.
fn run_len(width: usize, rows: usize) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == 4 * (width * rows),
        r is None ==> 4 * (width * rows) > u64::MAX,
{
    match (width as u64).checked_mul(rows as u64) {
        Some(n) => n.checked_mul(4),
        None => None,
    }
}

/// **How many slots of the kind of `t` may be in use at once** (`groups::slots_enough`). Staging
/// slots: for each of `depth` submissions the runs of an update and the most that a record of any
/// plan takes, except the load plan and the plans that copy, and once the load's own. Outboxes:
/// that most, for one submission more than `depth`, whose outboxes the host has yet to read.
/// `None`: the number overflows. `by`: the load plan, and `depth`. `of`: as in `needs_of`.
fn most_used(
    takes: &[PlanTakes],
    t: &SlotTake,
    update: &Ragged<UpdatePlan>,
    sizes: &[(usize, usize)],
    by: (usize, usize),
    copying: &[bool],
    of: Ghost<PlansAt>,
) -> (n: Option<usize>)
    requires
        copying_are(copying@, of@),
        takes_listed(of@.0, takes@) && of@.1 == by.0 && by.0 < takes@.len() && update_fits(
            of@.0,
            *update,
            sizes@,
            of@.2,
        ),
        slot_kind_has_one_host(takes@, copying@, *t),
    ensures
        n matches Some(n) ==> need_covers_bound(of@, by.1 as nat, SlotNeed { slot: *t, count: n }),
{
    let (load, depth) = by;
    let (mut most, mut loading): (usize, usize) = (0, 0);
    assert(copying@.len() == takes@.len()) by {
        reveal(copying_are);
    }
    let mut q: usize = 0;
    while q < takes.len()
        invariant
            q <= takes@.len() == copying@.len() && copying_are(copying@, of@) && of@.1 == load
                && slot_kind_has_one_host(takes@, copying@, *t),
            forall|p: int|
                0 <= p < q && p != load && !copies_plan(of@.0, p) ==> kind_count(
                    (#[trigger] takes@[p]).takes@,
                    t.gpu,
                    t.len as int,
                    t.is_outbox,
                ) <= most,
            load < q ==> kind_count(takes@[load as int].takes@, t.gpu, t.len as int, t.is_outbox)
                <= loading,
        decreases takes@.len() - q,
    {
        proof {
            reveal(copying_are);
        }
        if !copying[q] {
            let n = count_of(takes[q].takes.as_slice(), t);
            assert(n == kind_count(takes@[q as int].takes@, t.gpu, t.len as int, t.is_outbox)) by {
                reveal(slot_kind_has_one_host);
                assert forall|i: int|
                    0 <= i < takes@[q as int].takes@.len() implies slots_share_host(
                    *t,
                    #[trigger] takes@[q as int].takes@[i],
                ) by {}
            }
            if q == load {
                loading = n;
            } else if n > most {
                most = n;
            }
        }
        q += 1;
    }
    let runs = run_slots(update, sizes, t.len, Ghost((of@.0, of@.2)))?;
    let n = if t.is_outbox {
        depth.checked_add(1)?.checked_mul(most)?
    } else {
        depth.checked_mul(runs.checked_add(most)?)?.checked_add(loading)?
    };
    proof {
        lemma_most_full(
            of@,
            depth as nat,
            takes@,
            SlotNeed { slot: *t, count: n },
            (runs as nat, most as nat, loading as nat),
        );
    }
    Some(n)
}

/// Every kind of slot that a plan takes, once, with its count. `None`: a count overflows. `of`: the
/// plans, the load plan's index and the shapes of the block tables.
pub(super) fn needs_of(
    takes: &[PlanTakes],
    update: &Ragged<UpdatePlan>,
    sizes: &[(usize, usize)],
    load: usize,
    depth: usize,
    copying: &[bool],
    of: Ghost<PlansAt>,
) -> (r: Option<Vec<SlotNeed>>)
    requires
        copying_are(copying@, of@),
        takes_listed(of@.0, takes@) && of@.1 == load && load < takes@.len() && update_fits(
            of@.0,
            *update,
            sizes@,
            of@.2,
        ),
        forall|q1: int, i1: int, q2: int, i2: int|
            0 <= q1 < takes@.len() && !copying@[q1] && 0 <= i1 < takes@[q1].takes@.len() && 0 <= q2
                < takes@.len() && !copying@[q2] && 0 <= i2 < takes@[q2].takes@.len()
                ==> slots_share_host(
                #[trigger] takes@[q1].takes@[i1],
                #[trigger] takes@[q2].takes@[i2],
            ),
    ensures
        r matches Some(needs) ==> plans_counted(of@, needs@, depth as nat) && forall|i: int|
            0 <= i < needs@.len() ==> on_gpu(of@.0, (#[trigger] needs@[i]).slot.gpu),
{
    let mut out: Vec<SlotNeed> = Vec::new();
    let mut q: usize = 0;
    assert(copying@.len() == takes@.len()) by {
        reveal(copying_are);
    }
    assert forall|p: int, i: int|
        0 <= p < takes@.len() && !copying@[p] && 0 <= i
            < takes@[p].takes@.len() implies slot_kind_has_one_host(
        takes@,
        copying@,
        #[trigger] takes@[p].takes@[i],
    ) by {
        reveal(slot_kind_has_one_host);
    }
    while q < takes.len()
        invariant
            q <= takes@.len() == copying@.len() && copying_are(copying@, of@),
            takes_listed(of@.0, takes@) && of@.1 == load && load < takes@.len() && update_fits(
                of@.0,
                *update,
                sizes@,
                of@.2,
            ),
            forall|p: int, i: int|
                0 <= p < takes@.len() && !copying@[p] && 0 <= i < takes@[p].takes@.len()
                    ==> slot_kind_has_one_host(takes@, copying@, #[trigger] takes@[p].takes@[i]),
            forall|i: int|
                0 <= i < out@.len() ==> need_placed(of@.0, (#[trigger] out@[i]).slot)
                    && need_covers_bound(of@, depth as nat, out@[i]) && on_gpu(
                    of@.0,
                    out@[i].slot.gpu,
                ),
            forall|p: int, i: int|
                0 <= p < q && !copying@[p] && 0 <= i < takes@[p].takes@.len() ==> has_slot_kind(
                    out@,
                    #[trigger] takes@[p].takes@[i],
                ),
        decreases takes@.len() - q,
    {
        // The records of a plan that copies take their slots by name.
        if copying[q] {
            q += 1;
            continue;
        }
        let ts = &takes[q].takes;
        let mut i: usize = 0;
        while i < ts.len()
            invariant
                q < takes@.len() == copying@.len() && !copying@[q as int] && *ts
                    == takes@[q as int].takes && i <= ts@.len() && copying_are(copying@, of@),
                takes_listed(of@.0, takes@) && of@.1 == load && load < takes@.len() && update_fits(
                    of@.0,
                    *update,
                    sizes@,
                    of@.2,
                ),
                forall|p: int, i: int|
                    0 <= p < takes@.len() && !copying@[p] && 0 <= i < takes@[p].takes@.len()
                        ==> slot_kind_has_one_host(
                        takes@,
                        copying@,
                        #[trigger] takes@[p].takes@[i],
                    ),
                forall|i: int|
                    0 <= i < out@.len() ==> need_placed(of@.0, (#[trigger] out@[i]).slot)
                        && need_covers_bound(of@, depth as nat, out@[i]) && on_gpu(
                        of@.0,
                        out@[i].slot.gpu,
                    ),
                forall|p: int, j: int|
                    0 <= p < q && !copying@[p] && 0 <= j < takes@[p].takes@.len() ==> has_slot_kind(
                        out@,
                        #[trigger] takes@[p].takes@[j],
                    ),
                forall|j: int| 0 <= j < i ==> has_slot_kind(out@, #[trigger] ts@[j]),
            decreases ts@.len() - i,
        {
            let ghost before = out@;
            assert(slot_kind_has_one_host(takes@, copying@, takes@[q as int].takes@[i as int]));
            if find_need(out.as_slice(), &ts[i]).is_none() {
                out.push(
                    SlotNeed {
                        slot: ts[i],
                        count: most_used(takes, &ts[i], update, sizes, (load, depth), copying, of)?,
                    },
                );
                proof {
                    lemma_take_placed(of@, takes@, copying@, q as int, i as int);
                    lemma_need_more(before, out@.last());
                    assert(out@ =~= before.push(out@.last()));
                    assert forall|j: int| 0 <= j < out@.len() implies need_placed(
                        of@.0,
                        (#[trigger] out@[j]).slot,
                    ) && need_covers_bound(of@, depth as nat, out@[j]) && on_gpu(
                        of@.0,
                        out@[j].slot.gpu,
                    ) by {
                        if j < before.len() {
                            assert(out@[j] == before[j]);
                        }
                    }
                }
            }
            assert(has_slot_kind(out@, ts@[i as int]));
            i += 1;
        }
        q += 1;
    }
    proof {
        reveal(copying_are);
        lemma_plans_counted(of@, takes@, out@, depth as nat);
    }
    Some(out)
}

/// Allocation `a` of plan `q` is on a host, or its entry of `at` is one of the first `n`
/// homes.
pub(super) open spec fn alloc_proposed(
    raw: DeploymentData,
    q: int,
    at: Seq<usize>,
    n: nat,
    a: int,
) -> bool {
    a < at.len() && (host_row(raw, raw.plans@[q].frame.allocs@[a].device) || at[a] < n)
}

/// **`of` names one of the first `n` homes for every allocation that a plan has on a GPU.**
#[verifier::opaque]
pub(super) open spec fn range_indices_valid(
    raw: DeploymentData,
    of: Ragged<usize>,
    n: nat,
) -> bool {
    &&& of@.len() == raw.plans@.len()
    &&& forall|q: int, a: int|
        0 <= q < raw.plans@.len() && 0 <= a < raw.plans@[q].frame.allocs@.len()
            ==> #[trigger] alloc_proposed(raw, q, of@[q], n, a)
}

/// `range_indices_valid` still holds if homes are appended.
pub(super) proof fn lemma_proposed_more(raw: DeploymentData, of: Ragged<usize>, n: nat, m: nat)
    requires
        range_indices_valid(raw, of, n) && n <= m,
    ensures
        range_indices_valid(raw, of, m),
{
    reveal(range_indices_valid);
    assert forall|q: int, a: int|
        0 <= q < raw.plans@.len() && 0 <= a
            < raw.plans@[q].frame.allocs@.len() implies #[trigger] alloc_proposed(
        raw,
        q,
        of@[q],
        m,
        a,
    ) by {
        assert(alloc_proposed(raw, q, of@[q], n, a));
    }
}

/// The home that `at` names for allocation `a` of plan `q` is on the allocation's device, unless
/// that is a host.
pub(super) open spec fn alloc_on_device(
    d: DeploymentData,
    q: int,
    at: Seq<usize>,
    homes: Seq<AllocationRangeRequest>,
    a: int,
) -> bool {
    let x = d.plans@[q].frame.allocs@[a].device;
    a < at.len() && (host_row(d, x) || (at[a] < homes.len() && homes[at[a] as int].device == x))
}

/// Each allocation of plan `q` on a GPU has a home on that GPU. `at`: the plan's homes.
#[verifier::opaque]
pub(super) open spec fn plan_allocations_have_ranges(
    d: DeploymentData,
    q: int,
    at: Seq<usize>,
    homes: Seq<AllocationRangeRequest>,
) -> bool {
    forall|a: int|
        0 <= a < d.plans@[q].frame.allocs@.len() ==> #[trigger] alloc_on_device(d, q, at, homes, a)
}

/// Checks that each home is on a GPU, and that each allocation of a plan on a GPU has one of
/// `homes` on that GPU.
pub(super) fn check_device_ranges(
    d: &DeploymentData,
    of: &Ragged<usize>,
    homes: &[AllocationRangeRequest],
) -> (r: Result<(), PathRefused>)
    ensures
        r is Ok ==> range_indices_valid(*d, *of, homes@.len()) && forall|q: int|
            0 <= q < d.plans@.len() ==> plan_allocations_have_ranges(
                *d,
                q,
                #[trigger] of@[q],
                homes@,
            ),
        r is Ok ==> forall|h: int|
            0 <= h < homes@.len() ==> on_gpu(*d, (#[trigger] homes@[h]).device),
{
    if of.rows() != d.plans.len() {
        return Err(PathRefused::Homes(AllocationRangesRefusal::PlanCount));
    }
    let mut h: usize = 0;
    while h < homes.len()
        invariant
            h <= homes@.len(),
            forall|i: int| 0 <= i < h ==> on_gpu(*d, (#[trigger] homes@[i]).device),
        decreases homes@.len() - h,
    {
        if homes[h].size == 0 {
            return Err(PathRefused::EmptyRange { home: h });
        }
        // This includes a home that no plan uses: verified startup asks each home's device for
        // memory, and only a GPU has a handle.

        let device = homes[h].device;
        let off = device >= d.devices.len() as u64 || is_host_row(d, device);
        if off {
            return Err(PathRefused::RangeOnNoGpu { home: h, row: device });
        }
        h += 1;
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && of@.len() == d.plans@.len(),
            forall|h: int| 0 <= h < homes@.len() ==> on_gpu(*d, (#[trigger] homes@[h]).device),
            forall|p: int|
                0 <= p < q ==> plan_allocations_have_ranges(*d, p, #[trigger] of@[p], homes@),
        decreases d.plans@.len() - q,
    {
        let (allocs, at) = (&d.plans[q].frame.allocs, of.row(q));
        let mut a: usize = 0;
        while a < allocs.len()
            invariant
                q < d.plans@.len() && *allocs == d.plans@[q as int].frame.allocs && at@
                    == of@[q as int] && a <= allocs@.len(),
                forall|b: int|
                    0 <= b < a ==> #[trigger] alloc_on_device(*d, q as int, at@, homes@, b),
            decreases allocs@.len() - a,
        {
            if a >= at.len() {
                return Err(PathRefused::Home { plan: q, alloc: a });
            }
            if !is_host_row(d, allocs[a].device) && (at[a] >= homes.len() || homes[at[a]].device
                != allocs[a].device) {
                return Err(PathRefused::Home { plan: q, alloc: a });
            }
            assert(alloc_on_device(*d, q as int, at@, homes@, a as int));
            a += 1;
        }
        assert(plan_allocations_have_ranges(*d, q as int, of@[q as int], homes@)) by {
            reveal(plan_allocations_have_ranges);
        }
        q += 1;
    }
    assert(range_indices_valid(*d, *of, homes@.len())) by {
        reveal(range_indices_valid);
        reveal(plan_allocations_have_ranges);
        assert forall|p: int, a: int|
            0 <= p < d.plans@.len() && 0 <= a
                < d.plans@[p].frame.allocs@.len() implies #[trigger] alloc_proposed(
            *d,
            p,
            of@[p],
            homes@.len(),
            a,
        ) by {
            assert(plan_allocations_have_ranges(*d, p, of@[p], homes@));
            assert(alloc_on_device(*d, p, of@[p], homes@, a));
        }
    }
    Ok(())
}

/// Every kept cache with the number of units of its store. `cs`: the caches of the plans
/// (`caches_of`).
pub(super) fn pools_of(
    d: Ghost<DeploymentData>,
    cs: Vec<PagedCacheLayoutData>,
    stores: &(Vec<StoreShape>, Vec<usize>),
) -> (r: Result<Vec<(PagedCacheLayoutData, u32)>, PathRefused>)
    requires
        caches_listed(d@, cs@),
    ensures
        r matches Ok(ps) ==> ps@.map_values(|p: (PagedCacheLayoutData, u32)| p.0) == cs@,
        r matches Ok(ps) ==> pools_whole(d@, pools_den(ps@)) && pools_sized(
            pools_den(ps@),
            (stores.0@, stores.1@.map_values(|s: usize| s as int)),
        ),
{
    let mut cs = cs;
    if cs.len() != stores.1.len() {
        return Err(PathRefused::Stores);
    }
    let ghost all = cs@;
    let mut out: Vec<(PagedCacheLayoutData, u32)> = Vec::with_capacity(cs.len());
    let mut c: usize = 0;
    while !cs.is_empty() && c < stores.1.len()
        invariant
            all.len() == stores.1@.len() && c == out@.len() && c + cs@.len() == all.len() && cs@
                == all.skip(c as int),
            forall|i: int|
                0 <= i < c ==> (#[trigger] out@[i]).0 == all[i] && stores.1@[i] < stores.0@.len()
                    && out@[i].1 == stores.0@[stores.1@[i] as int].units,
        decreases cs@.len(),
    {
        let s = stores.1[c];
        if s >= stores.0.len() {
            return Err(PathRefused::Stores);
        }
        let x = cs.remove(0);
        assert(x == all[c as int]);
        out.push((x, stores.0[s].units));
        c += 1;
        assert(cs@ =~= all.skip(c as int));
    }
    proof {
        let den = pools_den(out@);
        assert(out@.map_values(|p: (PagedCacheLayoutData, u32)| p.0) =~= all);
        assert(pools_whole(d@, den)) by {
            reveal(pools_whole);
        }
        assert(pools_sized(den, (stores.0@, stores.1@.map_values(|s: usize| s as int)))) by {
            reveal(pools_sized);
            let ix = stores.1@.map_values(|s: usize| s as int);
            assert forall|c: int| 0 <= c < den.len() implies 0 <= #[trigger] ix[c] < stores.0@.len()
                && den[c].1 == stores.0@[ix[c]].units by {
                assert(out@[c].0 == all[c]);
            }
        }
    }
    Ok(out)
}

/// Checks that the deployment has a plan besides the load plan.
pub(super) fn check_not_alone(d: &DeploymentData) -> (r: Result<(), PathRefused>)
    ensures
        r is Ok ==> d.plans@.len() > 1,
{
    if d.plans.len() > 1 {
        Ok(())
    } else {
        Err(PathRefused::LoadAlone)
    }
}

/// Checks that all slots of one GPU, length and direction are on one host, over all plans
/// except those that copy, whose records take none of the slots counted here.
pub(super) fn check_slot_hosts(takes: &[PlanTakes], copying: &[bool]) -> (r: Result<
    (),
    PathRefused,
>)
    requires
        copying@.len() == takes@.len(),
    ensures
        r is Ok ==> forall|q1: int, i1: int, q2: int, i2: int|
            0 <= q1 < takes@.len() && !copying@[q1] && 0 <= i1 < takes@[q1].takes@.len() && 0 <= q2
                < takes@.len() && !copying@[q2] && 0 <= i2 < takes@[q2].takes@.len()
                ==> slots_share_host(
                #[trigger] takes@[q1].takes@[i1],
                #[trigger] takes@[q2].takes@[i2],
            ),
{
    let mut q: usize = 0;
    while q < takes.len()
        invariant
            q <= takes@.len() == copying@.len(),
            forall|q1: int, i1: int|
                0 <= q1 < q && !copying@[q1] && 0 <= i1 < takes@[q1].takes@.len()
                    ==> slot_kind_has_one_host(takes@, copying@, #[trigger] takes@[q1].takes@[i1]),
        decreases takes@.len() - q,
    {
        if copying[q] {
            q += 1;
            continue;
        }
        let ts = &takes[q].takes;
        let mut i: usize = 0;
        while i < ts.len()
            invariant
                q < takes@.len() == copying@.len() && !copying@[q as int] && *ts
                    == takes@[q as int].takes && i <= ts@.len(),
                forall|i1: int|
                    0 <= i1 < i ==> slot_kind_has_one_host(takes@, copying@, #[trigger] ts@[i1]),
            decreases ts@.len() - i,
        {
            if !check_slot_kind_host(takes, copying, &ts[i]) {
                return Err(PathRefused::TwoRows { gpu: ts[i].gpu, len: ts[i].len });
            }
            i += 1;
        }
        q += 1;
    }
    proof {
        reveal(slot_kind_has_one_host);
    }
    Ok(())
}

/// Every slot of the GPU, length and direction of `t` that a plan takes is on the host of
/// `t`, except for the plans that copy.
#[verifier::opaque]
pub(super) open spec fn slot_kind_has_one_host(
    takes: Seq<PlanTakes>,
    copying: Seq<bool>,
    t: SlotTake,
) -> bool {
    forall|q: int, i: int|
        0 <= q < takes.len() && !copying[q] && 0 <= i < takes[q].takes@.len() ==> slots_share_host(
            t,
            #[trigger] takes[q].takes@[i],
        )
}

/// Decides `slot_kind_has_one_host`.
fn check_slot_kind_host(takes: &[PlanTakes], copying: &[bool], t: &SlotTake) -> (r: bool)
    requires
        copying@.len() == takes@.len(),
    ensures
        r == slot_kind_has_one_host(takes@, copying@, *t),
{
    proof {
        reveal(slot_kind_has_one_host);
    }
    let mut p: usize = 0;
    while p < takes.len()
        invariant
            p <= takes@.len() == copying@.len(),
            forall|q: int, i: int|
                0 <= q < p && !copying@[q] && 0 <= i < takes@[q].takes@.len() ==> slots_share_host(
                    *t,
                    #[trigger] takes@[q].takes@[i],
                ),
        decreases takes@.len() - p,
    {
        if copying[p] {
            p += 1;
            continue;
        }
        let ts = &takes[p].takes;
        let mut j: usize = 0;
        while j < ts.len()
            invariant
                p < takes@.len() == copying@.len() && !copying@[p as int] && *ts
                    == takes@[p as int].takes && j <= ts@.len(),
                forall|i: int| 0 <= i < j ==> slots_share_host(*t, #[trigger] ts@[i]),
            decreases ts@.len() - j,
        {
            let o = &ts[j];
            if t.gpu == o.gpu && t.len == o.len && t.is_outbox == o.is_outbox && t.host != o.host {
                proof {
                    reveal(slot_kind_has_one_host);
                    assert(!slots_share_host(*t, takes@[p as int].takes@[j as int]));
                }
                return false;
            }
            j += 1;
        }
        p += 1;
    }
    true
}

/// If two slots have the same GPU, length and direction, they are on one host.
pub(super) open spec fn slots_share_host(a: SlotTake, b: SlotTake) -> bool {
    a.gpu == b.gpu && a.len == b.len && a.is_outbox == b.is_outbox ==> a.host == b.host
}

/// **Adds the slots of a table update on every GPU where no plan takes a slot of that length**,
/// also on a GPU without a copy of the table. Where a plan does, `needs_of` counted them. `sizes`:
/// the rows of each table and the entries per row; `gpus`: each handle's row and home row, where a
/// staging slot lies. `None`: a count or a length overflows. `of`: as in `needs_of`.
pub(super) fn with_table_slots(
    needs: Vec<SlotNeed>,
    update: &Ragged<UpdatePlan>,
    sizes: &[(usize, usize)],
    depth: usize,
    gpus: &[(u64, u64)],
    of: Ghost<PlansAt>,
) -> (r: Option<Vec<SlotNeed>>)
    requires
        plans_counted(of@, needs@, depth as nat) && update_fits(of@.0, *update, sizes@, of@.2) && 0
            <= of@.1 < of@.0.plans@.len(),
        forall|g: int| 0 <= g < gpus@.len() ==> host_row(of@.0, (#[trigger] gpus@[g]).1),
        needs_listed(gpus@.map_values(|x: (u64, u64)| x.0), needs@),
    ensures
        r matches Some(all) ==> needs_enough(
            of@,
            all@,
            depth as nat,
            gpus@.map_values(|x: (u64, u64)| x.0),
        ) && needs_listed(gpus@.map_values(|x: (u64, u64)| x.0), all@),
{
    let ghost (rows, us) = (gpus@.map_values(|x: (u64, u64)| x.0), *update);
    proof {
        reveal(update_fits);
    }
    let mut out = needs;
    let mut g: usize = 0;
    while g < gpus.len()
        invariant
            g <= gpus@.len() && rows == gpus@.map_values(|x: (u64, u64)| x.0) && needs_listed(
                rows,
                out@,
            ) && us == *update,
            plans_counted(of@, out@, depth as nat) && update_fits(of@.0, us, sizes@, of@.2) && 0
                <= of@.1 < of@.0.plans@.len(),
            forall|g: int| 0 <= g < gpus@.len() ==> host_row(of@.0, (#[trigger] gpus@[g]).1),
            forall|e: int, t: int, v: int|
                #![trigger gpus@[e], us@[t][v]]
                0 <= e < g && 0 <= t < us@.len() && 0 <= v < us@[t].len() ==> has_need(
                    out@,
                    gpus@[e].0,
                    4 * (sizes@[t].1 * us@[t][v].rows),
                    false,
                ),
        decreases gpus@.len() - g,
    {
        let ghost before = out@;
        assert(rows[g as int] == gpus@[g as int].0);
        out = with_gpu_slots(out, update, sizes, depth, gpus[g], of, Ghost(rows))?;
        proof {
            assert forall|e: int, t: int, v: int|
                #![trigger gpus@[e], us@[t][v]]
                0 <= e < g + 1 && 0 <= t < us@.len() && 0 <= v < us@[t].len() implies has_need(
                out@,
                gpus@[e].0,
                4 * (sizes@[t].1 * us@[t][v].rows),
                false,
            ) by {
                if e < g {
                    assert(has_need(before, gpus@[e].0, 4 * (sizes@[t].1 * us@[t][v].rows), false));
                }
            }
        }
        g += 1;
    }
    proof {
        assert forall|e: int, t: int, v: int|
            #![trigger rows[e], us@[t][v]]
            0 <= e < rows.len() && 0 <= t < us@.len() && 0 <= v < us@[t].len() implies has_need(
            out@,
            rows[e],
            4 * (sizes@[t].1 * us@[t][v].rows),
            false,
        ) by {
            assert(rows[e] == gpus@[e].0);
        }
        lemma_needs_enough(of@, out@, depth as nat, rows, us, sizes@);
    }
    Some(out)
}

/// `with_table_slots` for one GPU, `gpu`: its row and its home row. `gpus`: the rows of all GPUs.
fn with_gpu_slots(
    needs: Vec<SlotNeed>,
    update: &Ragged<UpdatePlan>,
    sizes: &[(usize, usize)],
    depth: usize,
    gpu: (u64, u64),
    of: Ghost<PlansAt>,
    gpus: Ghost<Seq<u64>>,
) -> (r: Option<Vec<SlotNeed>>)
    requires
        plans_counted(of@, needs@, depth as nat) && update_fits(of@.0, *update, sizes@, of@.2) && 0
            <= of@.1 < of@.0.plans@.len(),
        host_row(of@.0, gpu.1) && gpus@.contains(gpu.0) && needs_listed(gpus@, needs@),
    ensures
        r matches Some(all) ==> {
            let us = *update;
            &&& plans_counted(of@, all@, depth as nat) && needs_listed(gpus@, all@)
            &&& forall|x: u64, n: int, back: bool| #[trigger]
                has_need(needs@, x, n, back) ==> has_need(all@, x, n, back)
            &&& forall|t: int, v: int|
                0 <= t < us@.len() && 0 <= v < us@[t].len() ==> has_need(
                    all@,
                    gpu.0,
                    4 * (sizes@[t].1 * (#[trigger] us@[t][v]).rows),
                    false,
                )
        },
{
    let ghost us = *update;
    let ghost first = needs@;
    proof {
        reveal(update_fits);
    }
    let mut out = needs;
    let mut t: usize = 0;
    while t < update.rows()
        invariant
            t <= update@.len() && us == *update && update@.len() == sizes@.len(),
            plans_counted(of@, out@, depth as nat) && update_fits(of@.0, us, sizes@, of@.2) && 0
                <= of@.1 < of@.0.plans@.len(),
            host_row(of@.0, gpu.1) && gpus@.contains(gpu.0) && needs_listed(gpus@, out@),
            forall|x: u64, n: int, back: bool| #[trigger]
                has_need(first, x, n, back) ==> has_need(out@, x, n, back),
            forall|a: int, v: int|
                0 <= a < t && 0 <= v < us@[a].len() ==> has_need(
                    out@,
                    gpu.0,
                    4 * (sizes@[a].1 * (#[trigger] us@[a][v]).rows),
                    false,
                ),
        decreases update@.len() - t,
    {
        let (list, size) = (update.row(t), sizes[t]);
        let mut u: usize = 0;
        assert(list@ == us@[t as int]);
        while u < list.len()
            invariant
                t < update@.len() && u <= list@.len() && list@ == us@[t as int] && size
                    == sizes@[t as int],
                us == *update && update@.len() == sizes@.len(),
                plans_counted(of@, out@, depth as nat) && update_fits(of@.0, us, sizes@, of@.2) && 0
                    <= of@.1 < of@.0.plans@.len(),
                host_row(of@.0, gpu.1) && gpus@.contains(gpu.0) && needs_listed(gpus@, out@),
                forall|x: u64, n: int, back: bool| #[trigger]
                    has_need(first, x, n, back) ==> has_need(out@, x, n, back),
                forall|a: int, v: int|
                    0 <= a < t && 0 <= v < us@[a].len() ==> has_need(
                        out@,
                        gpu.0,
                        4 * (sizes@[a].1 * (#[trigger] us@[a][v]).rows),
                        false,
                    ),
                forall|v: int|
                    0 <= v < u ==> has_need(
                        out@,
                        gpu.0,
                        4 * (size.1 * (#[trigger] list@[v]).rows),
                        false,
                    ),
            decreases list@.len() - u,
        {
            let len = run_len(size.1, list[u].rows)?;
            let k = SlotTake { gpu: gpu.0, host: gpu.1, buffer: 0, len, is_outbox: false };
            if !has_kind(out.as_slice(), &k) {
                let runs = run_slots(update, sizes, len, Ghost((of@.0, of@.2)))?;
                let y = SlotNeed { slot: k, count: depth.checked_mul(runs)? };
                proof {
                    assert(len > 0) by {
                        reveal(update_fits);
                        reveal(updates_opened);
                        reveal(update_opened);
                        assert(of@.2[t as int] == (size.0 as int, size.1 as int));
                        assert(update_opened(
                            of@.0,
                            us@[t as int][u as int],
                            size.0 as int,
                            size.1 as int,
                        ));
                        lemma_mul_strictly_positive(size.1 as int, list@[u as int].rows as int);
                    }
                    lemma_table_need(of@, out@, depth as nat, y, runs as nat);
                    lemma_need_more(out@, y);
                    reveal(needs_listed);
                }
                out.push(y);
            }
            u += 1;
        }
        t += 1;
    }
    Some(out)
}

/// **`only` marks the needs whose slots serve one copy** (`SlotView::one_copy`). Only staging slots
/// can be marked, since an outbox is read back into.
#[verifier::opaque]
pub(super) open spec fn one_copy_right(needs: Seq<SlotNeed>, only: Seq<bool>) -> bool {
    only.len() == needs.len() && forall|i: int|
        0 <= i < needs.len() && #[trigger] only[i] ==> !needs[i].slot.is_outbox
}

/// **Which slots only the load takes**: the staging slots of a length that no other plan and no
/// block table uses. The load fills each once and copies it once, so its memory need not be kept.
/// By this rule such slots are freed after the load (`release_load_staging`), before the first
/// answer is requested.
pub(super) fn load_only_slots(
    needs: &[SlotNeed],
    takes: &[PlanTakes],
    load: usize,
    sizes: &[(usize, usize)],
    of: Ghost<PlansAt>,
) -> (r: Vec<bool>)
    requires
        takes_listed(of@.0, takes@) && of@.1 == load && sizes_are(sizes@, of@.2),
    ensures
        one_copy_right(needs@, r@),
        forall|i: int|
            0 <= i < needs@.len() && #[trigger] r@[i] ==> load_alone(
                of@,
                needs@[i].slot.len as int,
            ),
{
    let mut out: Vec<bool> = Vec::with_capacity(needs.len());
    let mut i: usize = 0;
    while i < needs.len()
        invariant
            i <= needs@.len() && out@.len() == i,
            takes_listed(of@.0, takes@) && of@.1 == load && sizes_are(sizes@, of@.2),
            forall|k: int|
                0 <= k < i && #[trigger] out@[k] ==> !needs@[k].slot.is_outbox && load_alone(
                    of@,
                    needs@[k].slot.len as int,
                ),
        decreases needs@.len() - i,
    {
        let t = &needs[i].slot;
        out.push(!t.is_outbox && none_takes(takes, load, sizes, t.len, of));
        i += 1;
    }
    proof {
        reveal(one_copy_right);
    }
    out
}

/// Whether `needs` has slots of the GPU, length and direction of `t`, on any host.
fn has_kind(needs: &[SlotNeed], t: &SlotTake) -> (r: bool)
    ensures
        r == has_slot_kind(needs@, *t),
{
    let mut i: usize = 0;
    while i < needs.len()
        invariant
            i <= needs@.len(),
            forall|j: int|
                0 <= j < i ==> !of_kind(
                    (#[trigger] needs@[j]).slot,
                    t.gpu,
                    t.len as int,
                    t.is_outbox,
                ),
        decreases needs@.len() - i,
    {
        let o = &needs[i].slot;
        if o.gpu == t.gpu && o.len == t.len && o.is_outbox == t.is_outbox {
            assert(of_kind(needs@[i as int].slot, t.gpu, t.len as int, t.is_outbox));
            return true;
        }
        i += 1;
    }
    false
}

} // verus!
#[cfg(test)]
mod tests;
