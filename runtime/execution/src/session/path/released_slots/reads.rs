//! **The host reads the first outbox that waits** (`read_first`): the read is added to the list and
//! noted as seen, and its `Done` is the outbox's evidence for the next readback into it. The outbox
//! is then free (`lemma_box_free`).
use crate::session::path::view::PathView;
use coral_runtime_runner::runner::record::between::FinishedReadback;
use coral_runtime_runner::runner::record::{Outbox, TransferSlots};
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_plugin::plugin::backend::{Backend, Fault, HostKernel};
use coral_runtime_plugin::plugin::host::HostReadBytes;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::run::EventRef;
#[cfg(verus_keep_ghost)]
use {
    super::all_seen::lemma_one_read,
    super::moves::*,
    super::over::one_of,
    super::stands::*,
    super::state::still,
    crate::session::control::planned::exits_of,
    crate::session::host_read::listed_read,
    crate::session::opened_ok::{opened_ok, plan_ok},
    crate::session::path::calls::read_asks,
    coral_runtime_runner::runner::record::last_use::kept_last::lemma_list_read,
    crate::session::path::host_cache_slots::{
        host_cache_slots_valid, lemma_kept_some, lemma_kept_stands_on, untouched,
    },
    crate::session::path::groups::*,
    crate::session::path::slots::counts::{outbox_has_length, lemma_free},
    crate::session::path::slots::lists::*,
    crate::session::path::slots::ranges::*,
    crate::session::path::{busy_ranges, ticket_slot_ranges, InFlightSubmission},
    coral_runtime_runner::runner::record::between::kept_rest::lemma_kept_listed_read,
    coral_runtime_runner::runner::record::between::{
        all_host_cache_evidence_listed, lemma_slots_len,
    },
    coral_runtime_runner::host_units::{host_units_ok, lemma_work_reads, HostWork},
    coral_runtime_runner::runner::plan_meet::{lemma_read_of_at, read_of as read_unit},
    coral_runtime_runner::runner::record::between::{
        box_listed, box_ok, evidence_listed, finished_at, finished_from, grew, lemma_box_noted,
        lemma_evidence_read, lemma_evidence_set, lemma_finished_from, lemma_grew_stay,
        lemma_grew_trans, lemma_finished_readback_view, lemma_listed_after_read,
        lemma_may_note_host, lemma_may_read, lemma_noted_host, lemma_only_reads_are,
        lemma_read_done, lemma_read_named, lemma_reader_free, lemma_readers_later,
        lemma_readers_read, lemma_reads_listed, lemma_slots_set, listed_events, host_only_reads,
        op_at, ready_for_record, seen_listed, slots_ready_for_record,
    },
    coral_runtime_runner::runner::record::kept::{submissions_numbered, LoggedHostRead},
    coral_runtime_runner::runner::record::last_use::fills_seen::{
        lemma_box_grew, lemma_last_set, lemma_read_done_entry, lemma_read_knew, lemma_owner_of_is,
    },
    coral_runtime_runner::runner::record::last_use::steps::{
        lemma_box_back, lemma_last_read, lemma_last_unread,
    },
    coral_runtime_runner::runner::record::last_use::{
        box_last, slots_apart, slot_uses_knew_earlier, slots_last,
    },
    coral_runtime_runner::runner::record::listed::{
        lemma_done_listed_host_read, lemma_listed_logged, listed, read_listed, subs_fit,
    },
    coral_runtime_runner::runner::record::reads_planned::{lemma_read_planned_terms, read_planned},
    coral_runtime_runner::runner::record::{occurrence, record_start, LogOwner},
    coral_runtime_runner::runner::sides::host_read::host_read_logged,
    coral_runtime_runner::runner::sides::{dones_back_wait, dones_of_session},
    coral_runtime_plugin::plugin::backend::DevRange,
    coral_runtime_plugin::plugin::held::HoldsDone,
    coral_runtime_plugin::plugin::host::{read_sent, ReadOf},
    coral_runtime_submission::tokens::{entry_dones, held_known, held_waits, Done},
    coral_spec::execution::plan_verifier::launched_on,
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::run::{ref_lt, Know},
    vstd::multiset::group_multiset_axioms,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
use vstd::prelude::*;

verus! {

/// The read of the first outbox of `p` on host side `j`, as the list records it.
// verus-lint: allow(bytes): the code is the core's Launch.digest, as `read_gives` has it
pub(super) open spec fn entry_now<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    s: Sides<B>,
    j: usize,
    call: (EventRef, Seq<u8>),
) -> LoggedHostRead {
    let ((k, i), x) = p.landed[0];
    LoggedHostRead {
        j,
        n: s.hosts()[j as int].log().len(),
        at: call.0,
        code: call.1,
        rb: (occurrence(k, p.lists.0[k as int].ws[i]), s.devices()[x.dev as int].view().device),
        src: B::slot(&x.slot).range,
    }
}

/// The path after the host has read its first outbox: the read is on the list, and the outbox no
/// longer waits.
pub(super) open spec fn with_first_outbox_read<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    y: LoggedHostRead,
) -> PathView<B, K> {
    PathView {
        lists: (p.lists.0, p.lists.1.push(y), p.lists.2),
        landed: p.landed.drop_first(),
        ..p
    }
}

/// **What the call requires of a live path**, in addition to its state: the caller's part, and that
/// an outbox waits.
// verus-lint: allow(bytes): the code is the core's Launch.digest, as `read_gives` has it
#[verifier::opaque]
pub(super) open spec fn may_read<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
) -> bool {
    path_state(p, d) && p.sides.live() && p.landed.len() > 0 && read_asks(p, d, j as int, call)
        && p.busy == busy_ranges(p.in_flight, boxes(p.landed))
}

/// The occurrence of the readback that filled the first outbox.
pub(super) open spec fn first_back<B: Backend, K: HostKernel<B>>(p: PathView<B, K>) -> EventRef {
    let ((k, i), x) = p.landed[0];
    occurrence(k, p.lists.0[k as int].ws[i])
}

// ---------------------------------------------------------------- Before the read
/// **The host of a plan's read unit is the home host of no GPU** (`host_only_reads`), so no fill
/// runs there. The call names that unit, for the record whose outbox is first.
proof fn lemma_read_row<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
)
    requires
        may_read(p, d, j, call),
    ensures
        host_only_reads(p.sides, j as int),
        call.0.step == p.landed[0].0.0,
        p.lists.2[call.0.step as int].plan < d.plans.len() && call.0.step < p.lists.0.len(),
        read_unit(
            exits_of(p.opened.0)(p.lists.2[call.0.step as int].plan as int),
            call.0.unit as int,
        ),
{
    reveal(may_read);
    reveal(read_asks);
    lemma_state(p, d);
    let y = LoggedHostRead {
        j: (j as int) as usize,
        n: 0,
        at: call.0,
        code: call.1,
        rb: arbitrary(),
        src: arbitrary(),
    };
    lemma_read_planned_terms(d, p.sides, p.lists.2, y);
    assert(p.lists.2.len() == p.lists.0.len()) by {
        reveal(listed);
        reveal(subs_fit);
    }
    let q = p.lists.2[call.0.step as int].plan as int;
    let (po, u, h) = (
        p.opened.0.spec_plans()[q],
        call.0.unit as int,
        p.sides.hosts()[j as int].host(),
    );
    lemma_one_read(p, q);
    let x = lemma_read_of_at(po.spec_plan_host_reads(), u);
    let (hosts, host_index) = (p.opened.0.spec_hosts(), po.spec_read_hosts()[x]);
    assert(plan_ok::<B, K>(po, p.opened.1, p.host.0, hosts, q)) by {
        reveal(opened_ok);
    }
    assert(host_index < hosts.len() && x < po.spec_read_hosts().len()
        && po.spec_host_units()[host_index as int].has(
        u,
        HostWork::Read(po.spec_plan_host_reads()[x].1),
    ) && host_units_ok::<B, K>(po.spec_host_units()[host_index as int], p.host.0)
        && po.spec_host_units()[host_index as int].host() == DeviceId(
        hosts[host_index as int] as nat,
    ) && po.spec_host_units()[host_index as int].deployment() == d
        && po.spec_host_units()[host_index as int].plan() == q) by {
        reveal(plan_ok);
        assert(po.spec_plan_host_reads()[x] == po.spec_plan_host_reads()[x]);
    }
    let r = DeviceId(hosts[host_index as int] as nat);
    assert(r == h) by {
        reveal(host_units_ok);
        let _ = lemma_work_reads::<B, K>(
            p.host.0,
            d,
            q as nat,
            u,
            r,
            po.spec_plan_host_reads()[x].1,
        );
        reveal(coral_plan_devices::host_reads::host_read_unit);
        assert(coral_spec::execution::plan_verifier::contract_of(
            d,
            q as nat,
            u,
        ).events[0].launches[0].device == r);
    }
    assert forall|g: int| 0 <= g < p.sides.devices().len() implies h != (
    #[trigger] p.sides.devices()[g]).view().host by {
        reveal(path_state);
        reveal(lists_right);
        reveal(host_reads_right);
        assert(po.spec_read_hosts()[x] == host_index);
    }
    lemma_only_reads_are(p.sides, j as int);
}

/// **What `Sides::host_read` requires.**
proof fn lemma_read_now<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    held: Seq<&Done>,
)
    requires
        may_read(p, d, j, call),
        held.len() == 1 && *held[0] == p.landed[0].1.done@.done(),
    ensures
        ({
            let (s, x) = (p.sides, p.landed[0].1);
            let (g, v) = (s.devices()[x.dev as int].view(), B::slot(&x.slot));
            &&& s.inv() && s.live() && x.dev < s.devices().len() && j < s.hosts().len()
                && s.next_on_host(j as int, call.0)
            &&& dones_of_session(held, s.sid())
                && coral_runtime_runner::runner::sides::tokens_before_event(
                coral_runtime_plugin::plugin::held::done_sets(held),
                call.0,
            )
            &&& coral_runtime_runner::runner::held::known_named(
                s.logs(),
                s.sid(),
                held_known(Seq::empty(), held),
            )
            &&& v.on == (s.sid(), g.device, g.number) && v.range.device()
                == s.hosts()[j as int].host() && g.hosts.contains(v.range.device())
            &&& v.holds == Some(first_back(p)) && dones_back_wait(
                held,
                s.sid(),
                g.device,
                first_back(p),
            )
        }),
        coral_runtime_runner::runner::record::between::readers_before(
            p.sides,
            record_start(p.landed[0].0.0),
        ),
{
    lemma_read_row(p, d, j, call);
    reveal(may_read);
    super::state::lemma_parts_open(p, d);
    let (((k, i), x), first) = (p.landed[0], first_waiting(p.in_flight, p.next));
    let ws = p.lists.0[k as int].ws;
    let rs = listed_events(ws, true, ws.len() as int);
    reveal(landed_right);
    assert(outbox_of(p.sides, p.lists.0, p.landed[0]) && k == first - 1);
    assert(rs.len() <= 1) by {
        lemma_state(p, d);
        lemma_one_read(p, p.lists.2[k as int].plan as int);
        reveal(path_state);
        reveal(lists_right);
        reveal(host_reads_right);
        assert(read_lands(p.opened.0, p.lists.2[k as int].plan as int, ws));
        reveal(read_lands);
    }
    assert(p.landed.len() == rs.len());
    assert(readers_until(p) == record_start(k));
    reveal(stands);
    lemma_reader_free(p.sides, j as int, k, call.0);
    reveal(read_asks);
    assert(ref_lt(first_back(p), call.0));
    reveal(outbox_of);
    lemma_finished_readback_view(p.sides, x, first_back(p), B::slot(&x.slot));
    lemma_may_read(p.sides, x, first_back(p), B::slot(&x.slot), call.0, held);
}

// ---------------------------------------------------------------- After the read
/// What `Sides::host_read` guarantees about the sides. `last`: the read's `Done`. `held`: the
/// evidence that the read held.
// verus-lint: allow(bytes): the code is the core's Launch.digest, and `v` has the outbox's host bytes, as `HostWorkEntry` holds them
#[verifier::opaque]
pub(super) open spec fn host_did<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    j: usize,
    call: (EventRef, Seq<u8>),
    v: (DevRange, Seq<u8>),
    last: Done,
    held: Seq<&Done>,
) -> bool {
    let (h0, h1) = (s0.hosts()[j as int], s1.hosts()[j as int]);
    &&& s1.inv() && s1.live() && s1.arena() == s0.arena() && s1.sid() == s0.sid() && s1.devices()
        == s0.devices()
    &&& s1.hosts().len() == s0.hosts().len() && forall|i: int|
        0 <= i < s0.hosts().len() && i != j ==> #[trigger] s1.hosts()[i] == s0.hosts()[i]
    &&& last.tokens() == entry_dones(s0.sid(), h0.host(), h1.log().last()) && h1.host() == h0.host()
    &&& h1.log() == h0.log().push(h1.log().last()) && op_at(h1.log().last(), call.0)
        && h1.log().last()->Op_sent == read_sent(call.1)
    &&& h1.log().last()->Op_waits == held_waits(Seq::empty(), held) && h1.log().last()->Op_known
        == held_known(Seq::empty(), held)
    &&& h1.ran() == h0.ran().push(HostWorkEntry::Read { src: v.0@, bytes: v.1 })
}

/// The list with the read still says what the logs hold, and the read knew its outbox's readback,
/// the last use before it.
proof fn lemma_read_joins<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    s1: Sides<B>,
    last: Done,
    held: Seq<&Done>,
)
    requires
        may_read(p, d, j, call),
        held.len() == 1 && *held[0] == p.landed[0].1.done@.done(),
        host_did(
            p.sides,
            s1,
            j,
            call,
            (B::slot(&p.landed[0].1.slot).range, B::slot(&p.landed[0].1.slot).bytes),
            last,
            held,
        ),
        grew(p.sides, s1),
    ensures
        ({
            let y = entry_now(p, p.sides, j, call);
            listed(p.host, s1, (p.lists.0, p.lists.1.push(y), p.lists.2), d)
                && slot_uses_knew_earlier(s1, (p.lists.0, p.lists.1.push(y)))
        }),
{
    let (((k, i), x), l, y) = (p.landed[0], p.lists, entry_now(p, p.sides, j, call));
    let v = (k as int, i);
    assert(p.landed.len() > 0 && p.busy == busy_ranges(p.in_flight, boxes(p.landed))) by {
        reveal(may_read);
    }
    lemma_read_now(p, d, j, call, held);
    lemma_read_row(p, d, j, call);
    reveal(may_read);
    super::state::lemma_parts_open(p, d);
    lemma_state(p, d);
    reveal(stands);
    assert(outbox_of(p.sides, l.0, p.landed[0]));
    reveal(outbox_of);
    lemma_listed_logged(p.host, p.sides, l, d);
    assert(l.0[k as int].k == k) by {
        reveal(submissions_numbered);
    }
    reveal(host_did);
    coral_runtime_runner::runner::record::lemma_item_parts(p.sides, k, l.0[k as int].ws[i]);
    lemma_first_whole(p);
    lemma_read_named((p.sides, s1), l.0, (x, first_back(p)), v, y, held);
    assert(read_planned(d, s1, l.2, y)) by {
        reveal(read_asks);
        reveal(read_planned);
    }
    lemma_listed_after_read(p.host, (p.sides, s1), l, d, y);
    assert(ref_lt(first_back(p), call.0)) by {
        reveal(read_asks);
    }
    lemma_read_knew(s1, l.0, y);
    lemma_grew_stay(p.sides, s1);
    lemma_last_read((p.sides, s1), (l.0, l.1), y, v);
}

/// **`stands` holds after the read**, and the outbox carries the read's `Done`.
proof fn lemma_read_stands<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    s1: Sides<B>,
    after: Outbox<B>,
    held: Seq<&Done>,
)
    requires
        may_read(p, d, j, call),
        held.len() == 1 && *held[0] == p.landed[0].1.done@.done(),
        after.last@ is Some && B::slot(&after.slot) == B::slot(&p.landed[0].1.slot),
        host_did(
            p.sides,
            s1,
            j,
            call,
            (B::slot(&after.slot).range, B::slot(&after.slot).bytes),
            after.last@->Some_0,
            held,
        ),
    ensures
        ({
            let (y, x) = (entry_now(p, p.sides, j, call), p.landed[0].1);
            let l1 = (p.lists.0, p.lists.1.push(y));
            &&& grew(p.sides, s1) && stands(with_first_outbox_read(p, y), d, s1, p.free)
            &&& box_ok(s1, x.dev as int, after, p.next) && box_listed(s1, after, l1.0, l1.1)
                && box_last(s1, l1, after, x.dev)
        }),
{
    let (((k, i), x), l, y) = (p.landed[0], p.lists, entry_now(p, p.sides, j, call));
    let (s0, l1, p1) = (p.sides, (l.0, l.1.push(y)), with_first_outbox_read(p, y));
    lemma_read_now(p, d, j, call, held);
    lemma_read_row(p, d, j, call);
    assert(path_state(p, d) && s0.live() && p.landed.len() > 0 && p.busy == busy_ranges(
        p.in_flight,
        boxes(p.landed),
    )) by {
        reveal(may_read);
    }
    super::state::lemma_parts_open(p, d);
    lemma_state(p, d);
    assert(ready_for_record(s0, None, p.next) && slots_ready_for_record(s0, p.free, p.next)
        && evidence_listed(s0, p.free, l.0, l.1) && slots_last(s0, (l.0, l.1), p.free)
        && slot_uses_knew_earlier(s0, (l.0, l.1)) && outbox_of(s0, l.0, p.landed[0])) by {
        reveal(stands);
    }
    assert(k < p.next) by {
        reveal(outbox_of);
    }
    reveal(host_did);
    assert(coral_runtime_runner::runner::record::between::landed_ok(
        s0,
        x,
        first_back(p),
        B::slot(&x.slot),
    ) && coral_runtime_runner::runner::record::last_use::readback_is_last_use(
        l.0,
        y.src.addrs(),
        (k as int, i),
    ) && coral_runtime_runner::runner::record::last_use::log_owner_of(l.0, (k as int, i))
        == LogOwner::Device(x.dev)) by {
        reveal(outbox_of);
        lemma_owner_of_is(l.0, (k as int, i));
    }
    lemma_read_done((s0, s1), None, p.next, j as int, call.0, (x, first_back(p)), after);
    lemma_read_joins(p, d, j, call, s1, after.last@->Some_0, held);
    lemma_evidence_read(p.host, (s0, s1), l, d, y, p.free, None);
    lemma_grew_stay(s0, s1);
    lemma_others_unread(p, y);
    lemma_last_unread((s0, s1), (l.0, l.1), y, p.free);
    coral_runtime_runner::runner::record::between::lemma_slots_grew(s0, s1, p.free, p.next, p.next);
    assert(coral_runtime_runner::runner::record::last_use::read_done(s1, y)
        == after.last@->Some_0.tokens()) by {
        lemma_read_done_entry(s1, y);
    }
    lemma_box_back(s1, (l.0, l.1), y, (k as int, i), after, x.dev);
    assert(box_listed(s1, after, l1.0, l1.1)) by {
        assert(l1.1[l.1.len() as int] == y);
        lemma_done_listed_host_read(s1, l1.0, l1.1, l.1.len() as int, after.last@->Some_0.tokens());
    }
    lemma_readers_read(s0, s1, j as int, call.0, k);
    assert(stands(p1, d, s1, p.free)) by {
        lemma_waiting_later(p, d, s1, y);
        lemma_out_grew(s0, s1, (l.0, l.1), p.in_flight);
        lemma_host_cache_slots_unread(p, d, s1, y);
        reveal(stands);
    }
}

/// The other outboxes still wait, and the hosts that only read are still before the next
/// read.
proof fn lemma_waiting_later<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s1: Sides<B>,
    y: LoggedHostRead,
)
    requires
        path_state(p, d) && p.sides.live() && p.landed.len() > 0,
        grew(p.sides, s1),
        coral_runtime_runner::runner::record::between::readers_before(
            s1,
            record_start((p.landed[0].0.0 + 1) as nat),
        ),
    ensures
        forall|m: int|
            0 <= m < with_first_outbox_read(p, y).landed.len() ==> #[trigger] outbox_of(
                s1,
                p.lists.0,
                with_first_outbox_read(p, y).landed[m],
            ),
        coral_runtime_runner::runner::record::between::readers_before(
            s1,
            readers_until(with_first_outbox_read(p, y)),
        ),
        submission_tickets_current(p.sides, p.lists.0, p.in_flight),
{
    let first = first_waiting(p.in_flight, p.next);
    super::state::lemma_parts_open(p, d);
    reveal(stands);
    assert forall|m: int|
        0 <= m < with_first_outbox_read(p, y).landed.len() implies #[trigger] outbox_of(
        s1,
        p.lists.0,
        with_first_outbox_read(p, y).landed[m],
    ) by {
        assert(with_first_outbox_read(p, y).landed[m] == p.landed[m + 1]);
        lemma_waits_grew(p.sides, s1, p.lists.0, p.landed[m + 1]);
    }
    reveal(landed_right);
    assert(p.landed[0].0.0 == first - 1);
    lemma_state(p, d);
}

/// A `Done` with the tokens `knows`, for a refused read. It exists only as a value in a proof:
/// nobody holds it.
proof fn lemma_done_of(knows: ISet<Know>) -> (d: Done)
    requires
        exists|d: Done| #[trigger] d.tokens() == knows,
    ensures
        d.tokens() == knows,
{
    choose|d: Done| #[trigger] d.tokens() == knows
}

/// The range of the outbox that is read is not empty.
proof fn lemma_first_whole<B: Backend, K: HostKernel<B>>(p: PathView<B, K>)
    requires
        p.landed.len() > 0 && still(p, over_path(p, p.sides)) && p.busy == busy_ranges(
            p.in_flight,
            boxes(p.landed),
        ),
    ensures
        B::slot(&p.landed[0].1.slot).range.len() > 0,
{
    reveal(still);
    reveal(slots_owned);
    lemma_busy_has(p.in_flight, boxes(p.landed));
    assert(boxes(p.landed)[0] == p.landed[0].1);
    let (f, r) = (free_ranges(p.free), B::slot(&p.landed[0].1.slot).range);
    let i = choose|i: int| 0 <= i < p.busy.len() && p.busy[i] == r;
    assert((f + p.busy)[f.len() + i] == r);
}

/// The free outboxes lie elsewhere: a slot is free or in use, never both.
proof fn lemma_others_unread<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, y: LoggedHostRead)
    requires
        p.landed.len() > 0 && y.src == B::slot(&p.landed[0].1.slot).range,
        still(p, over_path(p, p.sides)) && p.busy == busy_ranges(p.in_flight, boxes(p.landed)),
    ensures
        forall|d: int, j: int|
            0 <= d < p.free.len() && 0 <= j < p.free[d].reads@.len() ==> B::slot(
                &(#[trigger] p.free[d].reads@[j]).slot,
            ).range.addrs() != y.src.addrs(),
{
    reveal(still);
    reveal(slots_owned);
    lemma_busy_has(p.in_flight, boxes(p.landed));
    assert(boxes(p.landed)[0] == p.landed[0].1);
    lemma_listed_ranges(p.free);
    assert forall|d: int, j: int|
        0 <= d < p.free.len() && 0 <= j < p.free[d].reads@.len() implies B::slot(
        &(#[trigger] p.free[d].reads@[j]).slot,
    ).range.addrs() != y.src.addrs() by {
        lemma_sides_apart(
            free_ranges(p.free),
            p.busy,
            B::slot(&p.free[d].reads@[j].slot).range,
            y.src,
        );
    }
}

/// **The host cache slots are unchanged**: the outbox that the host reads is in use as an outbox,
/// and no slot has two owners, so the host reads no host cache slot.
proof fn lemma_host_cache_slots_unread<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s1: Sides<B>,
    y: LoggedHostRead,
)
    requires
        stands(p, d, p.sides, p.free) && p.sides.inv(),
        p.landed.len() > 0 && y.src == B::slot(&p.landed[0].1.slot).range,
        still(p, over_path(p, p.sides)) && p.busy == busy_ranges(p.in_flight, boxes(p.landed)),
        grew(p.sides, s1) && y.j < p.sides.hosts().len() && s1.devices() == p.sides.devices(),
        s1.hosts()[y.j as int].log() == p.sides.hosts()[y.j as int].log().push(
            s1.hosts()[y.j as int].log().last(),
        ),
        forall|j2: int|
            0 <= j2 < p.sides.hosts().len() && j2 != y.j ==> #[trigger] s1.hosts()[j2]
                == p.sides.hosts()[j2],
    ensures
        host_cache_slots_valid(s1, (p.lists.0, p.lists.1.push(y)), p.free, p.in_flight, p.next),
{
    let (l, l2, ls) = ((p.lists.0, p.lists.1), (p.lists.0, p.lists.1.push(y)), boxes(p.landed));
    reveal(stands);
    lemma_slots_len(p.sides, p.free, p.next);
    lemma_kept_listed_read(p.host, (p.sides, s1), p.lists, d, y);
    assert(all_host_cache_evidence_listed(p.sides, p.free, l.0, l.1)) by {
        reveal(host_cache_slots_valid);
    }
    let (fr, a, b) = (
        free_ranges(p.free),
        flat(p.in_flight, held_at::<B>()),
        ls.map_values(unread_outbox_range::<B>()),
    );
    assert(apart_whole(fr + p.busy)) by {
        reveal(still);
        reveal(slots_owned);
    }
    lemma_busy(p.in_flight, ls);
    lemma_busy_has(p.in_flight, ls);
    assert(b[0] == y.src && b.contains(y.src) && p.busy.contains(y.src)) by {
        assert(ls[0] == p.landed[0].1);
        assert(p.busy[a.len() as int] == b[0]);
    }
    assert(apart_whole(a + b)) by {
        lemma_joined(fr, p.busy);
        broadcast use group_multiset_axioms;

        assert(p.busy.to_multiset().subset_of((fr + p.busy).to_multiset()));
        lemma_part_apart(fr + p.busy, p.busy);
    }
    lemma_listed_ranges(p.free);
    assert forall|e: int, j: int|
        0 <= e < p.free.len() && 0 <= j < p.free[e].kept@.len() implies untouched(
        l,
        l2,
        B::slot(&(#[trigger] p.free[e].kept@[j]).slot).range.addrs(),
    ) by {
        let r = B::slot(&p.free[e].kept@[j].slot).range;
        lemma_sides_apart(fr, p.busy, r, y.src);
        lemma_list_read(l, y, r.addrs());
        reveal(untouched);
    }
    assert forall|i: int, j: int, m: int|
        0 <= i < p.in_flight.len() && 0 <= j < p.in_flight[i].tickets_by_record@.len() && 0 <= m
            < p.in_flight[i].tickets_by_record@[j].kept@.len() implies untouched(
        l,
        l2,
        B::ticket_slot(
            &(#[trigger] p.in_flight[i].tickets_by_record@[j].kept@[m]).1,
        )->Some_0.range.addrs(),
    ) by {
        let r = B::ticket_slot(&p.in_flight[i].tickets_by_record@[j].kept@[m].1)->Some_0.range;
        lemma_flying_has(p.in_flight[i].tickets_by_record@[j]);
        assert(ticket_slot_ranges(p.in_flight[i].tickets_by_record@[j]).contains(r));
        lemma_flat_has(p.in_flight[i].tickets_by_record@, record_slot_ranges::<B>(), j, r);
        lemma_flat_has(p.in_flight, held_at::<B>(), i, r);
        lemma_sides_apart(a, b, r, y.src);
        lemma_list_read(l, y, r.addrs());
        reveal(untouched);
    }
    lemma_list_read(l, y, y.src.addrs());
    assert(l.0.is_prefix_of(l2.0)) by {
        assert(l2.0.subrange(0, l.0.len() as int) =~= l.0);
    }
    lemma_kept_stands_on((p.sides, s1), l, l2, p.free, p.in_flight, (p.next, p.next));
}

/// **What the read left of the sides `s1`.** `after`: the outbox with its new evidence.
// verus-lint: allow(bytes): the code is the core's Launch.digest, as `read_gives` has it
#[verifier::opaque]
pub(super) open spec fn read_result_valid<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    s1: Sides<B>,
    after: Outbox<B>,
) -> bool {
    let (y, x) = (entry_now(p, p.sides, j, call), p.landed[0].1);
    let (v, l1, h0, h1) = (
        B::slot(&x.slot),
        (p.lists.0, p.lists.1.push(y)),
        p.sides.hosts(),
        s1.hosts(),
    );
    &&& grew(p.sides, s1) && s1.inv() && s1.live() && stands(
        with_first_outbox_read(p, y),
        d,
        s1,
        p.free,
    )
    &&& finished_from(s1, LogOwner::Host(j), y.n as int) && j < h0.len() && x.dev
        < p.sides.devices().len()
    &&& h1.len() == h0.len() && forall|i: int|
        0 <= i < h1.len() && i != j ==> #[trigger] h1[i] == h0[i]
    &&& h1[j as int].ran() == h0[j as int].ran().push(
        HostWorkEntry::Read { src: v.range@, bytes: v.bytes },
    ).push(HostWorkEntry::Saw)
    &&& listed_read(s1, y) && B::slot(&after.slot) == v && box_ok(s1, x.dev as int, after, p.next)
        && box_listed(s1, after, l1.0, l1.1)
    &&& box_last(s1, l1, after, x.dev)
}

/// **What is left after a read that an abort made worthless** (`Err` of `Sides::host_read`): the
/// session ended, and the read's entry is the last of its log, with no `Saw` after it. `s2`: the
/// sides that ended. `s1`: the sides before that, on which the path could have continued.
// verus-lint: allow(bytes): the code is the core's Launch.digest, as `read_gives` has it
#[verifier::opaque]
pub(super) open spec fn read_refused<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    s2: Sides<B>,
) -> bool {
    let (y, v, h0, h2) = (
        entry_now(p, p.sides, j, call),
        B::slot(&p.landed[0].1.slot),
        p.sides.hosts(),
        s2.hosts(),
    );
    &&& may_read(p, d, j, call) && s2.inv() && !s2.live()
    &&& j < h0.len() && h2.len() == h0.len() && forall|i: int|
        0 <= i < h0.len() && i != j ==> #[trigger] h2[i] == h0[i]
    &&& h2[j as int].ran() == h0[j as int].ran().push(
        HostWorkEntry::Read { src: v.range@, bytes: v.bytes },
    )
    &&& exists|s1: Sides<B>| #[trigger]
        stands(with_first_outbox_read(p, y), d, s1, p.free) && grew(p.sides, s1) && s1.inv()
            && quiet(s1, s2)
}

/// **Reads outbox `x`, the first that waits**, on host side `j`, and notes that as seen. `Err`: an
/// abort began meanwhile. Then the outbox is unchanged and unread, and the session has ended.
pub(super) fn read_first<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    x: FinishedReadback<B>,
    j: usize,
    call: Ghost<(EventRef, Seq<u8>)>,
    g: Ghost<(PathView<B, K>, Deployment)>,
) -> (r: Result<(HostReadBytes, Outbox<B>), (Fault, FinishedReadback<B>)>)
    requires
        may_read(g@.0, g@.1, j, call@) && *old(sides) == g@.0.sides && x == g@.0.landed[0].1,
    ensures
        r matches Ok((bytes, after)) ==> read_result_valid(
            g@.0,
            g@.1,
            j,
            call@,
            *final(sides),
            after,
        ) && {
            let (h, v) = (g@.0.sides.hosts()[j as int], B::slot(&x.slot));
            bytes@ == v.bytes && bytes.of() == (ReadOf {
                host_id: h.host(),
                n: h.ran().len(),
                at: call@.0,
                src: v.range,
            })
        },
        r is Err ==> read_refused(g@.0, g@.1, j, call@, *final(sides)),
{
    let ghost (p, d, s0, x0) = (g@.0, g@.1, *sides, x);
    let ghost v0 = (B::slot(&x.slot).range, B::slot(&x.slot).bytes);
    let dev = x.dev;
    let (slot, done) = (x.slot, x.done);
    let at = Ghost(B::slot(&slot).range);
    let tracked was = done.get();
    let tracked held = one_of(was.held_done());
    proof {
        lemma_read_now(p, d, j, call@, held);
    }
    let (last, (bytes, slot)) = match sides.host_read(
        (dev, j),
        (Ghost(call@.0), Ghost(call@.1)),
        at,
        slot,
        Tracked(held),
    ) {
        Ok(got) => got,
        Err((f, slot, read)) => {
            proof {
                let (h0, h1) = (s0.hosts()[j as int], read@.hosts()[j as int]);
                let last = lemma_done_of(entry_dones(s0.sid(), h0.host(), h1.log().last()));
                assert(host_did(
                    s0,
                    read@,
                    j,
                    call@,
                    (B::slot(&x0.slot).range, B::slot(&x0.slot).bytes),
                    last,
                    held,
                )) by {
                    reveal(host_did);
                    reveal(host_read_logged);
                }
                lemma_read_refused(
                    p,
                    d,
                    j,
                    call@,
                    (read@, *sides),
                    Outbox { slot, last: Tracked(Some(last)) },
                    held,
                );
            }
            return Err((f, FinishedReadback { dev, slot, done: Tracked(was) }));
        },
    };
    let after = Outbox { slot, last: Tracked(Some(last.get())) };
    let ghost s1 = *sides;
    let ghost y = entry_now(p, p.sides, j, call@);
    proof {
        assert(host_did(
            s0,
            s1,
            j,
            call@,
            (B::slot(&x0.slot).range, B::slot(&x0.slot).bytes),
            after.last@->Some_0,
            held,
        )) by {
            reveal(host_did);
            reveal(host_read_logged);
        }
        lemma_read_stands(p, d, j, call@, s1, after, held);
        s1.lemma_ran_lens();
        s0.lemma_ran_lens();
    }
    let tracked seen = one_of(after.last.borrow().tracked_borrow());
    let ghost n = y.n as int;
    proof {
        reveal(host_did);
        assert(s1.hosts()[j as int].log()[n] == s1.hosts()[j as int].log().last());
        lemma_may_note_host(s1, j, n, seen);
    }
    sides.host_saw(j, Tracked(seen));
    proof {
        let (s2, owner, l1) = (*sides, LogOwner::Host(j), (p.lists.0, p.lists.1.push(y)));
        lemma_noted_host(s1, s2, j, n, seen);
        lemma_host_holds(s1, j, n);
        assert(listed(p.host, s1, (l1.0, l1.1, p.lists.2), d)) by {
            reveal(stands);
        }
        lemma_box_noted(
            p.host,
            (s1, s2),
            (l1.0, l1.1, p.lists.2),
            d,
            (owner, n),
            (after, dev as int, p.next),
        );
        lemma_stands_noted(with_first_outbox_read(p, y), d, s1, s2, p.free, (owner, n));
        lemma_grew_stay(s1, s2);
        assert(slot_uses_knew_earlier(s1, l1)) by {
            reveal(stands);
        }
        lemma_box_grew((s1, s2), l1, after, dev);
        lemma_grew_trans(s0, s1, s2);
        lemma_finished_from(s2, owner, n, n);
        lemma_read_ran(p, d, j, call@, (s1, s2), v0);
        reveal(read_result_valid);
    }
    Ok((bytes, after))
}

/// **After a refused read.** `s.0`: the sides with the read's entry. `s.1`: the same sides after
/// they ended. `after`: the outbox with the `Done` that the entry would have, a value that nobody
/// holds.
proof fn lemma_read_refused<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    s: (Sides<B>, Sides<B>),
    after: Outbox<B>,
    held: Seq<&Done>,
)
    requires
        may_read(p, d, j, call),
        held.len() == 1 && *held[0] == p.landed[0].1.done@.done(),
        after.last@ is Some && B::slot(&after.slot) == B::slot(&p.landed[0].1.slot),
        host_did(
            p.sides,
            s.0,
            j,
            call,
            (B::slot(&after.slot).range, B::slot(&after.slot).bytes),
            after.last@->Some_0,
            held,
        ),
        s.1.inv() && !s.1.live() && s.1.devices() == s.0.devices() && s.1.hosts() == s.0.hosts(),
        s.1.arena() == s.0.arena() && s.1.sid() == s.0.sid(),
    ensures
        read_refused(p, d, j, call, s.1),
{
    lemma_read_stands(p, d, j, call, s.0, after, held);
    lemma_read_now(p, d, j, call, held);
    reveal(host_did);
    super::lemma_ended_quiet(s.0, s.1);
    assert(stands(with_first_outbox_read(p, entry_now(p, p.sides, j, call)), d, s.0, p.free));
    reveal(read_refused);
}

/// **The host logged the read and ran it**, and this still holds once the read was noted as
/// seen. `v`: the outbox's range and bytes.
proof fn lemma_read_ran<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    s: (Sides<B>, Sides<B>),
    v: (DevRange, Seq<u8>),
)
    requires
        may_read(p, d, j, call) && p.sides.inv() && j < p.sides.hosts().len() && v.0 == B::slot(
            &p.landed[0].1.slot,
        ).range,
        v.0.device() == p.sides.hosts()[j as int].host(),
        s.0.hosts().len() == p.sides.hosts().len() && s.1.hosts().len() == s.0.hosts().len(),
        ({
            let (h0, h1, h2) = (
                p.sides.hosts()[j as int],
                s.0.hosts()[j as int],
                s.1.hosts()[j as int],
            );
            &&& h1.host() == h0.host() && h2.host() == h1.host()
            &&& h1.log() == h0.log().push(h1.log().last()) && op_at(h1.log().last(), call.0)
                && h2.log() == h1.log().push(h2.log().last())
            &&& h1.ran() == h0.ran().push(HostWorkEntry::Read { src: v.0@, bytes: v.1 }) && h2.ran()
                == h1.ran().push(HostWorkEntry::Saw)
        }),
    ensures
        listed_read(s.1, entry_now(p, p.sides, j, call)),
{
    p.sides.lemma_ran_lens();
    let (n, h2) = (p.sides.hosts()[j as int].log().len(), s.1.hosts()[j as int]);
    assert(h2.log()[n as int] == s.0.hosts()[j as int].log().last());
    assert(h2.ran()[n as int] == (HostWorkEntry::Read { src: v.0@, bytes: v.1 }));
    reveal(listed_read);
}

/// An `Op` of a host log holds its occurrence, in terms of `log_of`.
proof fn lemma_host_holds<B: Backend>(s: Sides<B>, j: usize, n: int)
    requires
        j < s.hosts().len() && 0 <= n < s.hosts()[j as int].log().len()
            && s.hosts()[j as int].log()[n] is Op,
    ensures
        coral_spec::execution::run::entry_has(
            coral_runtime_runner::runner::record::log_of(s, LogOwner::Host(j))[n],
            s.hosts()[j as int].log()[n]->Op_at,
        ),
{
    coral_runtime_runner::runner::record::listed::lemma_log_of_owners(s);
    reveal(coral_spec::execution::run::entry_has);
    assert(coral_runtime_runner::runner::record::owner_in(s, LogOwner::Host(j)));
}

/// An outbox that waits still waits when the logs grow.
proof fn lemma_waits_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    recs: Seq<coral_runtime_runner::runner::record::kept::InvocationSubmission>,
    x: ((nat, int), FinishedReadback<B>),
)
    requires
        outbox_of(s0, recs, x),
        grew(s0, s1),
    ensures
        outbox_of(s1, recs, x),
{
    reveal(outbox_of);
    let ((k, i), l) = x;
    coral_runtime_runner::runner::record::between::lemma_finished_readback_grew(
        s0,
        s1,
        l,
        occurrence(k, recs[k as int].ws[i]),
        B::slot(&l.slot),
    );
}

// ---------------------------------------------------------------- The outbox is free again
/// Adds the outbox to the free ones of its device. `r`: that device's slots afterwards.
pub(super) fn put_box<B: Backend>(
    free: &mut Vec<TransferSlots<B>>,
    dev: usize,
    after: Outbox<B>,
) -> (r: Ghost<TransferSlots<B>>)
    requires
        dev < old(free)@.len(),
    ensures
        final(free)@ == old(free)@.update(dev as int, r@),
        r@.reads@ == old(free)@[dev as int].reads@.push(after) && r@.stage@ == old(
            free,
        )@[dev as int].stage@ && r@.kept@ == old(free)@[dev as int].kept@,
{
    let ghost was = free@;
    let mut to = free.remove(dev);
    to.reads.push(after);
    let r = Ghost(to);
    free.insert(dev, to);
    proof {
        assert(free@ =~= was.update(dev as int, r@));
    }
    r
}

/// **`stands` still holds after the outbox was added to the free ones of its device.**
pub(super) proof fn lemma_box_set<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    dev: usize,
    after: Outbox<B>,
    to: TransferSlots<B>,
)
    requires
        stands(p, d, s, p.free) && dev < p.free.len(),
        box_ok(s, dev as int, after, p.next) && box_listed(s, after, p.lists.0, p.lists.1)
            && box_last(s, (p.lists.0, p.lists.1), after, dev),
        to.reads@ == p.free[dev as int].reads@.push(after) && to.stage@ == p.free[dev as int].stage@
            && to.kept@ == p.free[dev as int].kept@,
    ensures
        stands(p, d, s, p.free.update(dev as int, to)),
{
    reveal(stands);
    let was = p.free[dev as int];
    assert forall|j: int| 0 <= j < to.reads@.len() implies was.reads@.contains(
        #[trigger] to.reads@[j],
    ) || to.reads@[j] == after by {
        if j < was.reads@.len() {
            assert(to.reads@[j] == was.reads@[j]);
        }
    }
    assert forall|j: int| 0 <= j < to.stage@.len() implies was.stage@.contains(
        #[trigger] to.stage@[j],
    ) by {
        assert(to.stage@[j] == was.stage@[j]);
    }
    lemma_slots_set(s, p.free, dev as int, to, p.next);
    lemma_evidence_set(s, p.free, dev as int, to, p.lists.0, p.lists.1);
    lemma_last_set(s, (p.lists.0, p.lists.1), p.free, dev, to);
    lemma_kept_some(
        s,
        (p.lists.0, p.lists.1),
        (p.free, p.free.update(dev as int, to)),
        p.in_flight,
        p.next,
    );
}

/// `landed_slots`, split after the first outbox.
proof fn lemma_landed_first<B: Backend>(l: Seq<((nat, int), FinishedReadback<B>)>, d: int, n: int)
    requires
        l.len() > 0,
    ensures
        landed_slots(l, d, n) == landed_slots(l.drop_first(), d, n) + if l[0].1.dev == d && B::slot(
            &l[0].1.slot,
        ).range.len() == n {
            1nat
        } else {
            0
        },
{
    let q = |x: ((nat, int), FinishedReadback<B>)|
        x.1.dev == d && B::slot(&x.1.slot).range.len() == n;
    lemma_any_filter(l, q);
    lemma_any_filter(l.drop_first(), q);
    assert(l =~= seq![l[0]] + l.drop_first());
    l.drop_first().lemma_filter_prepend(l[0], q);
}

/// **The clauses that read no log hold once the outbox is free**: it left the waiting outboxes and
/// joined the free ones of its device.
pub(super) proof fn lemma_box_free<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: PathView<B, K>,
    o: SlotCountContext<B>,
    after: Outbox<B>,
    to: TransferSlots<B>,
)
    requires
        still(p, o) && p.landed.len() > 0 && p.busy == busy_ranges(p.in_flight, boxes(p.landed)),
        ({
            let dev = p.landed[0].1.dev as int;
            &&& dev < p.free.len() && to.reads@ == p.free[dev].reads@.push(after) && to.stage@
                == p.free[dev].stage@ && to.kept@ == p.free[dev].kept@
            &&& q.free == p.free.update(dev, to) && B::slot(&after.slot) == B::slot(
                &p.landed[0].1.slot,
            )
        }),
        q.landed == p.landed.drop_first() && q.busy == busy_ranges(q.in_flight, boxes(q.landed))
            && q.in_flight == p.in_flight && q.depth == p.depth && q.next == p.next,
        q.lists.0 == p.lists.0,
    ensures
        still(q, o),
{
    let (dev, r) = (p.landed[0].1.dev as int, B::slot(&after.slot).range);
    reveal(still);
    lemma_box_push(p.free[dev], to, after);
    assert((free_ranges(q.free) + q.busy).to_multiset() == (free_ranges(p.free)
        + p.busy).to_multiset()) by {
        broadcast use group_multiset_axioms;

        lemma_free_put(p.free, dev, to, r);
        lemma_busy(p.in_flight, boxes(p.landed));
        lemma_busy(q.in_flight, boxes(q.landed));
        let (a, b0, b1) = (
            flat(p.in_flight, held_at::<B>()),
            boxes(p.landed).map_values(unread_outbox_range::<B>()),
            boxes(q.landed).map_values(unread_outbox_range::<B>()),
        );
        assert(b0 =~= seq![r] + b1);
        lemma_joined(seq![r], b1);
        lemma_joined(a, b0);
        lemma_joined(a, b1);
        lemma_joined(free_ranges(q.free), q.busy);
        lemma_joined(free_ranges(p.free), p.busy);
        vstd::seq_lib::to_multiset_build(Seq::<DevRange>::empty(), r);
        assert(Seq::<DevRange>::empty().push(r) =~= seq![r]);
        lemma_and_none(seq![r], Seq::<DevRange>::empty());
        assert((free_ranges(q.free) + q.busy).to_multiset() =~= (free_ranges(p.free)
            + p.busy).to_multiset());
    }
    lemma_owned_same(o.count_inputs.0, (p.free, p.busy), (q.free, q.busy), o.given, o.made);
    lemma_box_rows(p, q, o, after, to);
    lemma_box_enough(p, q, o, after, to);
}

/// The outbox still lies on the right host.
proof fn lemma_box_rows<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: PathView<B, K>,
    o: SlotCountContext<B>,
    after: Outbox<B>,
    to: TransferSlots<B>,
)
    requires
        slots_on_rows(o.count_inputs.0, o.devs, p.free, p.in_flight, p.landed) && p.landed.len()
            > 0,
        ({
            let dev = p.landed[0].1.dev as int;
            &&& dev < p.free.len() && to.reads@ == p.free[dev].reads@.push(after) && to.stage@
                == p.free[dev].stage@ && to.kept@ == p.free[dev].kept@
            &&& q.free == p.free.update(dev, to) && B::slot(&after.slot) == B::slot(
                &p.landed[0].1.slot,
            )
        }),
        q.landed == p.landed.drop_first() && q.in_flight == p.in_flight,
    ensures
        slots_on_rows(o.count_inputs.0, o.devs, q.free, q.in_flight, q.landed),
{
    reveal(slots_on_rows);
    let (raw, dev, x) = (
        o.count_inputs.0,
        p.landed[0].1.dev as int,
        |d: int| o.devs[d].view().device.0 as u64,
    );
    assert(on_its_row(raw, x(dev), B::slot(&after.slot).range, true));
    assert forall|d: int, j: int|
        0 <= d < q.free.len() && 0 <= j < q.free[d].stage@.len() implies on_its_row(
        raw,
        x(d),
        B::slot(&(#[trigger] q.free[d].stage@[j]).slot).range,
        false,
    ) by {
        assert(q.free[d].stage@[j] == p.free[d].stage@[j]);
    }
    assert forall|d: int, j: int|
        0 <= d < q.free.len() && 0 <= j < q.free[d].reads@.len() implies on_its_row(
        raw,
        x(d),
        B::slot(&(#[trigger] q.free[d].reads@[j]).slot).range,
        true,
    ) by {
        if !(d == dev && j == p.free[dev].reads@.len()) {
            assert(q.free[d].reads@[j] == p.free[d].reads@[j]);
        }
    }
    assert forall|m: int| 0 <= m < q.landed.len() implies on_its_row(
        raw,
        x((#[trigger] q.landed[m]).1.dev as int),
        B::slot(&q.landed[m].1.slot).range,
        true,
    ) by {
        assert(q.landed[m] == p.landed[m + 1]);
    }
}

/// There are still enough slots.
proof fn lemma_box_enough<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: PathView<B, K>,
    o: SlotCountContext<B>,
    after: Outbox<B>,
    to: TransferSlots<B>,
)
    requires
        slots_enough(o.count_inputs, o.devs, p.free, (p.in_flight, p.landed), (p.depth, p.next))
            && p.landed.len() > 0 && p.free.len() == o.devs.len(),
        ({
            let dev = p.landed[0].1.dev as int;
            &&& dev < p.free.len() && to.reads@ == p.free[dev].reads@.push(after) && to.stage@
                == p.free[dev].stage@ && to.kept@ == p.free[dev].kept@
            &&& q.free == p.free.update(dev, to) && B::slot(&after.slot) == B::slot(
                &p.landed[0].1.slot,
            )
        }),
        q.landed == p.landed.drop_first() && q.in_flight == p.in_flight && q.depth == p.depth
            && q.next == p.next,
    ensures
        slots_enough(o.count_inputs, o.devs, q.free, (q.in_flight, q.landed), (q.depth, q.next)),
{
    let (of, devs, dev) = (o.count_inputs, o.devs, p.landed[0].1.dev as int);
    lemma_box_push(p.free[dev], to, after);
    reveal(slots_enough);
    assert forall|d: int, n: int, k: int|
        0 <= d < devs.len() && 0 <= k < of.0.plans@.len() && k
            != of.1 implies #[trigger] enough_for(
        of,
        devs,
        q.free,
        (q.in_flight, q.landed),
        (q.depth, q.next),
        (d, n, k),
    ) by {
        assert(enough_for(of, devs, p.free, (p.in_flight, p.landed), (p.depth, p.next), (d, n, k)));
        reveal(enough_for);
        lemma_landed_first(p.landed, d, n);
        if d == dev {
            assert(free_slot_count(to, n, true) == free_slot_count(p.free[dev], n, true)
                + if B::slot(&after.slot).range.len() == n {
                1nat
            } else {
                0
            });
            assert(free_slot_count(to, n, false) == free_slot_count(p.free[dev], n, false));
        }
    }
    assert forall|i: int|
        0 <= i < q.in_flight.len() && !crate::session::path::view::is_load_record(
            of.0.den(),
            (#[trigger] q.in_flight[i]).last as int,
        ) && !q.in_flight[i].light implies exists|w: int| #[trigger]
        flying_within(of, devs, q.in_flight[i].tickets_by_record@, w) by {
        let w = lemma_within_at(of, devs, p.free, (p.in_flight, p.landed), (p.depth, p.next), i);
    }
    assert forall|i: int|
        0 <= i < q.in_flight.len() && (
        #[trigger] q.in_flight[i]).light implies crate::session::path::outs::holds_none(
        devs.len() as int,
        q.in_flight[i].tickets_by_record@,
    ) by {
        crate::session::path::groups::enough::lemma_light_at(
            of,
            devs,
            p.free,
            (p.in_flight, p.landed),
            (p.depth, p.next),
            i,
        );
    }
    let k = choose|k: int| #[trigger] landed_within(of, devs, p.landed, k);
    assert(landed_within(of, devs, q.landed, k)) by {
        reveal(landed_within);
        assert forall|d: int, n: int| 0 <= d < devs.len() implies #[trigger] landed_slots(
            q.landed,
            d,
            n,
        ) <= max_submission_slots(of, k, devs[d].view().device.0 as u64, n, true) by {
            lemma_landed_first(p.landed, d, n);
            assert(landed_slots(p.landed, d, n) <= max_submission_slots(
                of,
                k,
                devs[d].view().device.0 as u64,
                n,
                true,
            ));
        }
    }
}

/// **`landed_right` for the outboxes that still wait**, with the sides after the read. The read of
/// the first one is on the list.
pub(super) proof fn lemma_rest_waits<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    s1: Sides<B>,
    y: LoggedHostRead,
)
    requires
        p.landed.len() > 0 && landed_right(
            p.sides,
            p.lists,
            p.landed,
            first_waiting(p.in_flight, p.next),
        ),
        grew(p.sides, s1) && y.rb.0 == first_back(p),
    ensures
        landed_right(
            s1,
            with_first_outbox_read(p, y).lists,
            with_first_outbox_read(p, y).landed,
            first_waiting(p.in_flight, p.next),
        ),
        p.landed[0].0.0 + 1 == first_waiting(p.in_flight, p.next),
{
    let (q, l, first) = (with_first_outbox_read(p, y), p.lists, first_waiting(p.in_flight, p.next));
    reveal(landed_right);
    assert(p.landed[0].0.0 == first - 1);
    assert forall|m: int| 0 <= m < q.landed.len() implies outbox_of(
        s1,
        l.0,
        #[trigger] q.landed[m],
    ) by {
        assert(q.landed[m] == p.landed[m + 1]);
        lemma_waits_grew(p.sides, s1, l.0, p.landed[m + 1]);
    }
    assert forall|k: int, i: int|
        #![trigger l.0[k].ws[i]]
        0 <= k < first && 0 <= i < l.0[k].ws.len() && l.0[k].ws[i].work is Read implies (exists|
        r: int,
    | #[trigger]
        read_of(q.lists, k, i, r)) || exists|m: int|
        0 <= m < q.landed.len() && (#[trigger] q.landed[m]).0 == (k as nat, i) by {
        if exists|r: int| #[trigger] read_of(l, k, i, r) {
            let r = choose|r: int| #[trigger] read_of(l, k, i, r);
            assert(q.lists.1[r] == l.1[r]);
            assert(read_of(q.lists, k, i, r));
        } else {
            let m = choose|m: int|
                0 <= m < p.landed.len() && (#[trigger] p.landed[m]).0 == (k as nat, i);
            if m == 0 {
                assert(q.lists.1[l.1.len() as int] == y);
                assert(read_of(q.lists, k, i, l.1.len() as int));
            } else {
                assert(q.landed[m - 1] == p.landed[m]);
            }
        }
    }
}

} // verus!
