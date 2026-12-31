//! **What a finished submission returns** (`wait_or_read_applied`): its staging slots are free
//! again and its outboxes wait to be read. Once the host has read an outbox, it is free again too.
//! The two calls are `PathParts::wait_oldest` and `PathParts::read_outbox`. Both refuse a path that
//! has ended before they query a GPU, since work that a failed call left half queued may never
//! finish. `whole` returns the oldest submission, one record (`over`, `back`) and one slot
//! (`moves`) at a time. `reads` has the host read.
//!
//! What was seen to finish is noted on the logs at once: an entry on the GPU's log for each ticket
//! (`Sides::saw`), even while outboxes wait, and one on the host's log for each read
//! (`Sides::host_saw`).
use crate::session::path::{PathFault, PathParts};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::host::HostReadBytes;
use coral_runtime_plugin::plugin::StepRule;
use coral_spec::execution::run::EventRef;
#[cfg(verus_keep_ghost)]
use {
    crate::session::control::planned::lemma_planned_one_queue,
    crate::session::host_read::listed_read,
    crate::session::path::close::collected_or_lost,
    crate::session::path::calls::{
        ended_stays, lasts_of, path_later, read_asks, read_gives, reads_landed, wait_gives,
    },
    crate::session::path::each_table::lemma_tables_same,
    crate::session::path::groups::*,
    crate::session::path::lists::{lemma_lists_stay, reads_with},
    crate::session::path::host_cache_slot_steps::lemma_same_said,
    crate::session::path::host_cache_slot_table::{
        homes_and_fills_same, table_right, HostCacheSlots,
    },
    crate::session::path::host_cache_slot_changes::{
        host_cache_table_right, lemma_host_cache_table_unchanged,
    },
    crate::session::path::prepare::lemma_ready_later,
    crate::session::path::released_slots::moves::{boxes, counted, in_order_back, over_path},
    crate::session::path::released_slots::over::noted_more,
    crate::session::path::released_slots::stands::{
        lemma_quiet_same, lemma_quiet_trans, quiet, stands,
    },
    crate::session::path::released_slots::state::*,
    crate::session::path::released_slots::whole::submission_released,
    crate::session::path::{busy_ranges, PathNotes},
    crate::session::path::view::{PathTables, PathView},
    coral_runtime_runner::runner::record::between::{
        grew, lemma_grew_facts, lemma_grew_trans, listed_events,
    },
    coral_runtime_runner::runner::record::kept::LoggedHostRead,
    coral_runtime_runner::runner::record::between::{
        lemma_grew_ended, lemma_listed_quiet, one_queue_each,
    },
    coral_runtime_runner::runner::record::listed::listed,
    coral_runtime_runner::runner::sides::Sides,
    coral_runtime_runner::runner::record::between::{
        box_listed, box_ok, finished_from, FinishedReadback,
    },
    coral_runtime_runner::runner::record::last_use::box_last,
    coral_runtime_runner::runner::record::{LogOwner, Outbox, TransferSlots},
    coral_runtime_plugin::plugin::host::ReadOf,
    coral_spec::execution::plan_verifier::Deployment,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::session::path::ends::{ends_right, lemma_ends_later};
#[cfg(verus_keep_ghost)]
use crate::session::path::ends_kept::{lemma_ends_seen, lemma_one_kind, one_kind_each};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{between::ready_for_record, listed::lemma_listed_logged};
#[cfg(verus_keep_ghost)]
use crate::session::path::ends::QueueEnds;

mod all_seen;
mod record_slots;
mod release_load_staging;
pub(super) mod moves;
pub(super) mod over;
mod reads;
pub mod seen;
pub mod stands;
mod state;
mod whole;

verus! {

/// **What a wait (`x`: `None`) or a host read `x` did to a path**, on `Ok` and on `Err`: the logs
/// grew, the list still says what they hold, and only the slots, the submissions in flight, the
/// outboxes that wait, the ends of the queues and what was seen may have changed otherwise. A path
/// that had ended is unchanged. The file of each group proves that the group still holds.
#[verifier::opaque]
pub(super) open spec fn wait_or_read_applied<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    x: Option<LoggedHostRead>,
) -> bool {
    let (s0, s1) = (p0.sides, p1.sides);
    &&& grew(s0, s1) && (s1.live() ==> s0.live()) && (!s0.live() ==> s1 == s0 && x is None)
    &&& listed(p1.host, s1, p1.lists, d)
    &&& p1 == PathView {
        sides: s1,
        lists: (p0.lists.0, p1.lists.1, p0.lists.2),
        free: p1.free,
        in_flight: p1.in_flight,
        busy: p1.busy,
        landed: p1.landed,
        finished_records: p1.finished_records,
        ends: p1.ends,
        ..p0
    }
    &&& match x {
        None => p1.lists.1 == p0.lists.1 && s1.hosts() == s0.hosts(),
        Some(y) => p1.lists.1 == p0.lists.1.push(y) && host_read_once(p0, p1, y),
    }
}

/// Host side `y.j` ran the read `y` and then noted that it saw the read finish. The other host
/// sides are unchanged. If the path is still live, the read returned as many bytes as the outbox
/// has. If the path ended because an abort began before the read was over, the read may be there
/// without the note.
pub(super) open spec fn host_read_once<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    y: LoggedHostRead,
) -> bool {
    let (h0, h1) = (p0.sides.hosts(), p1.sides.hosts());
    &&& y.j < h0.len() && h1.len() == h0.len() && y.n == h0[y.j as int].ran().len()
    &&& forall|j: int| 0 <= j < h0.len() && j != y.j ==> #[trigger] h1[j] == h0[j]
    &&& exists|bytes: Seq<u8>| #[trigger]
        read_back(p1.sides, y, bytes) && (p1.sides.live() ==> bytes.len() == y.src.len()) && {
            let ran = h0[y.j as int].ran().push(HostWorkEntry::Read { src: y.src@, bytes });
            h1[y.j as int].ran() == ran.push(HostWorkEntry::Saw) || !p1.sides.live()
                && h1[y.j as int].ran() == ran
        }
}

/// What each host side ran after a wait or a read: what it had run before, and after that no host
/// unit.
pub(super) proof fn lemma_came_back_ran<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    x: Option<LoggedHostRead>,
)
    requires
        wait_or_read_applied(p0, p1, d, x),
    ensures
        x matches Some(y) ==> was_read(p1.sides, y),
        forall|j: int|
            0 <= j < p0.sides.hosts().len() ==> (#[trigger] p0.sides.hosts()[j]).ran().is_prefix_of(
                p1.sides.hosts()[j].ran(),
            ),
        forall|j: int, n: int|
            0 <= j < p0.sides.hosts().len() && p0.sides.hosts()[j].ran().len() <= n
                < p1.sides.hosts()[j].ran().len() ==> !((
            #[trigger] p1.sides.hosts()[j].ran()[n]) is Unit),
{
    reveal(wait_or_read_applied);
    reveal(was_read);
    let (h0, h1) = (p0.sides.hosts(), p1.sides.hosts());
    assert forall|j: int| 0 <= j < h0.len() implies (#[trigger] h0[j]).ran().is_prefix_of(
        h1[j].ran(),
    ) by {
        assert(h1[j].ran().subrange(0, h0[j].ran().len() as int) =~= h0[j].ran());
    }
}

/// `path_later` holds for a path in which only what a wait or a read may change has changed.
proof fn lemma_later<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    x: Option<LoggedHostRead>,
)
    requires
        wait_or_read_applied(p0, p1, d, x),
        p0.finished_records <= p1.finished_records,
    ensures
        path_later(p0, p1),
{
    lemma_came_back_ran(p0, p1, d, x);
    reveal(wait_or_read_applied);
    lemma_grew_facts(p0.sides, p1.sides);

    assert(p0.lists.0.subrange(0, p0.lists.0.len() as int) =~= p0.lists.0);
    assert(p0.lists.2.subrange(0, p0.lists.2.len() as int) =~= p0.lists.2);
    assert(p1.lists.1.subrange(0, p0.lists.1.len() as int) =~= p0.lists.1);
    assert(p0.homes.log().subrange(0, p0.homes.log().len() as int) =~= p0.homes.log());
    assert(p0.names.names().subrange(0, p0.names.names().len() as int) =~= p0.names.names());
    lemma_tables_same(p0.tables);
    crate::session::path::ends::lemma_handed_one(p0.finished_at_submission, p0.finished_records);
    reveal(path_later);
}

// ---------------------------------------------------------------- What a wait left
/// The path after a wait that returned nothing: the same path with the sides `s`.
pub(super) open spec fn with_sides<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    s: Sides<B>,
) -> PathView<B, K> {
    PathView { sides: s, ..p }
}

/// **After a wait that found the work unfinished, or that failed**, nothing was returned, and the
/// groups hold.
proof fn lemma_nothing_back<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    s: Sides<B>,
    d: Deployment,
)
    requires
        path_state(p0, d) && p0.sides.live(),
        quiet(p0.sides, s) && s.inv(),
        s.live() ==> stands(p0, d, s, p0.free),
    ensures
        wait_or_read_applied(p0, with_sides(p0, s), d, None),
        path_state(with_sides(p0, s), d),
{
    let p1 = with_sides(p0, s);
    lemma_state(p0, d);
    reveal(quiet);
    lemma_listed_quiet(p0.host, p0.sides, s, p0.lists, d);
    assert(wait_or_read_applied(p0, p1, d, None)) by {
        reveal(wait_or_read_applied);
    }
    lemma_parts_open(p0, d);
    if s.live() {
        reveal(still);
        assert(landed_right(s, p1.lists, p1.landed, first_waiting(p1.in_flight, p1.next))) by {
            reveal(landed_right);
            reveal(stands);
        }
        assert(still(p1, over_path(p1, p0.sides)) && stands(p1, d, s, p1.free)) by {
            reveal(stands);
        }
        lemma_parts_close(p1, d, p0.sides);
    } else {
        lemma_slots_ended(p0, p1, d);
    }
    lemma_seen_same(p0, s, d);
    lemma_lists_stay(p0, p1, d, None);
    lemma_state_back(p0, p1, d, None);
}

/// **After a wait whose submission finished.** `s1`: the sides once each ticket was noted. `q`: the
/// path that `release_submission_slots` left.
proof fn lemma_all_back<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    s1: Sides<B>,
    q: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d) && p0.sides.live() && p0.in_flight.len() > 0 && p0.landed.len() == 0,
        noted_more((p0, d, 0), p0.sides, s1) && quiet(s1, p1.sides) && p1.sides.inv(),
        submission_released(p0, q, d, p1.sides, over_path(p0, p0.sides)),
        forall|k: int|
            first_of(p0.in_flight[0]) <= k <= p0.in_flight[0].last ==> all_seen::record_done(
                s1,
                #[trigger] p0.lists.0[k],
            ),
        p1 == (PathView {
            sides: p1.sides,
            free: q.free,
            in_flight: q.in_flight,
            landed: q.landed,
            busy: busy_ranges(q.in_flight, boxes(q.landed)),
            finished_records: if q.landed.len() == 0 {
                (p0.in_flight[0].last + 1) as nat
            } else {
                p0.finished_records
            },
            ends: p1.ends,
            ..p0
        }),
        ends_right(s1, p0.lists.0, p1.ends, (p0.next, (p0.in_flight[0].last + 1) as nat)),
    ensures
        wait_or_read_applied(p0, p1, d, None),
        path_state(p1, d) && p1.sides.live() && p0.finished_records <= p1.finished_records,
        reads_landed(p1, p0.in_flight[0].last as nat),
{
    let s = p1.sides;
    lemma_state(p0, d);
    lemma_oldest_there(p0, d);
    reveal(submission_released);
    reveal(noted_more);
    assert(grew(p0.sides, s) && s.hosts() == p0.sides.hosts()) by {
        reveal(quiet);
        lemma_grew_trans(p0.sides, s1, s);
    }
    assert(stands(p1, d, s, p1.free)) by {
        reveal(stands);
    }
    assert(wait_or_read_applied(p0, p1, d, None) && s.live()) by {
        reveal(stands);
        reveal(wait_or_read_applied);
    }
    lemma_parts_open(p0, d);
    assert(still(p1, over_path(p1, p0.sides))) by {
        crate::session::path::outs::lemma_steps_less(p0.in_flight);
        reveal(still);
    }
    lemma_parts_close(p1, d, p0.sides);
    assert(listed(p1.host, s, p1.lists, d)) by {
        reveal(stands);
    }
    lemma_lists_stay(p0, p1, d, None);
    assert forall|k: int|
        first_waiting(p0.in_flight, p0.next) <= k < first_waiting(
            p1.in_flight,
            p1.next,
        ) implies all_seen::record_done(s, #[trigger] p1.lists.0[k]) by {
        assert(all_seen::record_done(s1, p0.lists.0[k]));
        reveal(quiet);
        all_seen::lemma_done_grew(s1, s, p0.lists.0[k]);
    }
    assert(first_waiting(p0.in_flight, p0.next) == first_of(p0.in_flight[0]) && first_waiting(
        p1.in_flight,
        p1.next,
    ) == p0.in_flight[0].last + 1);
    lemma_seen_join(p0, p1, d, None);
    assert(grew(s1, s)) by {
        reveal(quiet);
    }
    assert(s1.live() && listed(p0.host, s1, p0.lists, d) && ready_for_record(s, None, p1.next)) by {
        reveal(stands);
    }
    lemma_listed_logged(p0.host, s1, p0.lists, d);
    assert(p0.lists.0.subrange(0, p0.lists.0.len() as int) =~= p0.lists.0);
    lemma_ends_later(
        (s1, s),
        (p0.lists.0, p0.lists.0),
        p1.ends,
        (p0.next, p1.next),
        (p0.in_flight[0].last + 1) as nat,
    );
    lemma_state_back(p0, p1, d, None);
    assert(p0.finished_records <= p1.finished_records) by {
        lemma_seen_before(p0, d);
    }
    lemma_reads_landed(p0, p1, d);
}

/// No record counts as seen from the first one that nobody waited for onwards.
pub(super) proof fn lemma_seen_before<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p, d) && p.sides.live(),
    ensures
        p.finished_records <= first_waiting(p.in_flight, p.next),
{
    reveal(path_state);
    reveal(seen_right);
}

/// The outboxes that wait are all those of the last record of the submission that was waited for.
proof fn lemma_reads_landed<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p1, d) && p1.sides.live() && p0.in_flight.len() > 0,
        first_waiting(p1.in_flight, p1.next) == p0.in_flight[0].last + 1,
        p1.landed.len() == listed_events(
            p1.lists.0[p0.in_flight[0].last as int].ws,
            true,
            p1.lists.0[p0.in_flight[0].last as int].ws.len() as int,
        ).len(),
    ensures
        reads_landed(p1, p0.in_flight[0].last as nat),
{
    reveal(path_state);
    reveal(slots_right);
    reveal(landed_right);
    reveal(reads_landed);
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// The number of submissions in flight.
    pub fn submissions_in_flight(&self) -> (n: usize)
        ensures
            n == self@.in_flight.len(),
    {
        proof {
            reveal(PathParts::view);
        }
        self.out.len()
    }

    /// The largest number of submissions that may be in flight at once.
    pub fn depth(&self) -> (n: usize)
        ensures
            n == self@.depth,
    {
        proof {
            reveal(PathParts::view);
        }
        self.depth
    }

    /// The number of the next record.
    pub fn next_record(&self) -> (n: u64)
        ensures
            n == self@.next,
    {
        proof {
            reveal(PathParts::view);
        }
        self.next
    }

    /// **The view after a wait or a read**: the fields that the call wrote, and the others
    /// unchanged.
    proof fn lemma_view_back(&self, now: &Self)
        requires
            *now == (PathParts {
                sides: now.sides,
                table: now.table,
                free: now.free,
                out: now.out,
                landed: now.landed,
                host_cache_slots: now.host_cache_slots,
                ends: now.ends,
                notes: now.notes,
                ..*self
            }),
            now.notes@ == (PathNotes {
                lists: now.notes@.lists,
                seen: now.notes@.seen,
                landed: now.notes@.landed,
                ..self.notes@
            }),
        ensures
            now@ == (PathView {
                sides: now.sides,
                lists: now.notes@.lists,
                free: now.free@,
                in_flight: now.out@,
                busy: busy_ranges(now.out@, now.landed@),
                landed: Seq::new(
                    now.landed@.len(),
                    |i: int| (now.notes@.landed[i], now.landed@[i]),
                ),
                finished_records: now.notes@.seen,
                ends: now.ends@,
                ..self@
            }),
    {
        reveal(PathParts::view);
    }

    /// The parts of the view that the bodies read.
    proof fn lemma_view_slots(&self)
        ensures
            self@.sides == self.sides && self@.free == self.free@ && self@.in_flight == self.out@
                && self@.landed.len() == self.landed@.len(),
            boxes(self@.landed) == self.landed@ && self@.busy == busy_ranges(
                self.out@,
                boxes(self@.landed),
            ) && self@.lists == self.notes@.lists,
            self@.ends == self.ends@ && self@.finished_records == self.notes@.seen && self@.tables
                == self.notes@.tables,
            forall|i: int|
                0 <= i < self.landed@.len() ==> #[trigger] self@.landed[i] == (
                    self.notes@.landed[i],
                    self.landed@[i],
                ),
    {
        reveal(PathParts::view);
        assert(boxes(self@.landed) =~= self.landed@);
    }

    /// The view after only the sides changed, and the table state possibly was dropped.
    proof fn lemma_only_sides(&self, now: &Self)
        requires
            *now == (PathParts { sides: now.sides, table: now.table, ..*self }),
        ensures
            now@ == with_sides(self@, now.sides),
    {
        self.lemma_view_back(now);
        self.lemma_view_slots();
        now.lemma_view_slots();
        assert(now@.landed =~= self@.landed);
    }

    /// What the path keeps about every plan still holds after a wait.
    proof fn lemma_still_ready(&self, now: &Self)
        requires
            self.ready() && now.startup == self.startup && now.takes == self.takes && now.covered
                == self.covered && self@.finished_records <= now@.finished_records,
            wait_or_read_applied(self@, now@, self.startup.served().d(), None),
            host_cache_table_right(now.host_cache_slots.by_gpu@, now@),
        ensures
            now.ready(),
    {
        lemma_later(self@, now@, self.startup.served().d(), None);
        lemma_ready_later(self@, now@, self.takes@);
        reveal(wait_or_read_applied);
    }

    /// **Marks every record in flight as lost**, for a close. If a live path has a submission in
    /// flight or an outbox that nobody read, this ends the path. A path with nothing in flight, or
    /// one that has ended, is unchanged.
    #[allow(clippy::len_zero, reason = "Verus has no specification for VecDeque::is_empty")]
    pub fn mark_lost(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).startup() == old(self).startup(),
            collected_or_lost(final(self).view()),
            final(self).view().sides.devices() == old(self).view().sides.devices(),
    {
        proof {
            self.lemma_view_slots();
            reveal(table_kept);
        }
        if self.table.is_some() && (self.out.len() != 0 || self.landed.len() != 0) {
            self.end_now();
        }
    }

    /// Ends the path and changes nothing else.
    fn end_now(&mut self)
        requires
            old(self).inv() && old(self).sides.live(),
        ensures
            final(self).inv() && !final(self)@.sides.live() && final(self).table is None
                && final(self).startup == old(self).startup,
            final(self)@ == with_sides(old(self)@, final(self)@.sides) && wait_or_read_applied(
                old(self)@,
                final(self)@,
                old(self).startup.served().d(),
                None,
            ),
            final(self)@.sides.devices() == old(self)@.sides.devices(),
    {
        let ghost me = *self;
        let ghost d = self.startup.served().d();
        proof {
            me.lemma_view_slots();
            lemma_state(me@, d);
        }
        self.sides.end();
        self.table = None;
        proof {
            me.lemma_only_sides(&*self);
            lemma_ended_quiet(me.sides, self.sides);
            lemma_nothing_back(me@, self.sides, d);
            lemma_host_cache_table_unchanged(self.host_cache_slots.by_gpu@, me@, self@);
            me.lemma_still_ready(&*self);
            reveal(table_kept);
        }
    }

    /// The view after `q` was returned.
    proof fn lemma_now_back(&self, now: &Self, q: PathView<B, K>)
        requires
            *now == (PathParts {
                sides: now.sides,
                table: now.table,
                free: now.free,
                out: now.out,
                landed: now.landed,
                host_cache_slots: now.host_cache_slots,
                ends: now.ends,
                notes: now.notes,
                ..*self
            }),
            now.notes@ == (PathNotes {
                landed: q.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.0),
                seen: now.notes@.seen,
                ..self.notes@
            }),
            q.free == now.free@ && q.in_flight == now.out@ && boxes(q.landed) == now.landed@,
        ensures
            now@ == (PathView {
                sides: now.sides,
                free: q.free,
                in_flight: q.in_flight,
                landed: q.landed,
                busy: busy_ranges(q.in_flight, boxes(q.landed)),
                finished_records: now.notes@.seen,
                ends: now.ends@,
                ..self@
            }),
    {
        self.lemma_view_back(now);
        self.lemma_view_slots();
        now.lemma_view_slots();
        assert(now@.landed =~= q.landed) by {
            assert forall|i: int| 0 <= i < q.landed.len() implies #[trigger] now@.landed[i]
                == q.landed[i] by {
                assert(boxes(q.landed)[i] == q.landed[i].1);
            }
        }
    }

    /// **The path after its oldest submission was returned**, as the body of
    /// `finish_oldest_submission` left it. `s2`: the sides once each ticket was noted. `q`: what
    /// `release_submission_slots` left of them.
    proof fn lemma_back_done(&self, now: &Self, s2: Sides<B>, q: PathView<B, K>, last: u64)
        requires
            self.inv() && self.sides.live() && self@.in_flight.len() > 0 && self@.landed.len() == 0
                && last == self@.in_flight[0].last,
            *now == (PathParts {
                sides: now.sides,
                free: now.free,
                out: now.out,
                landed: now.landed,
                host_cache_slots: now.host_cache_slots,
                ends: now.ends,
                notes: now.notes,
                ..*self
            }),
            ends_right(s2, self@.lists.0, now.ends@, (self@.next, (last + 1) as nat)),
            now.host_cache_slots.by_gpu@.len() > 0 ==> table_right::<B>(
                now.host_cache_slots.by_gpu@,
                now.free@,
            ) && homes_and_fills_same(self.host_cache_slots.by_gpu@, now.host_cache_slots.by_gpu@),
            noted_more((self@, self.startup.served().d(), 0), self.sides, s2) && quiet(
                s2,
                now.sides,
            ) && now.sides.inv(),
            forall|k: int|
                first_of(self@.in_flight[0]) <= k <= self@.in_flight[0].last
                    ==> all_seen::record_done(s2, #[trigger] self@.lists.0[k]),
            submission_released(
                self@,
                q,
                self.startup.served().d(),
                now.sides,
                over_path(self@, self@.sides),
            ),
            q.free == now.free@ && boxes(q.landed) == now.landed@ && now.out@
                == self@.in_flight.drop_first(),
            now.notes@ == (PathNotes {
                landed: q.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.0),
                seen: if q.landed.len() == 0 {
                    (last + 1) as nat
                } else {
                    self@.finished_records
                },
                ..self.notes@
            }),
        ensures
            now.inv(),
            forall|w: bool| #[trigger]
                wait_gives((self@, now@), (self.table, now.table), w, Ok(Some(last))),
    {
        let (p0, d) = (self@, self.startup.served().d());
        self.lemma_view_slots();
        assert(q.in_flight == p0.in_flight.drop_first()) by {
            reveal(submission_released);
        }
        self.lemma_now_back(now, q);
        lemma_all_back(p0, s2, q, now@, d);
        lemma_got_back(p0, now@, d, last, self.table);
        assert(host_cache_table_right(now.host_cache_slots.by_gpu@, now@)) by {
            reveal(host_cache_table_right);
            if now.host_cache_slots.by_gpu@.len() > 0 {
                lemma_same_said(
                    self.host_cache_slots.by_gpu@,
                    now.host_cache_slots.by_gpu@,
                    (p0.lists.0, p0.lists.2),
                );
            }
        }
        self.lemma_still_ready(now);
    }

    /// **Whether all work of the oldest submission has finished**, on every GPU. `wait`: sleeps
    /// until it has. If so, its staging slots are free again, its outboxes wait to be read, and the
    /// result is the number of its last record: the load, or a step's token record. `Ok(None)`:
    /// nothing is in flight, or the work has not finished. All outboxes of the submission before
    /// must have been read. The caller decides how long it keeps asking. A path that has ended
    /// refuses before it queries a GPU.
    pub fn wait_oldest(&mut self, wait: bool) -> (r: Result<Option<u64>, PathFault>)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).startup() == old(self).startup(),
            wait_gives(
                (old(self)@, final(self)@),
                (old(self).table(), final(self).table()),
                wait,
                r,
            ),
    {
        let ghost me = *self;
        let ghost (p0, d) = (self@, self.startup.served().d());
        proof {
            me.lemma_view_slots();
            lemma_state(p0, d);
            reveal(table_kept);
        }
        if self.table.is_none() {
            proof {
                lemma_refused_wait(p0, d, wait, PathFault::Ended);
            }
            return Err(PathFault::Ended);
        }
        if !self.landed.is_empty() {
            self.end_now();
            proof {
                lemma_failed_wait(p0, self@, d, wait, PathFault::OutOfTurn, me.table);
            }
            return Err(PathFault::OutOfTurn);
        }
        if self.submissions_in_flight() == 0 {
            proof {
                lemma_quiet_same(self.sides);
                lemma_parts_open(p0, d);
                lemma_nothing_back(p0, self.sides, d);
                lemma_no_wait(p0, p0, d, wait, me.table);
            }
            return Ok(None);
        }
        proof {
            lemma_parts_open(p0, d);
            lemma_oldest_there(p0, d);
        }
        let over = match whole::observe_submission::<B, K>(
            &mut self.sides,
            self.out.oldest(),
            wait,
            Ghost((p0, d)),
        ) {
            Ok(Some(x)) => x,
            Ok(None) => {
                proof {
                    me.lemma_only_sides(&*self);
                    lemma_nothing_back(p0, self.sides, d);
                    lemma_no_wait(p0, self@, d, wait, me.table);
                    lemma_host_cache_table_unchanged(self.host_cache_slots.by_gpu@, me@, self@);
                    me.lemma_still_ready(&*self);
                }
                return Ok(None);
            },
            Err((device, fault)) => {
                // Its work may still run, so its slots are not freed.
                self.table = None;
                proof {
                    me.lemma_only_sides(&*self);
                    lemma_nothing_back(p0, self.sides, d);
                    lemma_failed_wait(
                        p0,
                        self@,
                        d,
                        wait,
                        PathFault::Observe { device, fault },
                        me.table,
                    );
                    lemma_host_cache_table_unchanged(self.host_cache_slots.by_gpu@, me@, self@);
                    me.lemma_still_ready(&*self);
                    reveal(table_kept);
                }
                return Err(PathFault::Observe { device, fault });
            },
        };
        let last = self.finish_oldest_submission(over, Ghost(me));
        Ok(Some(last))
    }

    /// Notes that the oldest submission has finished (`over`), and returns its slots.
    fn finish_oldest_submission(
        &mut self,
        over: Vec<over::InvocationCompletions<B>>,
        me: Ghost<Self>,
    ) -> (last: u64)
        requires
            me@.inv() && me@.sides.live() && me@@.in_flight.len() > 0 && me@@.landed.len() == 0,
            *old(self) == (PathParts { sides: old(self).sides, ..me@ }),
            quiet(me@.sides, old(self).sides) && old(self).sides.inv() && old(self).sides.live(),
            stands(me@@, me@.startup.served().d(), old(self).sides, me@@.free),
            whole::completions_match_submission(me@@.in_flight[0].tickets_by_record@, over@),
        ensures
            final(self).inv() && final(self).startup == me@.startup && final(self).table
                == me@.table,
            forall|w: bool| #[trigger]
                wait_gives((me@@, final(self)@), (me@.table, final(self).table), w, Ok(Some(last))),
    {
        let ghost (p0, d) = (me@@, me@.startup.served().d());
        let ghost s1 = self.sides;
        proof {
            me@.lemma_view_slots();
            lemma_state(p0, d);
            lemma_parts_open(p0, d);
            lemma_oldest_there(p0, d);
        }
        let tracked mut now = QueueEnds::none();
        proof {
            vstd::modes::tracked_swap(self.ends.borrow_mut(), &mut now);
            lemma_ends_seen(p0, d, s1);
        }
        let ends = whole::submission_noted::<B, K>(
            &mut self.sides,
            self.out.oldest(),
            over.as_slice(),
            Tracked(now),
            Ghost((p0, d)),
        );
        self.ends = ends;
        let ghost s2 = self.sides;
        proof {
            lemma_noted_from(p0, d, s1, s2);
            lemma_ready_back(p0, d, s2);
        }
        let Some(x) = self.out.pop_front() else {
            proof {
                assert(false);
            }
            return 0;
        };
        let last = x.last;
        let q = whole::release_submission_slots::<B, K>(
            &mut self.sides,
            x,
            over,
            &mut self.free,
            &mut self.landed,
            Ghost((p0, d)),
        );
        proof {
            assert(moves::host_cache_slots_extend(p0.free, self.free@)) by {
                reveal(whole::submission_released);
            }
            reveal(host_cache_table_right);
        }
        self.host_cache_slots.back::<B>(last, self.free.as_slice(), Ghost(p0.free));
        self.notes = Ghost(
            PathNotes {
                landed: q@.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.0),
                seen: if q@.landed.len() == 0 {
                    (last + 1) as nat
                } else {
                    p0.finished_records
                },
                ..self.notes@
            },
        );
        proof {
            assert(self.out@ =~= p0.in_flight.drop_first());
            me@.lemma_back_done(&*self, s2, q@, last);
        }
        last
    }
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// The view after the first outbox was read.
    proof fn lemma_now_read(&self, now: &Self, y: LoggedHostRead)
        requires
            *now == (PathParts {
                sides: now.sides,
                table: now.table,
                free: now.free,
                out: now.out,
                landed: now.landed,
                notes: now.notes,
                ..*self
            }),
            now.out == self.out && self@.landed.len() > 0 && now.landed@
                == self.landed@.drop_first(),
            now.notes@ == (PathNotes {
                lists: (self@.lists.0, self@.lists.1.push(y), self@.lists.2),
                landed: self@.landed.drop_first().map_values(
                    |y: ((nat, int), FinishedReadback<B>)| y.0,
                ),
                seen: now.notes@.seen,
                ..self.notes@
            }),
        ensures
            now@ == after_read(self@, y, now.sides, now.free@, now.notes@.seen),
    {
        self.lemma_view_back(now);
        self.lemma_view_slots();
        now.lemma_view_slots();
        assert(now@.landed =~= self@.landed.drop_first());
        assert(boxes(self@.landed.drop_first()) =~= now.landed@);
    }

    /// **The path after a read whose length is not that of its outbox**, as the body of
    /// `read_outbox` left it. `p1`: the view after the read was noted and before the path ended.
    proof fn lemma_lost_now(
        &self,
        now: &Self,
        p1: PathView<B, K>,
        j: usize,
        call: (EventRef, Seq<u8>),
        back: (Outbox<B>, TransferSlots<B>),
        e: PathFault,
    )
        requires
            self.inv() && self.sides.live() && self@.landed.len() > 0,
            *now == (PathParts {
                sides: now.sides,
                table: None,
                free: now.free,
                landed: now.landed,
                notes: now.notes,
                ..*self
            }),
            now.landed@ == self.landed@.drop_first() && now.free@ == p1.free && quiet(
                p1.sides,
                now.sides,
            ) && !now.sides.live(),
            now.notes@ == (PathNotes {
                lists: (
                    self@.lists.0,
                    self@.lists.1.push(reads::entry_now(self@, self@.sides, j, call)),
                    self@.lists.2,
                ),
                landed: self@.landed.drop_first().map_values(
                    |y: ((nat, int), FinishedReadback<B>)| y.0,
                ),
                seen: self@.finished_records,
                ..self.notes@
            }),
            did_read(self@, p1, self.startup.served().d(), j, call, back),
        ensures
            now.inv() && read_gives((self@, now@), (self.table, now.table), j as int, call, Err(e)),
    {
        let y = reads::entry_now(self@, self@.sides, j, call);
        self.lemma_now_read(now, y);
        assert(p1 == after_read(self@, y, p1.sides, p1.free, p1.finished_records)) by {
            reveal(did_read);
        }
        lemma_read_lost((self@, p1, now@), self.startup.served().d(), j, call, back, e, self.table);
        lemma_ready_later(self@, now@, self.takes@);
        lemma_host_cache_table_unchanged(self.host_cache_slots.by_gpu@, self@, now@);
        reveal(table_kept);
    }

    /// **The path after a read that an abort made worthless**, as the body of `read_outbox` left
    /// it: the outbox is at the front of the waiting ones again.
    proof fn lemma_refused_now(&self, now: &Self, j: usize, call: (EventRef, Seq<u8>), e: PathFault)
        requires
            self.inv() && self.sides.live() && self@.landed.len() > 0,
            *now == (PathParts {
                sides: now.sides,
                table: None,
                landed: now.landed,
                notes: now.notes,
                ..*self
            }),
            now.landed@.len() == self.landed@.len(),
            now.notes@ == (PathNotes {
                lists: (
                    self@.lists.0,
                    self@.lists.1.push(reads::entry_now(self@, self@.sides, j, call)),
                    self@.lists.2,
                ),
                ..self.notes@
            }),
            reads::read_refused(self@, self.startup.served().d(), j, call, now.sides),
        ensures
            now.inv() && read_gives((self@, now@), (self.table, now.table), j as int, call, Err(e)),
    {
        self.lemma_view_back(now);
        self.lemma_view_slots();
        now.lemma_view_slots();
        assert(!now.sides.live()) by {
            reveal(reads::read_refused);
        }
        lemma_read_refused((self@, now@), self.startup.served().d(), j, call, e, self.table);
        lemma_ready_later(self@, now@, self.takes@);
        lemma_host_cache_table_unchanged(self.host_cache_slots.by_gpu@, self@, now@);
        reveal(table_kept);
    }

    /// **The host reads the first outbox that waits**, on host side `j`, as occurrence `call.0`,
    /// the plan's read unit, whose code is `call.1`. Returns the bytes that the readback left
    /// there, which name the read. The outbox is then free again. A path that has ended refuses.
    ///
    /// A read whose length is not that of the outbox ends the path: the read is on the log and on
    /// the list, and its bytes are not returned. An abort that began before the read was over ends
    /// the path too (`PathFault::Observe`): the outbox still waits, and nothing follows the read on
    /// the log.
    pub fn read_outbox(&mut self, j: usize, call: Ghost<(EventRef, Seq<u8>)>) -> (r: Result<
        HostReadBytes,
        PathFault,
    >)
        requires
            old(self).inv(),
            read_asks(old(self)@, old(self).startup().served().d(), j as int, call@),
        ensures
            final(self).inv() && final(self).startup() == old(self).startup(),
            read_gives(
                (old(self)@, final(self)@),
                (old(self).table(), final(self).table()),
                j as int,
                call@,
                r,
            ),
    {
        let ghost me = *self;
        let ghost (p0, d) = (self@, self.startup.served().d());
        proof {
            me.lemma_view_slots();
            lemma_state(p0, d);
            reveal(table_kept);
        }
        if self.table.is_none() {
            proof {
                lemma_refused_read(p0, d, j as int, call@, PathFault::Ended);
            }
            return Err(PathFault::Ended);
        }
        if self.landed.is_empty() {
            self.end_now();
            proof {
                lemma_failed_read((p0, self@), d, j as int, call@, PathFault::OutOfTurn, me.table);
            }
            return Err(PathFault::OutOfTurn);
        }
        let x = self.landed.remove(0);
        let dev = x.dev;
        let ghost x0 = x;
        let ghost (x0_range, x0_bytes) = (B::slot(&x.slot).range, B::slot(&x.slot).bytes);
        proof {
            assert(reads::may_read(p0, d, j, call@)) by {
                reveal(reads::may_read);
            }
            assert(p0.landed[0].1 == x0);
        }
        let (bytes, after) = match reads::read_first::<B, K>(
            &mut self.sides,
            x,
            j,
            call,
            Ghost((p0, d)),
        ) {
            Ok(got) => got,
            Err((fault, back)) => {
                self.landed.insert(0, back);
                self.table = None;
                self.notes = Ghost(
                    PathNotes {
                        lists: (
                            p0.lists.0,
                            p0.lists.1.push(reads::entry_now(p0, p0.sides, j, call@)),
                            p0.lists.2,
                        ),
                        ..self.notes@
                    },
                );
                proof {
                    me.lemma_refused_now(
                        &*self,
                        j,
                        call@,
                        PathFault::Observe { device: dev, fault },
                    );
                }
                return Err(PathFault::Observe { device: dev, fault });
            },
        };
        let ghost (s2, after0) = (self.sides, after);
        let ghost y = reads::entry_now(p0, p0.sides, j, call@);
        proof {
            lemma_free_len(p0, d);
            assert(dev < p0.free.len()) by {
                reveal(reads::read_result_valid);
            }
        }
        let whole = bytes.as_slice().len() as u64 == B::slot_range(&after.slot).length();
        let to = reads::put_box(&mut self.free, dev, after);
        self.notes = Ghost(
            PathNotes {
                lists: (p0.lists.0, p0.lists.1.push(y), p0.lists.2),
                landed: p0.landed.drop_first().map_values(
                    |y: ((nat, int), FinishedReadback<B>)| y.0,
                ),
                seen: if p0.landed.len() == 1 {
                    p0.landed[0].0.0 + 1
                } else {
                    p0.finished_records
                },
                ..self.notes@
            },
        );
        proof {
            me.lemma_now_read(&*self, y);
            assert(did_read(p0, self@, d, j, call@, (after0, to@))) by {
                reveal(did_read);
            }
            assert(self.sides.inv() && (whole <==> x0_bytes.len() == x0_range.len())) by {
                reveal(reads::read_result_valid);
            }
        }
        if !whole {
            let got = bytes.as_slice().len();
            let ghost (p1, s1) = (self@, self.sides);
            self.notes = Ghost(PathNotes { seen: p0.finished_records, ..self.notes@ });
            self.sides.end();
            self.table = None;
            proof {
                lemma_ended_quiet(s1, self.sides);
                me.lemma_lost_now(
                    &*self,
                    p1,
                    j,
                    call@,
                    (after0, to@),
                    PathFault::ReadLength { device: dev, got },
                );
            }
            return Err(PathFault::ReadLength { device: dev, got });
        }
        proof {
            lemma_read_back(p0, self@, d, j, call@, (after0, to@), bytes);
            lemma_ready_later(p0, self@, self.takes@);
            lemma_host_read_keeps_host_cache_table(
                self.host_cache_slots.by_gpu@,
                p0,
                self@,
                d,
                j,
                call@,
                (after0, to@),
            );
        }
        Ok(bytes)
    }
}

/// There is one list of free slots for each GPU.
proof fn lemma_free_len<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d) && p.sides.live(),
    ensures
        p.free.len() == p.sides.devices().len(),
{
    lemma_parts_open(p, d);
    reveal(still);
}

/// The path after the read `y`, with the sides `s1` and the free slots `free`.
spec fn after_read<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    y: LoggedHostRead,
    s1: Sides<B>,
    free: Seq<TransferSlots<B>>,
    seen: nat,
) -> PathView<B, K> {
    PathView {
        sides: s1,
        lists: (p.lists.0, p.lists.1.push(y), p.lists.2),
        free,
        landed: p.landed.drop_first(),
        busy: busy_ranges(p.in_flight, boxes(p.landed.drop_first())),
        finished_records: seen,
        ..p
    }
}

/// **What the body of `read_outbox` did.** `back`: the outbox with its new evidence, and the list
/// of its device's free slots.
// verus-lint: allow(bytes): the code is the core's Launch.digest, as `read_gives` has it
#[verifier::opaque]
spec fn did_read<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    back: (Outbox<B>, TransferSlots<B>),
) -> bool {
    let (y, dev) = (reads::entry_now(p0, p0.sides, j, call), p0.landed[0].1.dev as int);
    &&& reads::may_read(p0, d, j, call) && reads::read_result_valid(
        p0,
        d,
        j,
        call,
        p1.sides,
        back.0,
    ) && dev < p0.free.len()
    &&& back.1.reads@ == p0.free[dev].reads@.push(back.0) && back.1.stage@ == p0.free[dev].stage@
        && back.1.kept@ == p0.free[dev].kept@
    &&& p1 == after_read(p0, y, p1.sides, p0.free.update(dev, back.1), p1.finished_records)
    &&& p1.finished_records == if p0.landed.len() == 1 {
        p0.landed[0].0.0 + 1
    } else {
        p0.finished_records
    }
}

/// The bytes that the call returns are those of this read: the slot's bytes, with the host
/// and the read's index there.
// verus-lint: allow(bytes): the code is the core's Launch.digest, as `read_gives` has it
spec fn bytes_of<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    j: usize,
    call: (EventRef, Seq<u8>),
    b: HostReadBytes,
) -> bool {
    let (h, v) = (p.sides.hosts()[j as int], B::slot(&p.landed[0].1.slot));
    b@ == v.bytes && b.of() == (ReadOf {
        host_id: h.host(),
        n: h.ran().len(),
        at: call.0,
        src: v.range,
    })
}

/// The outbox has as many bytes as its range, which the call checks.
spec fn read_whole<B: Backend, K: HostKernel<B>>(p: PathView<B, K>) -> bool {
    B::slot(&p.landed[0].1.slot).bytes.len() == B::slot(&p.landed[0].1.slot).range.len()
}

/// A read of the right length satisfies `wait_or_read_applied`, which the other groups use.
proof fn lemma_read_came<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    back: (Outbox<B>, TransferSlots<B>),
)
    requires
        did_read(p0, p1, d, j, call, back) && read_whole(p0),
    ensures
        wait_or_read_applied(p0, p1, d, Some(reads::entry_now(p0, p0.sides, j, call)))
            && p1.sides.live(),
        read_back(
            p1.sides,
            reads::entry_now(p0, p0.sides, j, call),
            B::slot(&p0.landed[0].1.slot).bytes,
        ),
        listed_read(p1.sides, reads::entry_now(p0, p0.sides, j, call)),
        path_state(p0, d) && p0.sides.live() && p0.landed.len() > 0 && read_asks(
            p0,
            d,
            j as int,
            call,
        ),
        listed(p1.host, p1.sides, p1.lists, d),
{
    let (y, s1, v) = (
        reads::entry_now(p0, p0.sides, j, call),
        p1.sides,
        B::slot(&p0.landed[0].1.slot),
    );
    reveal(did_read);
    reveal(reads::may_read);
    reveal(reads::read_result_valid);
    lemma_state(p0, d);
    p0.sides.lemma_ran_lens();
    s1.lemma_ran_lens();
    let (h0, h1) = (p0.sides.hosts()[j as int].ran(), s1.hosts()[j as int].ran());
    assert(y.n == h0.len() && h1[y.n as int] == (HostWorkEntry::Read {
        src: v.range@,
        bytes: v.bytes,
    }));
    assert(read_back(s1, y, v.bytes));
    assert(listed(p1.host, s1, p1.lists, d)) by {
        reveal(stands);
    }
    reveal(wait_or_read_applied);
}

/// The slots after the read.
proof fn lemma_read_slots<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    back: (Outbox<B>, TransferSlots<B>),
)
    requires
        did_read(p0, p1, d, j, call, back),
        path_state(p0, d) && p0.sides.live(),
    ensures
        stands(p1, d, p1.sides, p1.free) && still(p1, over_path(p1, p0.sides)) && grew(
            p0.sides,
            p1.sides,
        ),
        landed_right(p1.sides, p1.lists, p1.landed, first_waiting(p1.in_flight, p1.next)),
        p0.landed[0].0.0 + 1 == first_waiting(p0.in_flight, p0.next),
        finished_from(p1.sides, LogOwner::Host(j), p0.sides.hosts()[j as int].log().len() as int),
{
    let (y, s1, x) = (reads::entry_now(p0, p0.sides, j, call), p1.sides, p0.landed[0].1);
    reveal(did_read);
    reveal(reads::may_read);
    reveal(reads::read_result_valid);
    lemma_parts_open(p0, d);
    reads::lemma_box_set(reads::with_first_outbox_read(p0, y), d, s1, x.dev, back.0, back.1);
    reads::lemma_rest_waits(p0, s1, y);
    assert(stands(p1, d, s1, p1.free)) by {
        reveal(stands);
    }
    reads::lemma_box_free(p0, p1, over_path(p0, p0.sides), back.0, back.1);
}

/// The table of the host cache slots is still right after a host read, which touches no host cache
/// slot.
proof fn lemma_host_read_keeps_host_cache_table<B: Backend, K: HostKernel<B>>(
    host_cache_slots: Seq<HostCacheSlots>,
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    back: (Outbox<B>, TransferSlots<B>),
)
    requires
        did_read(p0, p1, d, j, call, back) && host_cache_table_right(host_cache_slots, p0)
            && p0.sides.live(),
    ensures
        host_cache_table_right(host_cache_slots, p1),
{
    reveal(did_read);
    assert forall|e: int| 0 <= e < p0.free.len() implies (#[trigger] p1.free[e]).kept@
        == p0.free[e].kept@ by {}
    lemma_host_cache_table_unchanged(host_cache_slots, p0, p1);
}

/// **After a read the groups hold, and the call guarantees what it states.**
proof fn lemma_read_back<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    back: (Outbox<B>, TransferSlots<B>),
    b: HostReadBytes,
)
    requires
        did_read(p0, p1, d, j, call, back) && bytes_of(p0, j, call, b) && read_whole(p0),
    ensures
        path_state(p1, d) && p1.sides.live() && path_later(p0, p1),
        forall|t: PathTables| #[trigger] read_gives((p0, p1), (t, t), j as int, call, Ok(b)),
{
    let y = reads::entry_now(p0, p0.sides, j, call);
    lemma_read_came(p0, p1, d, j, call, back);
    lemma_read_slots(p0, p1, d, j, call, back);
    lemma_parts_close(p1, d, p0.sides);
    assert(p1.host == p0.host && p1.opened == p0.opened && p1.next == p0.next && p1.in_flight
        == p0.in_flight && p1.lists == (p0.lists.0, p0.lists.1.push(y), p0.lists.2) && p1.ends
        == p0.ends && p1.landed == p0.landed.drop_first() && p1.finished_records
        == if p1.landed.len() == 0 {
        p0.landed[0].0.0 + 1
    } else {
        p0.finished_records
    }) by {
        reveal(did_read);
    }
    assert(coral_runtime_runner::runner::plan_meet::read_of(
        p0.opened.0.spec_plans()[p0.lists.2[y.at.step as int].plan as int].spec_plan_host_reads(),
        y.at.unit as int,
    )) by {
        reveal(read_asks);
    }
    lemma_lists_stay(p0, p1, d, Some(y));
    assert(first_waiting(p1.in_flight, p1.next) <= p1.next) by {
        reveal(still);
        if p1.in_flight.len() > 0 {
            lemma_in_order(p1.in_flight, p1.next, 0);
        }
    }
    lemma_seen_join(p0, p1, d, Some(y));
    lemma_state_back(p0, p1, d, Some(y));
    lemma_seen_before(p0, d);
    lemma_later(p0, p1, d, Some(y));
    assert(p1 == after_read(p0, y, p1.sides, p1.free, p1.finished_records)) by {
        reveal(did_read);
    }
    lemma_read_gives(p0, p1, y, call, b);
}

/// What the call guarantees to its caller.
proof fn lemma_read_gives<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    y: LoggedHostRead,
    call: (EventRef, Seq<u8>),
    b: HostReadBytes,
)
    requires
        bytes_of(p0, y.j, call, b) && y.n == p0.sides.hosts()[y.j as int].log().len(),
        path_later(p0, p1) && p0.sides.live() && p1.sides.live() && p0.landed.len() > 0,
        p1 == after_read(p0, y, p1.sides, p1.free, p1.finished_records) && y.at == call.0 && y.code
            == call.1 && y.src == B::slot(&p0.landed[0].1.slot).range,
        read_back(p1.sides, y, B::slot(&p0.landed[0].1.slot).bytes) && listed_read(p1.sides, y)
            && read_whole(p0),
        p1.finished_records == if p1.landed.len() == 0 {
            p0.landed[0].0.0 + 1
        } else {
            p0.finished_records
        },
    ensures
        forall|t: PathTables| #[trigger] read_gives((p0, p1), (t, t), y.j as int, call, Ok(b)),
{
    assert(p1.lists.1.last() == y);
    reveal(ended_stays);
    reveal(read_gives);
}

/// What a read guarantees on a path that had ended.
proof fn lemma_refused_read<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: int,
    call: (EventRef, Seq<u8>),
    e: PathFault,
)
    requires
        path_state(p, d) && !p.sides.live(),
    ensures
        read_gives((p, p), (None, None), j, call, Err(e)),
{
    lemma_state(p, d);
    lemma_quiet_same(p.sides);
    assert(wait_or_read_applied(p, p, d, None)) by {
        reveal(quiet);
        reveal(wait_or_read_applied);
    }
    lemma_later(p, p, d, None);
    reveal(ended_stays);
    reveal(read_gives);
}

/// What a read that ended the path guarantees.
proof fn lemma_failed_read<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    j: int,
    call: (EventRef, Seq<u8>),
    e: PathFault,
    t: PathTables,
)
    requires
        wait_or_read_applied(p.0, p.1, d, None) && p.0.sides.live() && !p.1.sides.live() && p.1
            == with_sides(p.0, p.1.sides),
    ensures
        read_gives(p, (t, None), j, call, Err(e)),
{
    lemma_later(p.0, p.1, d, None);
    reveal(ended_stays);
    reveal(read_gives);
}

/// **A read whose length is not that of its outbox**: the call made it and noted it (`p.1`), then
/// ended the path (`p.2`). The read is on the list and on the log, and nothing more counts as seen
/// than before it.
proof fn lemma_read_lost<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>, PathView<B, K>),
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    back: (Outbox<B>, TransferSlots<B>),
    e: PathFault,
    t: PathTables,
)
    requires
        did_read(p.0, p.1, d, j, call, back),
        quiet(p.1.sides, p.2.sides) && !p.2.sides.live(),
        p.2 == (PathView { sides: p.2.sides, finished_records: p.0.finished_records, ..p.1 }),
    ensures
        path_state(p.2, d) && path_later(p.0, p.2),
        read_gives((p.0, p.2), (t, None), j as int, call, Err(e)),
{
    let (p0, p1, p2) = p;
    let (y, s1, s2, v) = (
        reads::entry_now(p0, p0.sides, j, call),
        p1.sides,
        p2.sides,
        B::slot(&p0.landed[0].1.slot),
    );
    reveal(did_read);
    reveal(quiet);
    assert(reads::may_read(p0, d, j, call) && reads::read_result_valid(p0, d, j, call, s1, back.0));
    assert(path_state(p0, d) && p0.sides.live() && read_asks(p0, d, j as int, call)) by {
        reveal(reads::may_read);
    }
    lemma_state(p0, d);
    assert(s1.inv()) by {
        reveal(reads::read_result_valid);
    }
    p0.sides.lemma_ran_lens();
    s1.lemma_ran_lens();
    assert(grew(p0.sides, s1) && stands(reads::with_first_outbox_read(p0, y), d, s1, p0.free) && y.n
        == p0.sides.hosts()[j as int].ran().len() && s1.hosts()[j as int].ran()
        == p0.sides.hosts()[j as int].ran().push(
        HostWorkEntry::Read { src: v.range@, bytes: v.bytes },
    ).push(HostWorkEntry::Saw)) by {
        reveal(reads::read_result_valid);
    }
    lemma_grew_trans(p0.sides, s1, s2);
    assert(listed(p2.host, s1, p2.lists, d)) by {
        reveal(stands);
    }
    lemma_listed_quiet(p2.host, s1, s2, p2.lists, d);
    assert(wait_or_read_applied(p0, p2, d, Some(y))) by {
        reveal(wait_or_read_applied);
        reveal(reads::read_result_valid);
        assert(read_back(s2, y, v.bytes));
    }
    lemma_slots_lost(p0, s1, p2, d, y);
    lemma_seen_same(p0, s2, d);
    assert(seen_right(
        d,
        s2,
        p2.lists,
        (p2.finished_records, p2.next),
        (p2.landed.len(), first_waiting(p2.in_flight, p2.next)),
    )) by {
        reveal(seen_right);
    }
    assert(coral_runtime_runner::runner::plan_meet::read_of(
        p0.opened.0.spec_plans()[p0.lists.2[y.at.step as int].plan as int].spec_plan_host_reads(),
        y.at.unit as int,
    )) by {
        reveal(read_asks);
    }
    lemma_lists_stay(p0, p2, d, Some(y));
    lemma_state_back(p0, p2, d, Some(y));
    lemma_later(p0, p2, d, Some(y));
    reveal(ended_stays);
    reveal(read_gives);
}

/// **A read that an abort made worthless**: it is on the log and on the list, no `Saw` notes it,
/// and the path ended. What counts as seen, the free slots and the outboxes that wait are
/// unchanged.
proof fn lemma_read_refused<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    j: usize,
    call: (EventRef, Seq<u8>),
    e: PathFault,
    t: PathTables,
)
    requires
        reads::read_refused(p.0, d, j, call, p.1.sides),
        ({
            let y = reads::entry_now(p.0, p.0.sides, j, call);
            p.1 == PathView {
                sides: p.1.sides,
                lists: (p.0.lists.0, p.0.lists.1.push(y), p.0.lists.2),
                busy: p.1.busy,
                landed: p.1.landed,
                ..p.0
            }
        }),
        p.1.landed.len() == p.0.landed.len(),
    ensures
        path_state(p.1, d) && path_later(p.0, p.1),
        read_gives(p, (t, None), j as int, call, Err(e)),
{
    let (p0, p2) = p;
    let (y, s2, v) = (
        reads::entry_now(p0, p0.sides, j, call),
        p2.sides,
        B::slot(&p0.landed[0].1.slot),
    );
    reveal(reads::read_refused);
    let s1 = choose|s1: Sides<B>| #[trigger]
        stands(reads::with_first_outbox_read(p0, y), d, s1, p0.free) && grew(p0.sides, s1)
            && s1.inv() && quiet(s1, s2);
    reveal(quiet);
    assert(path_state(p0, d) && p0.sides.live() && read_asks(p0, d, j as int, call)) by {
        reveal(reads::may_read);
    }
    lemma_state(p0, d);
    p0.sides.lemma_ran_lens();
    s2.lemma_ran_lens();
    lemma_grew_trans(p0.sides, s1, s2);
    assert(listed(p2.host, s1, p2.lists, d)) by {
        reveal(stands);
    }
    lemma_listed_quiet(p2.host, s1, s2, p2.lists, d);
    assert(wait_or_read_applied(p0, p2, d, Some(y))) by {
        reveal(wait_or_read_applied);
        assert(read_back(s2, y, v.bytes));
    }
    lemma_slots_lost(p0, s1, p2, d, y);
    lemma_seen_same(p0, s2, d);
    assert(seen_right(
        d,
        s2,
        p2.lists,
        (p2.finished_records, p2.next),
        (p2.landed.len(), first_waiting(p2.in_flight, p2.next)),
    )) by {
        reveal(seen_right);
    }
    assert(coral_runtime_runner::runner::plan_meet::read_of(
        p0.opened.0.spec_plans()[p0.lists.2[y.at.step as int].plan as int].spec_plan_host_reads(),
        y.at.unit as int,
    )) by {
        reveal(read_asks);
    }
    lemma_lists_stay(p0, p2, d, Some(y));
    lemma_state_back(p0, p2, d, Some(y));
    lemma_later(p0, p2, d, Some(y));
    reveal(ended_stays);
    reveal(read_gives);
}

/// A session that ends adds nothing to a log.
proof fn lemma_ended_quiet<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        s0.inv() && s1.inv() && s1.devices() == s0.devices() && s1.hosts() == s0.hosts(),
        s1.arena() == s0.arena() && s1.sid() == s0.sid(),
    ensures
        quiet(s0, s1),
{
    lemma_grew_ended(s0, s1);
    reveal(quiet);
}

/// The records of the oldest submission are on the list.
proof fn lemma_oldest_there<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d) && p.sides.live() && p.in_flight.len() > 0,
    ensures
        0 <= first_of(p.in_flight[0]) <= p.in_flight[0].last < p.next == p.lists.0.len(),
        forall|q: int|
            0 <= q < p.lists.0.len() ==> host_units_have_uploads((#[trigger] p.lists.0[q]).ws)
                && one_queue_each(p.lists.0[q].ws),
        one_kind_each(p.lists.0),
{
    lemma_one_kind(p, d);
    lemma_state(p, d);
    lemma_parts_open(p, d);
    assert forall|q: int| 0 <= q < p.lists.0.len() implies host_units_have_uploads(
        (#[trigger] p.lists.0[q]).ws,
    ) && one_queue_each(p.lists.0[q].ws) by {
        lemma_planned_one_queue(d, p.sides, p.host, p.opened.0, (p.lists.0, p.lists.2), q);
        reveal(path_state);
        reveal(seen_right);
    }
    reveal(still);
    lemma_in_order(p.in_flight, p.next, 0);
}

/// Every submission ends before the next record.
pub(super) proof fn lemma_in_order<B: Backend>(
    out: Seq<crate::session::path::InFlightSubmission<B>>,
    next: nat,
    i: int,
)
    requires
        out_in_order(out, next),
        0 <= i < out.len(),
    ensures
        0 <= first_of(out[i]) <= out[i].last < next,
    decreases out.len() - i,
{
    reveal(out_in_order);
    if i + 1 < out.len() {
        lemma_in_order(out, next, i + 1);
        assert(first_of(out[i + 1]) == out[i].last + 1);
    } else {
        assert(out[i] == out.last());
    }
}

/// `noted_more` from the sides before the wait to those after each ticket was noted.
proof fn lemma_noted_from<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s1: Sides<B>,
    s2: Sides<B>,
)
    requires
        quiet(p.sides, s1) && noted_more((p, d, 0), s1, s2),
    ensures
        noted_more((p, d, 0), p.sides, s2),
{
    reveal(quiet);
    reveal(noted_more);
    lemma_grew_trans(p.sides, s1, s2);
}

/// What `release_submission_slots` requires.
proof fn lemma_ready_back<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
)
    requires
        path_state(p, d) && p.sides.live() && p.in_flight.len() > 0 && p.landed.len() == 0,
        noted_more((p, d, 0), p.sides, s),
        p.busy == busy_ranges(p.in_flight, boxes(p.landed)),
    ensures
        stands(p, d, s, p.free) && s.inv(),
        counted(p, over_path(p, p.sides)) && p.sides.devices().len() == p.free.len(),
        landed_right(s, p.lists, p.landed, first_waiting(p.in_flight, p.next)),
{
    lemma_parts_open(p, d);
    reveal(noted_more);
    assert(counted(p, over_path(p, p.sides)) && p.sides.devices().len() == p.free.len()) by {
        reveal(still);
        reveal(counted);
        reveal(in_order_back);
        reveal(out_in_order);
    }
    reveal(landed_right);
}

// ---------------------------------------------------------------- What the wait says to its caller
/// What a wait guarantees on a path that had ended.
proof fn lemma_refused_wait<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    wait: bool,
    e: PathFault,
)
    requires
        path_state(p, d) && !p.sides.live(),
    ensures
        wait_gives((p, p), (None, None), wait, Err(e)),
{
    lemma_state(p, d);
    lemma_quiet_same(p.sides);
    assert(wait_or_read_applied(p, p, d, None)) by {
        reveal(quiet);
        reveal(wait_or_read_applied);
    }
    lemma_later(p, p, d, None);
    reveal(ended_stays);
    reveal(wait_gives);
}

/// What a wait that ended the path guarantees.
proof fn lemma_failed_wait<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    wait: bool,
    e: PathFault,
    t: PathTables,
)
    requires
        wait_or_read_applied(p0, p1, d, None) && p0.sides.live() && !p1.sides.live() && p1
            == with_sides(p0, p1.sides),
    ensures
        wait_gives((p0, p1), (t, None), wait, Err(e)),
{
    lemma_later(p0, p1, d, None);
    reveal(ended_stays);
    reveal(wait_gives);
}

/// What a wait that returned nothing guarantees.
proof fn lemma_no_wait<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    wait: bool,
    t: PathTables,
)
    requires
        wait_or_read_applied(p0, p1, d, None) && p0.sides.live() && p1.sides.live(),
        p1.in_flight == p0.in_flight && p1.landed == p0.landed && p1.finished_records
            == p0.finished_records,
        p0.landed.len() == 0 && (wait ==> p0.in_flight.len() == 0),
    ensures
        wait_gives((p0, p1), (t, t), wait, Ok(None)),
{
    lemma_later(p0, p1, d, None);
    reveal(wait_or_read_applied);
    reveal(ended_stays);
    reveal(wait_gives);
}

/// What a wait that returned a submission guarantees.
proof fn lemma_got_back<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    last: u64,
    t: PathTables,
)
    requires
        wait_or_read_applied(p0, p1, d, None) && p0.sides.live() && p1.sides.live()
            && p0.finished_records <= p1.finished_records,
        p0.landed.len() == 0 && p0.in_flight.len() > 0 && last == p0.in_flight[0].last
            && p1.in_flight == p0.in_flight.drop_first() && reads_landed(p1, last as nat),
        p1.landed.len() == 0 ==> p1.finished_records == last + 1,
        p1.landed.len() > 0 ==> p1.finished_records == p0.finished_records,
    ensures
        forall|wait: bool| #[trigger] wait_gives((p0, p1), (t, t), wait, Ok(Some(last))),
{
    lemma_later(p0, p1, d, None);
    reveal(wait_or_read_applied);
    assert(lasts_of(p0.in_flight)[0] == last);
    reveal(ended_stays);
    reveal(wait_gives);
}

// ---------------------------------------------------------------- Controls: what the statements
// refuse
/// A wait that returns the outboxes but writes no `Saw` is refused: the entries of a record that
/// was waited for must be seen, even if the record does not count as seen yet.
proof fn lemma_unnoted_wait_refused<B: Backend>(
    d: Deployment,
    sides: Sides<B>,
    lists: crate::session::path::view::PathLists,
    at: (nat, nat),
    wait: (nat, nat),
    q: int,
)
    requires
        sides.live() && at.0 <= q < wait.1,
        !record_seen(run_of(d, sides, lists.2), sides, lists.0[q]),
    ensures
        !seen_right(d, sides, lists, at, wait),
{
    reveal(seen_right);
    if seen_right(d, sides, lists, at, wait) {
        assert(record_seen(run_of(d, sides, lists.2), sides, lists.0[q]));
    }
}

/// An outbox that is dropped before the host read it is refused: its readback is neither read nor
/// waiting.
proof fn lemma_dropped_outbox_refused<B: Backend>(
    sides: Sides<B>,
    lists: crate::session::path::view::PathLists,
    first: nat,
    k: int,
    i: int,
)
    requires
        0 <= k < first && 0 <= i < lists.0[k].ws.len() && lists.0[k].ws[i].work is Read,
        forall|q: int| !#[trigger] read_of(lists, k, i, q),
    ensures
        !landed_right(sides, lists, Seq::empty(), first),
{
    reveal(landed_right);
    if landed_right(sides, lists, Seq::empty(), first) {
        assert(lists.0[k].ws[i].work is Read);
    }
}

} // verus!
