//! **Submitting a copy** ([`PathParts::send_copy`]): one record of a plan that copies values, left
//! by older steps of one request, between the GPU and the host's memory. The record runs no step,
//! and names that request's steps. It has no input block, so no host code runs in it: each of its
//! entries is a copy by the driver (`no_host_code`), at an index in the log that the record keeps
//! (`lemma_copy_entry`). Its integers are positions, not counts: a page of the GPU, and where in
//! the request the page begins. The plan's own ranges check them.
//!
//! What the record copies to the host is for a later record: no host read of its own plan reads it
//! (`reads_back`).
use super::*;
#[cfg(verus_keep_ghost)]
use super::pass::{alone_gives, alone_group, lemma_alone_fits, lemma_alone_gives};
use super::pass::no_runs;
#[cfg(verus_keep_ghost)]
use crate::session::path::host_cache_slot_table::restored_from_named_slots;
use crate::session::path::host_cache_slot_table::HostCacheSlot;
#[cfg(verus_keep_ghost)]
use crate::session::control::inbox_given::{block_cut, host_item_given, hosts_given};
#[cfg(verus_keep_ghost)]
use crate::session::control::planned::{exits_of, record_planned, works_planned};
#[cfg(verus_keep_ghost)]
use crate::session::control::record_works::{first_given, given_at};
#[cfg(verus_keep_ghost)]
use crate::session::homes::opened::given_named;
#[cfg(verus_keep_ghost)]
use crate::session::host_read::paired::{copies_home, lemma_item_reads};
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::{lemma_kept_readbacks, opened_ok};
#[cfg(verus_keep_ghost)]
use crate::session::path::calls::{
    lasts_of, lemma_later_same, record_given, records_added, tables_stay,
};
#[cfg(verus_keep_ghost)]
use crate::session::path::view::PathTables;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_events::sources::HostSource;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::{lemma_read_of_at, read_of as read_unit};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{lemma_submission_logged, submissions_numbered};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{lemma_listed_logged, listed, subs_fit};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::logged_all::{covers_parts, has_item_on_device};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{log_of, occurrence, owner_id, owner_in, EventWork};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::frame_args;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, launched_on};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::entry_has;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::plans_run;

verus! {

/// No entry of the work list is host code. This is so for a record without a block.
#[verifier::opaque]
pub open spec fn no_host_code(ws: Seq<EventWork>) -> bool {
    forall|i: int| 0 <= i < ws.len() ==> !((#[trigger] ws[i]).work is Host)
}

/// **What `send_copy` guarantees.** `at`: the plan, its integers and the names. It submits one
/// record under the next number, with these, an empty block and no host code. The block tables, the
/// host reads and what was seen are unchanged. After an error the path has ended, no number was
/// used up, and the record is on the list only if it reached the runner.
#[verifier::opaque]
pub open(in crate::session) spec fn copy_gives<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    at: (int, Seq<i64>, InvocationSteps),
    r: Result<(), PathFault>,
) -> bool {
    let k = p.0.lists.0.len() as int;
    &&& alone_gives(p, tables, (at.0, at.1, at.2, (Seq::empty(), Seq::empty())), r)
    &&& p.1.lists.0.len() == k + 1 ==> no_host_code(p.1.lists.0[k].ws)
}

/// **What `copy_gives` says about the lists**, for use outside the path.
pub proof fn lemma_copy_listed<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    at: (int, Seq<i64>, InvocationSteps),
    r: Result<(), PathFault>,
    d: Deployment,
)
    requires
        copy_gives(p, tables, at, r),
        path_state(p.0, d) && path_state(p.1, d),
    ensures
        tables_stay(tables.0, tables.1),
        path_later(p.0, p.1),
        p.1.lists.1 == p.0.lists.1 && p.1.landed == p.0.landed && p.1.finished_records
            == p.0.finished_records && p.1.tables == p.0.tables,
        p.0.lists.2.is_prefix_of(p.1.lists.2) && p.1.lists.2.len() <= p.0.lists.2.len() + 1,
        p.1.lists.2.len() == p.0.lists.2.len() + 1 ==> {
            let k = p.0.lists.2.len() as int;
            let (x, s) = (p.1.lists.0[k], p.1.lists.2[k]);
            &&& k < u64::MAX && x.k == k && s.plan == at.0 && s.steps == at.2.steps && s.names
                == at.2.names
            &&& s.args == frame_args(x.frame) && s.args.ints == ints_den(at.1) && no_host_code(x.ws)
        },
        p.1.sides.live() == (r is Ok),
        r is Ok ==> p.0.next == p.0.lists.2.len() && p.1.next == p.0.next + 1 && p.1.lists.2.len()
            == p.1.next && p.1.in_flight.len() == p.0.in_flight.len() + 1,
        r is Err ==> p.1.next <= p.0.lists.2.len(),
{
    let (p0, p1) = p;
    lemma_state(p0, d);
    lemma_state(p1, d);
    lemma_listed_none(
        p0,
        d,
        StepSubmissionInvocations { first_record: p0.lists.0.len() as int, ..arbitrary() },
    );
    reveal(copy_gives);
    reveal(alone_gives);
    reveal(records_added);
    reveal(record_given);
    if r is Ok {
        assert(lasts_of(p1.in_flight).len() == p1.in_flight.len() && lasts_of(p0.in_flight).len()
            == p0.in_flight.len());
    }
}

// ---------------------------------------------------------------- What it refuses
/// Case: a copy whose record has host code, such as one that fills a block, is refused.
proof fn lemma_copy_with_block_refused<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    at: (int, Seq<i64>, InvocationSteps),
    r: Result<(), PathFault>,
    i: int,
)
    requires
        p.1.lists.0.len() == p.0.lists.0.len() + 1,
        0 <= i < p.1.lists.0.last().ws.len() && p.1.lists.0.last().ws[i].work is Host,
    ensures
        !copy_gives(p, tables, at, r),
{
    reveal(copy_gives);
    reveal(alone_gives);
    reveal(no_host_code);
    assert(p.1.lists.0.last().ws[i].work is Host);
}

/// Case: a copy that skips a number is refused. The record has the next number, and the number
/// after it is the next one.
proof fn lemma_copy_number_left_out_refused<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    at: (int, Seq<i64>, InvocationSteps),
)
    requires
        p.1.next != p.0.next + 1 || p.1.lists.0.last().k != p.0.next,
    ensures
        !copy_gives(p, tables, at, Ok(())),
{
    reveal(copy_gives);
    reveal(alone_gives);
    reveal(record_given);
}

/// Case: a copy that was refused before the runner but is on the list is refused.
proof fn lemma_refused_copy_listed_refused<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    at: (int, Seq<i64>, InvocationSteps),
    e: PathFault,
)
    requires
        !(e is Submit) && p.1.lists.0.len() == p.0.lists.0.len() + 1,
    ensures
        !copy_gives(p, tables, at, Err(e)),
{
    reveal(copy_gives);
    reveal(alone_gives);
}

// ---------------------------------------------------------------- Its entries
/// If no bytes were given for a host buffer, no entry of the record is host code.
proof fn lemma_no_host_code<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.request.given.len() == 0,
    ensures
        no_host_code(w.runner_call.record.ws) && p1.lists.0 == p0.lists.0.push(
            w.runner_call.record,
        ),
{
    let (named, frame, ws) = (w.framed.1, w.runner_call.record.frame, w.runner_call.record.ws);
    let _ = lemma_submitted_frame_as_asked(p0, p1, d, w);
    assert(named.len() == 0) by {
        reveal(given_named);
    }
    reveal(submitted_record_applied);
    reveal(works_give);
    let of = choose|of: Seq<HostSource>| #[trigger] hosts_given(of, named, frame, ws);
    reveal(no_host_code);
    assert forall|i: int| 0 <= i < ws.len() implies !((#[trigger] ws[i]).work is Host) by {
        reveal(hosts_given);
        assert(host_item_given(of, named, frame, ws, i));
        reveal(host_item_given);
        reveal(given_at);
        reveal(first_given);
    }
}

/// **The log entry of each copy**: event `at` of the plan of record `k`, on GPU `dev`, is item `i`
/// of the record, and the log of its device holds it at the index that the record keeps. An event
/// that copies to the host is a `Keep`.
pub proof fn lemma_copy_entry<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    k: int,
    at: (int, int),
    dev: DeviceId,
) -> (i: int)
    requires
        path_state(p, d),
        sent_whole(p.lists.0, k),
        p.opened.0.spec_plans()[p.lists.2[k].plan as int].spec_plan_invocation_kind() is Copies,
        0 <= at.0 < d.plans[p.lists.2[k].plan as int].units.len() && 0 <= at.1 < contract_of(
            d,
            p.lists.2[k].plan,
            at.0,
        ).events.len(),
        launched_on(contract_of(d, p.lists.2[k].plan, at.0).events[at.1], dev),
    ensures
        ({
            let (x, q) = (p.lists.0[k], p.lists.2[k].plan);
            &&& 0 <= i < x.ws.len() && x.ws[i].unit == at.0 && x.ws[i].local == at.1 && owner_id(
                p.sides,
                x.ws[i].owner,
            ) == dev
            &&& x.k == k && x.placed[i].0 == x.ws[i].owner && x.placed[i].1 < log_of(
                p.sides,
                x.ws[i].owner,
            ).len()
            &&& entry_has(
                log_of(p.sides, x.ws[i].owner)[x.placed[i].1 as int],
                occurrence(k as nat, x.ws[i]),
            )
            &&& copies_home(d, q, at) ==> x.ws[i].work is Keep
        }),
{
    let (l, o) = (p.lists, p.opened.0);
    let (x, s) = (l.0[k], l.2[k]);
    lemma_state(p, d);
    assert(l.2.len() == l.0.len()) by {
        reveal(listed);
        reveal(subs_fit);
    }
    assert(s.plan < o.spec_plans().len()) by {
        reveal(plans_run);
        reveal(opened_ok);
        assert(l.2[k].plan < d.plans.len());
    }
    lemma_kept_readbacks::<B, K>(o, p.opened.1, p.host.0, s.plan as int);
    let xs = exits_of(o)(s.plan as int);
    assert(!read_unit(xs, at.0)) by {
        if read_unit(xs, at.0) {
            lemma_read_of_at(xs, at.0);
        }
    }
    assert(record_planned(d, p.sides, p.host, o, x.k, s, x.ws)) by {
        reveal(works_planned);
        let of = (l.0, l.2);
        assert(record_planned(d, p.sides, p.host, o, of.0[k].k, of.1[k], of.0[k].ws));
    }
    assert(has_item_on_device(p.sides, x.ws, at.0, at.1, dev)) by {
        reveal(record_planned);
        reveal(covers_parts);
    }
    reveal(has_item_on_device);
    let i = choose|i: int|
        0 <= i < x.ws.len() && (#[trigger] x.ws[i]).unit == at.0 && x.ws[i].local == at.1
            && owner_in(p.sides, x.ws[i].owner) && owner_id(p.sides, x.ws[i].owner) == dev;
    lemma_listed_logged(p.host, p.sides, l, d);
    assert(x.k == k) by {
        reveal(submissions_numbered);
    }
    lemma_submission_logged(p.sides, l.0, k, i);
    if copies_home(d, s.plan, at) {
        lemma_item_reads(d, p.sides, p.host, o, (x.k, s, x.ws), i);
    }
    i
}

// ---------------------------------------------------------------- The call
impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// **Submits one record of plan `plan`, which copies**, and does not wait for it.
    /// `named_slots`: the host cache slots that it uses. `places`: all integers of the plan, in the
    /// plan's order. `steps`: the names. After an error, such as a number outside the plan's range,
    /// the path has ended.
    pub fn send_copy(
        &mut self,
        plan: usize,
        named_slots: &[HostCacheSlot],
        places: &[i64],
        steps: Ghost<InvocationSteps>,
    ) -> (r: Result<(), PathFault>)
        requires
            old(self).inv(),
            plan < old(self)@.opened.0.spec_plans().len() && old(
                self,
            )@.opened.0.spec_plans()[plan as int].spec_plan_invocation_kind() is Copies,
        ensures
            final(self).inv() && final(self).startup() == old(self).startup(),
            copy_gives(
                (old(self)@, final(self)@),
                (old(self).table(), final(self).table()),
                (plan as int, places@, steps@),
                r,
            ),
            r is Ok ==> restored_from_named_slots(
                final(self)@,
                old(self)@.lists.0.len() as int,
                plan as int,
                named_slots@,
            ),
    {
        let ghost (q, p0, d, t0) = (*self, self@, self.startup.served().d(), self.table);
        let ghost at = (
            plan as int,
            places@,
            steps@,
            (Seq::<InboxPart>::empty(), Seq::<u8>::empty()),
        );
        proof {
            q.lemma_view();
            q.lemma_view_table();
            lemma_state(p0, d);
            reveal(table_kept);
            reveal(copy_gives);
            reveal(alone_gives);
        }
        let n = match &self.table {
            Some(t) => {
                proof {
                    lemma_table_open(p0, *t);
                }
                t.sizes().len()
            },
            None => self.update.rows(),
        };
        let lists = no_runs(n);
        let ghost g = alone_group(p0, lists, at);
        proof {
            lemma_alone_fits(p0, lists, at);
            lemma_listed_none(p0, d, g);
        }
        if self.table.is_none() {
            proof {
                lemma_alone_gives((p0, p0), d, (t0, t0), g, Err(PathFault::Ended));
            }
            return Err(PathFault::Ended);
        }
        let load = self.load_plan();
        if self.next == 0 || plan >= self.startup.deployment().data().plans.len() || plan == load {
            let e = self.stop(PathFault::OutOfTurn);
            proof {
                self.lemma_view();
                self.lemma_view_table();
                lemma_listed_refused(p0, self@, d, g);
                lemma_alone_gives((p0, self@), d, (t0, self.table), g, Err(e));
            }
            return Err(e);
        }
        self.prove_updates_take_one_slot();
        proof {
            assert(submission_in_flight_below(p0, p0, g, 0)) by {
                reveal(submission_in_flight_below);
            }
        }
        let ask = InvocationRequest {
            plan,
            named_slots,
            ints: places,
            given: &[],
            is_load: false,
            starts_submission: true,
            steps,
            block: Ghost(at.3),
        };
        proof {
            assert(asks(p0.update@[g.table_at(0)], g, 0, ask.asked())) by {
                reveal(asks);
                reveal(requests_token_record);
                reveal(block_cut);
                reveal(parts_apart);
                reveal(parts_inside);
            }
            lemma_later_same(p0);
            lemma_ask_next(p0, p0, d, g, 0, ask.asked());
        }
        let r = self.send_record(&ask);
        let ghost sent = *self;
        if r.is_err() {
            self.table = None;
        }
        proof {
            sent.lemma_view_noted(self);
            self.lemma_view();
            self.lemma_view_table();
            let w = lemma_some_sent(p0, sent@, d, ask.asked(), r);
            lemma_listed_more(p0, p0, self@, d, g, 0, w);
            assert(self@.lists.0.len() == g.first_record + if w is Some {
                1int
            } else {
                0int
            }) by {
                reveal(submission_listed_below);
            }
            if let Some(y) = w {
                assert(submitted_record_applied(p0, self@, d, y)) by {
                    reveal(sent_one);
                }
                lemma_no_host_code(p0, self@, d, y);
                if r is Ok {
                    lemma_submission_in_flight_extended(p0, p0, self@, d, g, 0, y);
                }
            }
            lemma_alone_gives((p0, self@), d, (t0, self.table), g, r);
        }
        r
    }
}

} // verus!
