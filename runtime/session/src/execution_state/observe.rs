//! **Takes in the records that finished** ([`ExecutionState::wait_for`], [`ExecutionState::poll`]).
//! Each finished submission is one turn (`steps::observe::submission_collected`). A wait or a read
//! that failed is one (`lost`), a look that found nothing finished is one (`still`), and dropping
//! the outputs of requests that are over is one (`dropped`).
//!
//! Between the wait and the last count the session is between two turns: `collection_in_progress`
//! says what holds then.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::tables_stay;
#[cfg(verus_keep_ghost)]
use super::proved::readouts_run::{lemma_dropped_all, lemma_lost_all};
#[cfg(verus_keep_ghost)]
use super::clauses::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::candidates::readout_proved as output_came_back;
#[cfg(verus_keep_ghost)]
use super::grown::{lemma_grew_same, lemma_grew_trans};
#[cfg(verus_keep_ghost)]
use super::steps::{
    observe::{
        engine_learned_collected, dropped, empty_collected, lemma_back_holds, lost, output_read,
        owed_at, submission_collected, waited, CameBack,
    },
    quiet::lemma_small_holds,
    run::SessionTransition,
    still::{lemma_still_holds, still},
};
use super::{
    names::{CompletedInvocations, InvocationId},
    own_stop::OwnStop,
    passes::PassLeft,
    runs::stopped_by,
};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::backed::Returned;
use coral_runtime_execution::session::control::{CallErr, CallRefusal};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::apart_rows::{lemma_pages_same, lemma_pages_twice};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{
    given::lemma_later_parts,
    lasts_of,
    waited::{lemma_all_seen, lemma_oldest_unseen, lemma_waited},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::{
    collect::{
        collected_more, lemma_collected_trans, lemma_observed, notes_read, read_here, read_rows,
        swept,
    },
    lemma_name_waits, lemma_next_record, lemma_output_numbered, lemma_output_waits,
    lemma_ready_collected, lemma_seen,
};
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{lemma_stores_same, lemma_stores_twice};
use coral_runtime_plugin::plugin::host::HostReadBytes;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::contract_of;
use coral_spec::execution::run::EventRef;

mod counts;
mod read;

verus! {

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// What a turn keeps from its wait on: the path went on by its own calls, and the readouts and
    /// the engine agree on which records are collected. Everything else is as in `old`.
    #[verifier::opaque]
    closed spec fn going_on(&self, old: Self) -> bool {
        let (p0, p1) = (old.path.view(), self.path.view());
        &&& *self == (ExecutionState {
            path: self.path,
            reads: self.reads,
            handle: self.handle,
            ..old
        })
        &&& self.path.startup() == old.path.startup() && path_later(p0, p1) && path_state(
            p1,
            self.path.startup().served().d(),
        ) && self.path.inv()
        &&& p1.lists.0 == p0.lists.0 && p1.lists.2 == p0.lists.2 && p1.tables == p0.tables
            && p1.next == p0.next && tables_stay(old.path.table(), self.path.table())
        &&& readouts_holds(self.reads) && collected_more(old.reads, self.reads)
        &&& self.handle.inv() && engine_learned_collected(
            old.handle,
            self.handle,
            self.reads.collected(),
        ) && self.handle.broken() == old.handle.broken()
    }

    /// **The state between the wait and the end of a turn**: the path waited for the submission
    /// whose last record is `last`. Some of its outboxes may be read, and the first `c` of its
    /// records are counted, which owed nothing. A read that failed leaves its record unseen.
    #[verifier::opaque]
    closed spec fn collection_in_progress(&self, old: Self, last: u64, c: nat) -> bool {
        let (p0, p1, x, y) = (old.path.view(), self.path.view(), old.reads, self.reads);
        &&& old.holds() && old.fault is None && self.going_on(old)
        &&& p0.landed.len() == 0 && p0.in_flight.len() > 0 && last == lasts_of(p0.in_flight)[0]
            && p1.in_flight == p0.in_flight.drop_first()
        &&& p1.sides.live() ==> forall|i: int|
            0 <= i < p1.landed.len() ==> (#[trigger] p1.landed[i]).0.0 == last
        &&& p1.finished_records == last + 1 || p1.finished_records == p0.finished_records && c == 0
        &&& p1.sides.live() && p1.landed.len() == 0 ==> p1.finished_records == last + 1
        &&& p1.landed.len() > 0 ==> p1.finished_records == p0.finished_records && c == 0
        &&& empty_collected(x, y, c) && y.collected() <= last
    }

    /// **Counts the oldest record**, an update of the block table whose submission has finished: it
    /// owes nothing. `false`, with nothing counted: the oldest record is not such an update.
    #[allow(clippy::len_zero, reason = "Verus has no specification for VecDeque::is_empty")]
    fn collect_table_update(
        &mut self,
        last: u64,
        Ghost(was): Ghost<Self>,
        Ghost(c): Ghost<nat>,
    ) -> (ok: bool)
        requires
            old(self).collection_in_progress(was, last, c),
            old(self).path.view().sides.live() && old(self).path.view().landed.len() == 0,
            old(self).reads.collected() < last < u64::MAX - 1,
        ensures
            final(self).path == old(self).path,
            ok ==> final(self).collection_in_progress(was, last, c + 1)
                && final(self).reads.collected() == old(self).reads.collected() + 1,
            !ok ==> *final(self) == *old(self),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost before = *self;
        proof {
            reveal(ExecutionState::collection_in_progress);
            reveal(ExecutionState::going_on);
        }
        if self.reads.on_way() == 0 {
            return false;
        }
        let f = self.reads.flight(0);
        let owes = f.output_count > 0 || f.plan.is_some();
        if owes || !self.reads.collect::<B>(None, Ghost(arbitrary()), Ghost(arbitrary())) {
            return false;
        }
        proof {
            lemma_empty_more(was.reads, before.reads, self.reads, c);
            lemma_collected_trans(was.reads, before.reads, self.reads);
        }
        self.handle.note_collected(ReadoutCalls::collected(&self.reads));
        proof {
            lemma_pages_twice(was.handle.pages(), before.handle.pages(), self.handle.pages());
        }
        true
    }

    /// **Takes a finished submission in**, whose last record is `last`. Only that record leaves
    /// outboxes, and they are read first, so after a failed read none of the submission's records
    /// is counted. Returns what a pass left for the host. `Err`: why the session has to stop, which
    /// is a failed read or a failed check of its own.
    fn take_in(&mut self, last: u64, Ghost(was): Ghost<Self>, Ghost(w): Ghost<Served>) -> (r:
        Result<Option<PassLeft>, SessionFault>)
        requires
            was.is_run(w),
            old(self).collection_in_progress(was, last, 0),
            old(self).path.view().sides.live(),
        ensures
            r is Ok ==> exists|b: CameBack| #[trigger]
                submission_collected(
                    SessionTransition { old: was, new: *final(self), w, w2: w },
                    b,
                ),
            r is Ok ==> collected_more(was.reads, final(self).reads),
            r matches Ok(Some(p)) ==> was.is_pass(p.of()),
            r is Err ==> final(self).stop_not_yet_noted(was),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let first = ReadoutCalls::collected(&self.reads);
        proof {
            self.lemma_way_lost(was, last, 0);
            reveal(ExecutionState::collection_in_progress);
        }
        // The highest number is never a record's: the pages stamp a record with one more than its
        // number.
        let spent = last >= u64::MAX - 1;
        if last < first || spent || last - first >= self.reads.on_way() as u64 {
            return Err(OwnStop::UnknownFinishedRecord.why());
        }
        // A submission ends with a token record, which has a plan.

        let q = match self.reads.flight((last - first) as usize).plan {
            Some(q) => q,
            None => return Err(OwnStop::LastWithoutPlan.why()),
        };
        proof {
            was.lemma_flight_plan((last - first) as nat);
        }
        let read = match self.read_outboxes(q, last, Ghost(was)) {
            Ok(read) => read,
            Err(why) => {
                proof {
                    self.lemma_way_lost(was, last, 0);
                }
                return Err(why);
            },
        };
        proof {
            assert(self.path.startup() == was.path.startup()) by {
                reveal(ExecutionState::collection_in_progress);
                reveal(ExecutionState::going_on);
            }
        }
        if !self.counts_are_zero(q, last, &read, Ghost(was)) {
            proof {
                self.lemma_way_lost(was, last, 0);
            }
            return Err(OwnStop::CardsParted.why());
        }
        let ghost at = *self;
        let mut k = first;
        while k < last
            invariant
                self.path == at.path,
                read matches Some(b) ==> was.read_out(at.path.view(), last, b),
                first <= k <= last < u64::MAX - 1,
                was.reads.collected() == first,
                self.collection_in_progress(was, last, (k - first) as nat),
                self.reads.collected() == k,
                self.path.view().landed.len() == 0 && self.path.view().sides.live(),
            decreases last - k,
        {
            proof {
                broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

            }
            if !self.collect_table_update(last, Ghost(was), Ghost((k - first) as nat)) {
                proof {
                    self.lemma_way_lost(was, last, (k - first) as nat);
                }
                return Err(OwnStop::TableUpdateNotCollected.why());
            }
            k += 1;
        }
        proof {
            self.lemma_way_lost(was, last, (last - first) as nat);
        }
        proof {
            if read is Some {
                was.lemma_read_out(at.path.view(), last, read->0);
            }
        }
        // The bytes of any other plan are outputs, and they go to the readouts alone.
        let pass = match &read {
            Some(b) if b.unnamed => Some(PassLeft::read(last, &b.bytes)),
            _ => None,
        };
        match self.collect_last(last, read, Ghost(was), Ghost(w)) {
            Ok(()) => Ok(pass),
            Err(why) => Err(why),
        }
    }

    /// The plan that a record in flight was noted with is the one that it was submitted with.
    proof fn lemma_flight_plan(&self, c: nat)
        requires
            self.holds(),
            c < self.reads.flights().len(),
        ensures
            self.reads.flights()[c as int].plan matches Some(q) ==> self.path.view().lists.2[(
            self.reads.collected() + c) as int].plan == q,
            self.reads.collected() + c < self.path.view().lists.2.len(),
    {
        self.lemma_owed_right();
        reveal(owed_right);
        let f = self.reads.flights()[c as int];
    }

    /// `lost`, except that the session has not noted the stop yet.
    #[verifier::opaque]
    closed spec fn stop_not_yet_noted(&self, old: Self) -> bool {
        let (p0, p1, x, y) = (old.path.view(), self.path.view(), old.reads, self.reads);
        let c = (y.collected() - x.collected()) as nat;
        &&& self.going_on(old) && (p1.finished_records == p0.finished_records || p0.in_flight.len()
            > 0 && p1.finished_records == lasts_of(p0.in_flight)[0] + 1)
        &&& empty_collected(x, y, c) && (c > 0 ==> p0.in_flight.len() > 0 && p1.finished_records
            == lasts_of(p0.in_flight)[0] + 1 && y.collected() < p1.finished_records)
    }

    /// If a turn ends under way, the session is lost.
    proof fn lemma_way_lost(&self, old: Self, last: u64, c: nat)
        requires
            self.collection_in_progress(old, last, c),
        ensures
            self.stop_not_yet_noted(old),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        reveal(ExecutionState::collection_in_progress);
        reveal(ExecutionState::stop_not_yet_noted);
    }

    /// **The session stops in a wait** because of `why`, and that is what the call returns.
    fn lose(&mut self, why: SessionFault, Ghost(was): Ghost<Self>) -> (e: CallErr)
        requires
            was.holds() && was.fault is None,
            old(self).stop_not_yet_noted(was),
        ensures
            e == CallErr::Stopped(why) && final(self).fault == Some(why),
            final(self).holds() && final(self).since(was) && !final(self).running(),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost before = *self;
        proof {
            reveal(ExecutionState::stop_not_yet_noted);
            reveal(ExecutionState::going_on);
        }
        self.stop(why);
        proof {
            let w = was.lemma_a_run();
            let t = SessionTransition { old: was, new: *self, w, w2: w };
            assert(lost(t)) by {
                reveal(lost);
            }
            lemma_lost_all(t);
            lemma_small_holds::<P, L, R, F, B, K, W>(t);
            reveal(ExecutionState::since);
        }
        CallErr::Stopped(why)
    }

    /// **What one or more turns leave of the state `old`**: nothing was submitted, admitted,
    /// delivered or ended, and the outputs that waited still wait under their old numbers.
    #[verifier::opaque]
    closed spec fn since(&self, old: Self) -> bool {
        self.grew(&old) && self.no_new_step(&old) && self.same_clients(&old)
            && self.collected_since(&old)
    }

    /// The case of no turn.
    proof fn lemma_since_same(&self)
        requires
            self.holds(),
        ensures
            self.since(*self),
    {
        reveal(ExecutionState::since);
        lemma_grew_same(*self);
        lemma_collected_same(self.reads);
    }

    /// The turns leave the list of records and verified startup as they were.
    proof fn lemma_since_list(&self, old: Self)
        requires
            self.since(old),
        ensures
            self.path.view().lists.2 == old.path.view().lists.2 && self.path.startup()
                == old.path.startup(),
    {
        reveal(ExecutionState::since);
    }

    /// The case of one more turn.
    proof fn lemma_since_trans(&self, mid: Self, old: Self)
        requires
            mid.since(old),
            self.since(mid),
        ensures
            self.since(old),
    {
        reveal(ExecutionState::since);
        lemma_grew_trans(old, mid, *self);
        lemma_collected_trans(old.reads, mid.reads, self.reads);
        assert forall|q: ReqId| #[trigger] self.live(q) == old.live(q) by {
            assert(mid.live(q) == old.live(q));
        }
    }

    /// The state right after a wait that found the oldest submission finished, or that failed.
    proof fn lemma_waited_on(&self, old: Self)
        requires
            old.holds() && old.fault is None,
            *self == (ExecutionState { path: self.path, ..old }),
            self.path.inv() && self.path.startup() == old.path.startup() && path_later(
                old.path.view(),
                self.path.view(),
            ),
            self.path.view().lists == old.path.view().lists && self.path.view().tables
                == old.path.view().tables,
            self.path.view().next == old.path.view().next && tables_stay(
                old.path.table(),
                self.path.table(),
            ),
        ensures
            self.going_on(old) && empty_collected(old.reads, self.reads, 0)
                && self.reads.collected() == old.reads.collected(),
            self.reads.collected() <= old.path.view().finished_records,
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        old.lemma_path_inv();
        old.lemma_readouts_holds();
        old.lemma_numbers_right();
        old.lemma_engine_right();
        old.lemma_watermark_right();
        reveal(ExecutionState::going_on);
        self.path.lemma_inv_state();
        lemma_collected_same(old.reads);
        lemma_pages_same(self.handle.pages());
        lemma_empty_none(old.reads);
        assert(old.handle.inv()) by {
            reveal(engine_right);
        }
        assert(old.handle.finished_record_count() <= old.reads.collected()) by {
            reveal(watermark_right);
        }
        assert(old.reads.collected() <= old.path.view().finished_records) by {
            reveal(numbers_right);
        }
    }

    /// **A look that found nothing finished** is one turn that shows nothing.
    proof fn lemma_looked(&self, old: Self)
        requires
            old.holds() && old.fault is None,
            *self == (ExecutionState { path: self.path, ..old }),
            self.path.inv() && self.path.startup() == old.path.startup() && path_later(
                old.path.view(),
                self.path.view(),
            ),
            self.path.view().lists == old.path.view().lists && self.path.view().tables
                == old.path.view().tables,
            self.path.view().next == old.path.view().next && self.path.view().finished_records
                == old.path.view().finished_records && tables_stay(
                old.path.table(),
                self.path.table(),
            ),
            self.path.view().in_flight == old.path.view().in_flight && self.path.view().landed
                == old.path.view().landed,
            self.path.view().sides.live(),
        ensures
            self.holds() && self.since(old),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        let w = old.lemma_a_run();
        let t = SessionTransition { old, new: *self, w, w2: w };
        assert(still(t)) by {
            reveal(still);
            self.path.lemma_inv_state();
            lemma_later_parts(old.path.view(), self.path.view());
            Emitter::lemma_extends_refl(&old.delivery.emitter());
            assert(old.delivery.inv(
                &old.handle.outputs(),
                &old.handle.rule(),
                old.handle.steps().schema(),
                old.stitched(w),
            )) by {
                reveal(ExecutionState::run_holds);
                reveal(delivery_right);
            }
        }
        lemma_still_holds::<P, L, R, F, B, K, W>(t);
        lemma_collected_same(old.reads);
        reveal(ExecutionState::since);
    }

    /// **A submission that was taken in** is one turn.
    proof fn lemma_taken_in(&self, old: Self, w: Served)
        requires
            old.holds() && old.is_run(w),
            exists|b: CameBack| #[trigger]
                submission_collected(SessionTransition { old, new: *self, w, w2: w }, b),
            collected_more(old.reads, self.reads),
        ensures
            self.holds() && self.since(old) && self.fault is None,
            self.in_flight() < old.in_flight() && self.collected() > old.collected(),
            self.path.view().in_flight == old.path.view().in_flight.drop_first() && old.in_flight()
                > 0,
            waited(old, *self),
    {
        let t = SessionTransition { old, new: *self, w, w2: w };
        let b = choose|b: CameBack| #[trigger] submission_collected(t, b);
        lemma_back_holds::<P, L, R, F, B, K, W>(t, b);
        reveal(submission_collected);
        reveal(ExecutionState::since);
        lemma_later_parts(old.path.view(), self.path.view());
    }

    /// **If nothing is in flight, every record was collected.**
    proof fn lemma_none_left(&self)
        requires
            self.holds() && self.fault is None,
        ensures
            self.in_flight() == 0 ==> self.collected() == self.next_record(),
    {
        self.lemma_path_state();
        self.lemma_numbers_right();
        reveal(numbers_right);
        if self.in_flight() == 0 {
            lemma_all_seen(self.path.view(), self.path.startup().served().d());
        }
    }

    /// The path and the readouts count the same records, while the session runs.
    proof fn lemma_next_record(&self)
        requires
            self.holds() && self.fault is None,
        ensures
            self.path.view().next == self.next_record(),
    {
        self.lemma_numbers_right();
        reveal(numbers_right);
    }

    /// A session that stopped in its last turn answers with the reason that it keeps.
    proof fn lemma_ended_lost(&self, old: Self, start: Self, e: CallErr)
        requires
            old.since(start) && start.running(),
            self.holds() && self.since(old) && !self.running(),
            e matches CallErr::Stopped(why) && self.fault == Some(why),
        ensures
            self.collect_records_ensures(&start, Err(e)),
    {
        self.lemma_since_trans(old, start);
        reveal(ExecutionState::since);
        reveal(ExecutionState::collect_records_ensures);
    }

    /// **Takes the oldest submission in, and no other**, if it is over: its outputs come back, and
    /// its steps count as finished. `asleep`: waits until it is over. `None`: no submission is in
    /// flight, or the oldest is not over yet. The outputs of requests that are over are still among
    /// those that came back ([`ExecutionState::drop_over`]).
    fn take_next(&mut self, asleep: bool) -> (r: Result<Option<Option<PassLeft>>, CallErr>)
        requires
            old(self).holds() && old(self).fault is None,
        ensures
            final(self).holds() && final(self).since(*old(self)),
            match r {
                Ok(Some(pass)) => {
                    &&& final(self).fault is None && waited(*old(self), *final(self))
                    &&& final(self).path.view().in_flight == old(
                        self,
                    ).path.view().in_flight.drop_first() && old(self).in_flight() > 0
                    &&& final(self).in_flight() < old(self).in_flight() && final(self).collected()
                        > old(self).collected()
                    &&& pass matches Some(x) ==> only_proposes(
                        old(self).path.view().lists.2,
                        old(self).path.startup().served().raw(),
                        x.of() as int,
                    )
                },
                Ok(None) => {
                    &&& final(self).fault is None && waited(*old(self), *final(self))
                    &&& final(self).in_flight() == old(self).in_flight() && final(self).collected()
                        == old(self).collected()
                    &&& asleep ==> old(self).in_flight() == 0
                },
                Err(e) => !final(self).running() && (e matches CallErr::Stopped(why)
                    && final(self).fault == Some(why)),
            },
    {
        let ghost old = *self;
        let ghost w = old.lemma_a_run();
        proof {
            lemma_pages_same(old.handle.pages());
            lemma_stores_same(old.own);
            assert(self.path.inv()) by {
                self.lemma_path_inv();
            }
        }
        let waited = self.path.wait_oldest(asleep);
        proof {
            lemma_waited(
                (old.path.view(), self.path.view()),
                (old.path.table(), self.path.table()),
                asleep,
                waited,
            );
        }
        let last = match waited {
            Ok(Some(k)) => k,
            Ok(None) => {
                proof {
                    self.lemma_looked(old);
                    lemma_later_parts(old.path.view(), self.path.view());
                }
                return Ok(None);
            },
            Err(ended) => {
                proof {
                    self.lemma_waited_on(old);
                    assert(self.stop_not_yet_noted(old)) by {
                        reveal(ExecutionState::stop_not_yet_noted);
                    }
                }
                return Err(self.lose(stopped_by(ended), Ghost(old)));
            },
        };
        proof {
            self.lemma_waited_on(old);
            self.lemma_first_way(old, last);
        }
        match self.take_in(last, Ghost(old), Ghost(w)) {
            Ok(pass) => {
                proof {
                    self.lemma_taken_in(old, w);
                }
                Ok(Some(pass))
            },
            Err(why) => Err(self.lose(why, Ghost(old))),
        }
    }

    /// **Takes the oldest submission in, if it is over, and no other**, for a caller that knows
    /// that it is a record that copied and owes nobody an output. `false`: it is not over, or the
    /// session stopped.
    pub(super) fn copy_over(&mut self) -> (over: bool)
        requires
            old(self).holds() && old(self).fault is None,
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).no_new_step(
                &*old(self),
            ) && final(self).same_clients(&*old(self)),
            over ==> final(self).fault is None && final(self).collected() > old(self).collected(),
    {
        let over = matches!(self.take_next(false), Ok(Some(_)));
        proof {
            reveal(ExecutionState::since);
        }
        over
    }

    /// **Waits until invocation `invocation` is over**, whatever went before it, and takes it in
    /// with all that did, and nothing after it: what else is over by then stays for the next call.
    /// A copy may stand before a step or before a draft pass, so what ends first may be another
    /// thing than what the caller waits for; the wait goes on until that record is over, and nobody
    /// else has such a loop. It drops the outputs of requests that are over, as
    /// [`ExecutionState::poll`] does. A record that is over already costs no wait. One that was
    /// never sent is refused, and nothing changes.
    pub(super) fn wait_for(&mut self, invocation: InvocationId) -> (r: Result<(), CallErr>)
        requires
            old(self).holds(),
        ensures
            final(self).wait_for_ensures(&*old(self), invocation, r),
            r is Ok ==> final(self).late_right(&*old(self)),
            r is Ok ==> waited(*old(self), *final(self)),
    {
        let ghost start = *self;
        proof {
            reveal(ExecutionState::collect_records_ensures);
            reveal(ExecutionState::since);
            start.lemma_since_same();
            lemma_pages_same(start.handle.pages());
            lemma_stores_same(start.own);
        }
        if self.fault.is_some() {
            return Err(CallErr::Refused(CallRefusal::Faulted));
        }
        proof {
            self.lemma_next_record();
        }
        if invocation.0 >= self.path.next_record() {
            proof {
                self.lemma_left_alone();
            }
            return Err(CallErr::Refused(CallRefusal::NotLive));
        }
        let mut passes: Vec<PassLeft> = Vec::new();
        proof {
            reveal(passes_right);
        }
        while ReadoutCalls::collected(&self.reads) <= invocation.0
            invariant
                start == *old(self) && start.fault is None && self.fault is None,
                self.holds() && self.since(start) && waited(start, *self),
                self.in_flight() <= start.in_flight() && invocation.0 < start.next_record(),
                passes_right(
                    passes@,
                    start.path.view().lists.2,
                    start.path.startup().served().raw(),
                ),
            ensures
                self.collected() > invocation.0,
            decreases self.path.view().in_flight.len(),
        {
            let ghost old = *self;
            match self.take_next(true) {
                Ok(Some(pass)) => {
                    if let Some(pass) = pass {
                        proof {
                            old.lemma_since_list(start);
                            lemma_passes_push(
                                passes@,
                                pass,
                                start.path.view().lists.2,
                                start.path.startup().served().raw(),
                            );
                        }
                        passes.push(pass);
                    }
                    proof {
                        self.lemma_since_trans(old, start);
                        lemma_pages_twice(
                            start.handle.pages(),
                            old.handle.pages(),
                            self.handle.pages(),
                        );
                        lemma_stores_twice(start.own, old.own, self.own);
                    }
                },
                Ok(None) => {
                    // Nothing is in flight, so every record that was sent is over, and this one was
                    // sent.
                    proof {
                        old.lemma_none_left();
                        reveal(ExecutionState::since);
                        lemma_next_record(start.reads);
                        lemma_next_record(old.reads);
                        assert(old.next_record() == start.next_record());
                        assert(false);
                    }
                    break;
                },
                Err(e) => {
                    proof {
                        self.lemma_ended_lost(old, start, e);
                        reveal(ExecutionState::collect_records_ensures);
                    }
                    return Err(e);
                },
            }
        }
        self.end_observe(passes, Ghost(start));
        Ok(())
    }

    /// **What `try_wait_for` promises** from the state `old`: `Ok(true)` and an error say what
    /// `wait_for` says with them, and `Ok(false)` that the record was sent and was not taken in
    /// yet. What ended before it is taken in all the same.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn try_wait_for_ensures(
        &self,
        old: &Self,
        invocation: InvocationId,
        r: Result<bool, CallErr>,
    ) -> bool {
        &&& self.holds() && self.grew(old) && self.same_clients(old)
        &&& match r {
            Ok(true) => self.wait_for_ensures(old, invocation, Ok(())),
            Ok(false) => self.collect_records_ensures(old, Ok(())) && self.collected()
                <= invocation.0 < old.next_record(),
            Err(e) => self.wait_for_ensures(old, invocation, Err(e)),
        }
    }

    /// **Whether invocation `invocation` is over**, without a wait: it takes in every record that
    /// is over ([`ExecutionState::poll`]) and says whether that one is among them. One that was
    /// never sent is refused, and nothing changes.
    pub(super) fn try_wait_for(&mut self, invocation: InvocationId) -> (r: Result<bool, CallErr>)
        requires
            old(self).holds(),
        ensures
            final(self).try_wait_for_ensures(&*old(self), invocation, r),
            r is Ok ==> final(self).late_right(&*old(self)),
    {
        proof {
            reveal(ExecutionState::collect_records_ensures);
        }
        if self.fault.is_none() {
            proof {
                self.lemma_next_record();
            }
            if invocation.0 >= self.path.next_record() {
                proof {
                    self.lemma_left_alone();
                }
                return Err(CallErr::Refused(CallRefusal::NotLive));
            }
        }
        match self.poll() {
            Ok(first) => Ok(invocation.0 < first.0),
            Err(e) => Err(e),
        }
    }

    /// Drops the outputs of requests that are over, and counts the submissions that were taken in
    /// since `start` as observed.
    fn end_observe(&mut self, passes: Vec<PassLeft>, Ghost(start): Ghost<Self>)
        requires
            old(self).holds() && old(self).fault is None && start.holds() && start.running(),
            old(self).since(start) && waited(start, *old(self)),
            passes_right(passes@, start.path.view().lists.2, start.path.startup().served().raw()),
        ensures
            final(self).holds() && final(self).grew(&start) && final(self).fault is None,
            final(self).no_new_step(&start) && final(self).same_clients(&start)
                && final(self).observed_since(&start),
            final(self).in_flight() == old(self).in_flight() && final(self).collected() == old(
                self,
            ).collected(),
            final(self).in_flight() == 0 ==> final(self).collected() == final(self).next_record(),
            final(self).late_right(&start) && waited(start, *final(self)),
    {
        let ghost old = *self;
        proof {
            reveal(ExecutionState::since);
            self.lemma_since_list(start);
        }
        self.drop_over(passes);
        proof {
            lemma_grew_trans(start, old, *self);
            self.lemma_none_left();
            let live = |q: ReqId| self.live(q);
            assert((|q: ReqId| old.live(q)) =~= live);
            lemma_observed(start.reads, old.reads, self.reads, live);
            assert(self.late_right(&start)) by {
                reveal(ExecutionState::late_right);
                assert(collected_more(start.reads, old.reads));
            }
        }
    }

    /// **Takes in every record that is over, and waits for none**: reads their outputs, and drops
    /// those of requests that are over. The number that it gives is that of the first record which
    /// is not over.
    pub(super) fn poll(&mut self) -> (r: Result<CompletedInvocations, CallErr>)
        requires
            old(self).holds(),
        ensures
            final(self).poll_right(&*old(self), r),
            r is Ok ==> final(self).late_right(&*old(self)),
            r is Ok ==> waited(*old(self), *final(self)),
    {
        let ghost start = *self;
        proof {
            reveal(ExecutionState::collect_records_ensures);
            reveal(ExecutionState::since);
            start.lemma_since_same();
            lemma_pages_same(start.handle.pages());
            lemma_stores_same(start.own);
        }
        if self.fault.is_some() {
            return Err(CallErr::Refused(CallRefusal::Faulted));
        }
        let mut passes: Vec<PassLeft> = Vec::new();
        proof {
            reveal(passes_right);
        }
        loop
            invariant
                start == *old(self) && start.fault is None && self.fault is None,
                self.holds() && self.since(start) && waited(start, *self),
                self.in_flight() <= start.in_flight(),
                passes_right(
                    passes@,
                    start.path.view().lists.2,
                    start.path.startup().served().raw(),
                ),
            decreases self.path.view().in_flight.len(),
        {
            let ghost old = *self;
            match self.take_next(false) {
                Ok(Some(pass)) => {
                    if let Some(pass) = pass {
                        proof {
                            old.lemma_since_list(start);
                            lemma_passes_push(
                                passes@,
                                pass,
                                start.path.view().lists.2,
                                start.path.startup().served().raw(),
                            );
                        }
                        passes.push(pass);
                    }
                    proof {
                        self.lemma_since_trans(old, start);
                        lemma_pages_twice(
                            start.handle.pages(),
                            old.handle.pages(),
                            self.handle.pages(),
                        );
                        lemma_stores_twice(start.own, old.own, self.own);
                    }
                },
                Ok(None) => {
                    proof {
                        self.lemma_since_trans(old, start);
                        lemma_pages_twice(
                            start.handle.pages(),
                            old.handle.pages(),
                            self.handle.pages(),
                        );
                        lemma_stores_twice(start.own, old.own, self.own);
                    }
                    break;
                },
                Err(e) => {
                    proof {
                        self.lemma_ended_lost(old, start, e);
                        reveal(ExecutionState::collect_records_ensures);
                    }
                    return Err(e);
                },
            }
        }
        self.end_observe(passes, Ghost(start));
        Ok(CompletedInvocations(ReadoutCalls::collected(&self.reads)))
    }

    /// **A turn begins**: the wait took the submission whose last record is `last` off the list.
    /// Its records were not collected before, since they were not seen.
    proof fn lemma_first_way(&self, old: Self, last: u64)
        requires
            old.holds() && old.fault is None && self.going_on(old),
            empty_collected(old.reads, self.reads, 0) && self.reads.collected()
                == old.reads.collected(),
            ({
                let (p0, p1) = (old.path.view(), self.path.view());
                &&& p0.landed.len() == 0 && p0.in_flight.len() > 0 && last == lasts_of(
                    p0.in_flight,
                )[0] && p1.in_flight == p0.in_flight.drop_first() && p1.sides.live()
                &&& p1.finished_records == if p1.landed.len() == 0 {
                    (last + 1) as nat
                } else {
                    p0.finished_records
                }
                &&& forall|i: int|
                    0 <= i < p1.landed.len() ==> (#[trigger] p1.landed[i]).0.0 == last
            }),
        ensures
            self.collection_in_progress(old, last, 0),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        reveal(ExecutionState::collection_in_progress);
        assert(old.reads.collected() <= old.path.view().finished_records <= last) by {
            reveal(ExecutionState::going_on);
            assert(old.path.inv() && numbers_right(old.reads, old.path.view(), false)) by {
                old.lemma_path_inv();
                old.lemma_numbers_right();
            }
            reveal(numbers_right);
            lemma_later_parts(old.path.view(), self.path.view());
            old.path.lemma_inv_state();
            lemma_oldest_unseen(old.path.view(), old.path.startup().served().d());
        }
    }

    /// The outputs that wait are well formed for their codec.
    pub(super) proof fn lemma_waiting_formed(&self)
        requires
            self.holds(),
        ensures
            readouts_holds(self.reads),
            forall|i: int|
                0 <= i < self.reads.ready().len() ==> (#[trigger] self.reads.ready()[i]).out@.wf(),
            self.handle.rule() == self.path.startup().step_rule(),
    {
        let w = self.lemma_a_run();
        reveal(engine_right);
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::run_holds);
        reveal(outputs_right);
        reveal(output_came_back);
    }

    /// **Drops the outputs of requests that are over**, and forgets how each request ended that is
    /// owed nothing more. It looks at the outputs first, and notes which of them are no fault.
    /// `passes`: what the passes that this call took in brought back. If there are some, what
    /// earlier passes left is dropped.
    fn drop_over(&mut self, passes: Vec<PassLeft>)
        requires
            old(self).holds() && old(self).fault is None,
            passes_right(
                passes@,
                old(self).path.view().lists.2,
                old(self).path.startup().served().raw(),
            ),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).fault is None,
            final(self).no_new_step(&*old(self)) && final(self).same_clients(&*old(self)),
            final(self).in_flight() == old(self).in_flight() && final(self).handle == old(
                self,
            ).handle && final(self).path == old(self).path && final(self).own == old(self).own,
            swept(old(self).reads, final(self).reads, |q: ReqId| old(self).live(q)),
            final(self).late_of(old(self).reads),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost old = *self;
        // An output can wait for a request that is over only if there is a note of how a request
        // ended.
        self.late = if self.ends.is_empty() {
            Vec::new()
        } else {
            proof {
                self.lemma_waiting_formed();
            }
            self.reads.valid_ended_outputs(self.delivery.emit_ref(), self.handle.rule_ref())
        };
        if !passes.is_empty() {
            self.passes = passes;
        }
        let ghost found = self.late;
        proof {
            assert(readouts_holds(self.reads)) by {
                reveal(ExecutionState::state_holds);
            }
        }
        self.reads.sweep(self.delivery.emit_ref());
        let ghost mid = *self;
        self.forget_ends();
        proof {
            let w = old.lemma_a_run();
            let t = SessionTransition { old, new: *self, w, w2: w };
            let emit = old.delivery.emitter();
            lemma_swept_by(old.reads, self.reads, emit);
            assert(swept(old.reads, self.reads, |q: ReqId| old.live(q)));
            old.lemma_over(self.reads, w);
            assert(dropped(t)) by {
                lemma_next_record(old.reads);
                lemma_next_record(self.reads);
                assert forall|i: int|
                    0 <= i < old.ends@.len() && self.reads.waits().count(
                        ReqId((#[trigger] old.ends@[i]).0),
                    ) > 0 implies self.ends@.contains(old.ends@[i]) by {
                    assert(mid.ends@[i] == old.ends@[i]);
                }
                reveal(dropped);
            }
            lemma_dropped_all(t);
            lemma_small_holds::<P, L, R, F, B, K, W>(t);
            assert((|q: ReqId| self.live(q)) =~= (|q: ReqId| emit.request_is_served(q)));
            assert(self.late == found && self.path == old.path);
        }
    }

    /// **What a sweep leaves**: outputs that waited before. A request that is over still waits for
    /// what is owed to it.
    proof fn lemma_over(&self, new: Readouts, w: Served)
        requires
            self.state_holds() && self.is_run(w) && self.run_holds(w),
            readouts_holds(new) && swept(self.reads, new, |q: ReqId| self.live(q)),
        ensures
            forall|i: int|
                0 <= i < new.ready().len() ==> self.reads.ready().contains(
                    #[trigger] new.ready()[i],
                ),
            forall|i: int|
                0 <= i < self.ends@.len() && new.waits().count(ReqId((#[trigger] self.ends@[i]).0))
                    > 0 ==> new.owes(ReqId(self.ends@[i].0)) > 0,
    {
        let x = self.reads;
        assert(readouts_holds(x) && ends_right(self.ends@, self.delivery.emitter(), x.waits())) by {
            self.lemma_readouts_holds();
            self.lemma_ends_right();
        }
        assert forall|i: int| 0 <= i < new.ready().len() implies x.ready().contains(
            #[trigger] new.ready()[i],
        ) by {
            let n = new.numbers()[i].0;
            lemma_ready_collected(new, i);
            assert(new.output(n) is Some && x.output(n) == new.output(n));
            lemma_output_waits(x, n);
        }
        assert forall|i: int|
            0 <= i < self.ends@.len() && new.waits().count(ReqId((#[trigger] self.ends@[i]).0))
                > 0 implies new.owes(ReqId(self.ends@[i].0)) > 0 by {
            let q = ReqId(self.ends@[i].0);
            assert(self.delivery.emitter().end_of(q) is Some) by {
                reveal(ends_right);
            }
            assert(!self.live(q)) by {
                let h = self.handle;
                assert(delivery_right(self.delivery, h, self.stitched(w))) by {
                    reveal(ExecutionState::run_holds);
                }
                reveal(delivery_right);
                self.delivery.lemma_emit(
                    &h.outputs(),
                    &h.rule(),
                    h.steps().schema(),
                    self.stitched(w),
                );
                self.delivery.emitter().lemma_ended(&h.rule(), q);
            }
            lemma_owes_by_owed(x, new, q);
        }
    }

    /// Forgets how each request ended that is owed no more outputs. The outputs of requests that
    /// are over were dropped.
    fn forget_ends(&mut self)
        requires
            readouts_holds(old(self).reads),
        ensures
            *final(self) == (ExecutionState { ends: final(self).ends, ..*old(self) }),
            forall|i: int|
                0 <= i < final(self).ends@.len() ==> old(self).ends@.contains(
                    #[trigger] final(self).ends@[i],
                ),
            forall|i: int|
                0 <= i < old(self).ends@.len() && old(self).reads.owes(
                    ReqId((#[trigger] old(self).ends@[i]).0),
                ) > 0 ==> final(self).ends@.contains(old(self).ends@[i]),
    {
        let ghost ends = self.ends@;
        let mut i = self.ends.len();
        while i > 0
            invariant
                *self == (ExecutionState { ends: self.ends, ..*old(self) }),
                ends == old(self).ends@,
                readouts_holds(self.reads),
                i <= self.ends@.len(),
                forall|j: int|
                    0 <= j < self.ends@.len() ==> ends.contains(#[trigger] self.ends@[j]),
                forall|j: int|
                    0 <= j < ends.len() && self.reads.owes(ReqId((#[trigger] ends[j]).0)) > 0
                        ==> self.ends@.contains(ends[j]),
            decreases i,
        {
            i -= 1;
            let over = ReadoutCalls::owes(&self.reads, &ReqId(self.ends[i].0)) == 0;
            if over {
                let ghost before = self.ends@;
                let _over = self.ends.swap_remove(i);
                proof {
                    lemma_one_forgotten(before, self.ends@, i as int);
                    assert forall|j: int|
                        0 <= j < ends.len() && self.reads.owes(ReqId((#[trigger] ends[j]).0))
                            > 0 implies self.ends@.contains(ends[j]) by {
                        assert(before.contains(ends[j]));
                        assert(ends[j] != before[i as int]);
                    }
                }
            }
        }
    }
}

/// A sweep reads of the emitter only which requests are served, in whatever form it is asked.
proof fn lemma_swept_by<S, W>(x: Readouts, y: Readouts, emit: Emitter<S, W>)
    requires
        swept(x, y, |q: ReqId| emit.request_is_served(q)),
    ensures
        forall|live: spec_fn(ReqId) -> bool|
            (forall|q: ReqId| live(q) == emit.request_is_served(q)) ==> #[trigger] swept(
                x,
                y,
                live,
            ),
{
    assert forall|live: spec_fn(ReqId) -> bool|
        (forall|q: ReqId| live(q) == emit.request_is_served(q)) implies #[trigger] swept(
        x,
        y,
        live,
    ) by {
        assert(live =~= (|q: ReqId| emit.request_is_served(q)));
    }
}

/// `swap_remove` takes one entry out: every entry left was there before, and every other entry is
/// still there.
proof fn lemma_one_forgotten<T>(a: Seq<T>, b: Seq<T>, i: int)
    requires
        0 <= i < a.len(),
        b == a.update(i, a.last()).drop_last(),
    ensures
        forall|j: int| 0 <= j < b.len() ==> a.contains(#[trigger] b[j]),
        forall|x: T| #[trigger] a.contains(x) && x != a[i] ==> b.contains(x),
{
    assert forall|j: int| 0 <= j < b.len() implies a.contains(#[trigger] b[j]) by {
        assert(b[j] == if j == i {
            a[a.len() - 1]
        } else {
            a[j]
        });
    }
    assert forall|x: T| #[trigger] a.contains(x) && x != a[i] implies b.contains(x) by {
        let j = choose|j: int| 0 <= j < a.len() && a[j] == x;
        if j == a.len() - 1 {
            assert(b[i] == x);
        } else {
            assert(b[j] == x);
        }
    }
}

/// Collecting nothing counts as collecting.
proof fn lemma_collected_same(x: Readouts)
    ensures
        collected_more(x, x),
{
    assert(x.flights().skip(0) =~= x.flights());
    assert(x.emitted().is_prefix_of(x.emitted()));
}

/// The case that no record is counted yet.
proof fn lemma_empty_none(x: Readouts)
    ensures
        empty_collected(x, x, 0),
{
    assert(x.flights().skip(0) =~= x.flights());
}

/// **The case of one more record that owed nothing**: `c` were counted from `x` to `y`, and the
/// oldest of `y` was collected with no output.
proof fn lemma_empty_more(x: Readouts, y: Readouts, z: Readouts, c: nat)
    requires
        empty_collected(x, y, c) && readouts_holds(y) && readouts_holds(z) && collected_more(y, z),
        y.flights().len() > 0 && y.flights()[0].output_count == 0 && y.flights()[0].plan is None,
        z.collected() == y.collected() + 1 && z.owed() == y.owed().skip(0) && z.next_number()
            == y.next_number(),
        z.emitted().skip(y.emitted().len() as int).len() == 0,
        y.ready().is_prefix_of(z.ready()) && z.ready().len() == y.ready().len(),
        forall|r: u64, p: nat|
            r != y.collected() ==> #[trigger] z.number_at_place(r, p) == y.number_at_place(r, p),
        forall|p: nat| #[trigger] z.number_at_place(y.collected() as u64, p) is None,
    ensures
        empty_collected(x, z, c + 1),
{
    lemma_next_record(y);
    lemma_next_record(z);
    lemma_seen(y);
    assert(x.flights().skip(c as int).skip(1) =~= x.flights().skip((c + 1) as int));
    assert(x.flights()[c as int] == y.flights()[0]);
    assert(z.owed() =~= y.owed());
    assert(z.emitted() =~= y.emitted());
    assert(z.ready() =~= y.ready());
    assert forall|n: u64| #[trigger] z.output(n) == x.output(n) by {
        assert(y.output(n) == x.output(n));
        if z.output(n) is Some {
            lemma_output_numbered(z, n);
        }
    }
    assert forall|k: u64, p: nat| #[trigger] z.number_at_place(k, p) == x.number_at_place(k, p) by {
        assert(y.number_at_place(k, p) == x.number_at_place(k, p));
        if k == y.collected() {
            assert(y.collected() as u64 == k && z.number_at_place(y.collected() as u64, p) is None);
            if y.number_at_place(k, p) is Some {
                lemma_name_waits(y, k, p);
            }
        }
    }
    assert(notes_read(x.notes(), z.notes())) by {
        assert forall|s: nat| #[trigger] z.notes().contains_key(s) == x.notes().contains_key(s) by {
            assert(y.notes().contains_key(s) == x.notes().contains_key(s));
        }
        assert forall|s: nat| x.notes().contains_key(s) implies ({
            let (o, n) = (x.notes()[s], #[trigger] z.notes()[s]);
            &&& n.record == o.record && n.req == o.req && n.place == o.place
            &&& o.read is Some ==> n == o
        }) by {
            assert(y.notes().contains_key(s) && y.notes()[s].record == x.notes()[s].record);
        }
    }
}

/// What a request is owed depends only on the outputs owed.
proof fn lemma_owes_by_owed(x: Readouts, y: Readouts, q: ReqId)
    requires
        y.owed() == x.owed(),
    ensures
        y.owes(q) == x.owes(q),
{
    lemma_seen(x);
    lemma_seen(y);
}

} // verus!
