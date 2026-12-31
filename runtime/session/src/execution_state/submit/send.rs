//! **A checked record goes out** ([`ExecutionState::send`]): the path sends it (`launch`), its
//! batched requests are linked and noted (`link`), and the session notes what it sent (`post`).
//! Places in the clients' queues are held before that. From the launch on nothing refuses: a device
//! that fails stops the session. Work that the GPU does not wait for comes after the launch.
//!
//! The ghosts are set after either answer (`note_ghosts`), and one join shows the invariant for
//! both (`steps::submit::lemma_submit_holds`), from the six parts of `submitted`. Each part is a
//! lemma of its own here.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::lemma_one_rows;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::all_runs;
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::last_picks::leaves_right;
use super::super::names::*;
use super::super::record_kinds::Noted;
use super::super::runs::stopped_by;
#[cfg(verus_keep_ghost)]
use super::super::steps::{quiet::engine_and_pages_same, run::SessionTransition, submit::*};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::block::batch_as;
use super::block::Judged;
use super::checks::BufferPartEntry;
#[cfg(verus_keep_ghost)]
use super::linked::{
    batch_sent, kind_emits, lemma_each_marked, lemma_one_marked, lemma_batched_requests_linked,
    outputs_marked, LinkedBatchedRequests,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::{rows::link_ready, Lineage},
    names::staged::gives_as,
};
#[cfg(verus_keep_ghost)]
use super::linked::later_batched_requests;
#[cfg(verus_keep_ghost)]
use super::notes::{first_output_steps_in, emit_reqs, outputs_given_below, notes_as, notes_new};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::steps_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{linked_in_turn, new_steps, shape_ok};
#[cfg(verus_keep_ghost)]
use super::sent::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::notes::{owed_reqs, InFlight, OwedRead};
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
use super::parts::*;
#[cfg(verus_keep_ghost)]
use super::ready::as_lent;
use super::ready::{ReadyInvocation, SentBatchedRequests};
use coral_runtime_execution::session::control::deliver::StepNote;
use coral_runtime_execution::session::control::rows::InvocationPart;
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::{links_of, ready};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{apart_rows::taken_by, table_order};
use coral_runtime_execution::session::control::CallErr;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_value_rules;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::submit_gives;
use coral_runtime_execution::session::path::calls::{TokenInvocationTarget, InvocationSteps};
use coral_runtime_execution::session::path::PathFault;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::outs::steps_in_flight;
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::table_next;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::took_next;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{
    batch_named, keeps_none, lemma_records_longer, skipped, RequestStores,
};
use coral_runtime_execution::session::control::StepHandle;
use super::super::steps::submit::Sending;
#[cfg(verus_keep_ghost)]
use super::super::steps::told_rows::{asked_ahead, one_step_at_most, touches_no_store};
use super::super::steps::told_rows::follows_rounds;
use coral_runtime_execution::session::control::StepsToLink;
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::staged_facts::record_group::CheckedStepInvocations;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::record_below;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::BatchedRequest;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::steps_before_request;
#[cfg(verus_keep_ghost)]
use super::states_by_request_slot::{
    lemma_ready_batched_requests_conflict_free, lemma_states_sent, store_words_extended,
    states_linked, stores_went,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::copy_conflicts::requests_conflict_free;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::CellContents;

verus! {

/// The first `i` records of a submission are noted: each runs no step and owes nothing.
#[verifier::opaque]
pub(in crate::execution_state) open(in crate::execution_state) spec fn runs_noted(
    a: Readouts,
    b: Readouts,
    i: nat,
    ran: nat,
) -> bool {
    &&& a.flights().is_prefix_of(b.flights()) && b.flights().len() == a.flights().len() + i
    &&& forall|j: int|
        a.flights().len() <= j < b.flights().len() ==> (#[trigger] b.flights()[j]).output_count == 0
            && b.flights()[j].plan is None && b.flights()[j].steps_through as nat == ran
    &&& b.owed() == a.owed() && b.waits() == a.waits() && b.notes() == a.notes()
    &&& b.collected() == a.collected() && b.ready() == a.ready() && b.emitted() == a.emitted()
        && b.next_number() == a.next_number()
    &&& forall|x: u64| #[trigger] b.output(x) == a.output(x)
    &&& forall|x: u64| #[trigger] b.given(x) == a.given(x)
    &&& forall|k: u64, n: nat| #[trigger] b.number_at_place(k, n) == a.number_at_place(k, n)
}

/// `b` is `a` with one more record in flight, which owes the outputs `notes`
/// (`ReadoutCalls::note`).
pub(in crate::execution_state) open(in crate::execution_state) spec fn noted(
    a: Readouts,
    b: Readouts,
    plan: Option<usize>,
    ran: u64,
    notes: Seq<(StepNote, u32)>,
) -> bool {
    let new = b.owed().skip(a.owed().len() as int);
    &&& b.collected() == a.collected() && b.next_record() == a.next_record() + 1
    &&& b.flights() == a.flights().push(
        InFlight { output_count: notes.len() as usize, plan, steps_through: ran },
    )
    &&& a.owed().is_prefix_of(b.owed()) && new.len() == notes.len()
    &&& forall|i: int|
        0 <= i < new.len() ==> (#[trigger] new[i]) == (OwedRead {
            record: a.next_record() as u64,
            place: i as usize,
            batch_index: notes[i].1,
            note: notes[i].0,
        })
    &&& b.waits() == a.waits().add(owed_reqs(new))
    &&& forall|s: nat| #[trigger]
        b.notes().contains_key(s) == (a.notes().contains_key(s) || exists|i: int|
            0 <= i < notes.len() && (#[trigger] notes[i]).0.step == s)
    &&& forall|s: nat| a.notes().contains_key(s) ==> #[trigger] b.notes()[s] == a.notes()[s]
    &&& b.emitted() == a.emitted() && b.next_number() == a.next_number() && b.ready() == a.ready()
    &&& forall|x: u64| #[trigger] b.output(x) == a.output(x)
    &&& forall|x: u64| #[trigger] b.given(x) == a.given(x)
    &&& forall|r: u64, p: nat| #[trigger] b.number_at_place(r, p) == a.number_at_place(r, p)
}

/// No record is noted yet.
proof fn lemma_none_noted(a: Readouts)
    ensures
        forall|ran: nat| #[trigger] runs_noted(a, a, 0, ran),
{
    reveal(runs_noted);
    assert(a.flights() =~= a.flights().subrange(0, a.flights().len() as int));
}

/// One more record of the block table.
proof fn lemma_run_noted(a: Readouts, b: Readouts, c: Readouts, i: nat, ran: u64)
    requires
        runs_noted(a, b, i, ran as nat),
        noted(b, c, None, ran, Seq::empty()),
    ensures
        runs_noted(a, c, i + 1, ran as nat),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    reveal(runs_noted);
    let new = c.owed().skip(b.owed().len() as int);
    let n = a.flights().len() as int;
    assert(c.flights().subrange(0, n) =~= a.flights()) by {
        assert(b.flights().subrange(0, n) == a.flights());
        assert forall|j: int| 0 <= j < n implies c.flights()[j] == a.flights()[j] by {
            assert(b.flights().subrange(0, n)[j] == b.flights()[j]);
        }
    }
    assert(c.owed() =~= b.owed()) by {
        assert(c.owed().subrange(0, b.owed().len() as int) == b.owed());
    }
    assert(owed_reqs(new) =~= Multiset::empty()) by {
        assert(Seq::new(new.len(), |i: int| new[i].note.req).to_multiset().len() == 0);
    }
    assert(c.waits() =~= b.waits());
    assert(c.notes() =~= b.notes());
}

/// The token record, after `u` records of the block table.
proof fn lemma_token_noted(
    a: Readouts,
    b: Readouts,
    c: Readouts,
    u: nat,
    plan: usize,
    ran: (nat, u64),
    notes: Seq<(StepNote, u32)>,
)
    requires
        runs_noted(a, b, u, ran.0),
        b.next_record() == a.next_record() + u && notes.len() <= usize::MAX,
        noted(b, c, Some(plan), ran.1, notes),
    ensures
        reads_noted(a, c, u, plan, (ran.0, ran.1 as nat), notes),
{
    reveal(runs_noted);
    reveal(reads_noted);
    let (n, m) = (a.flights().len() as int, b.owed().len() as int);
    assert(c.flights().subrange(0, n) =~= a.flights()) by {
        assert(b.flights().subrange(0, n) == a.flights());
        assert forall|j: int| 0 <= j < n implies c.flights()[j] == a.flights()[j] by {
            assert(b.flights().subrange(0, n)[j] == b.flights()[j]);
        }
    }
    assert forall|j: int| n <= j < n + u implies (#[trigger] c.flights()[j]).output_count == 0
        && c.flights()[j].plan is None && c.flights()[j].steps_through as nat == ran.0 by {
        assert(c.flights()[j] == b.flights()[j]);
    }
    let new = new_owed_outputs(a.next_record() + u, notes);
    assert(c.owed().skip(m) =~= new);
    assert(c.owed() =~= a.owed() + new) by {
        assert(c.owed().subrange(0, m) == b.owed());
        assert forall|j: int| 0 <= j < c.owed().len() implies c.owed()[j] == (a.owed()
            + new)[j] by {
            if j < m {
                assert(c.owed().subrange(0, m)[j] == c.owed()[j]);
            } else {
                assert(c.owed().skip(m)[j - m] == c.owed()[j]);
            }
        }
    }
}

/// Whether the record `k` is on the path's list after the path's answer `sent`, whole or in part.
/// If so, its use of its buffer part stands, also when the session stops.
fn on_the_list(sent: &Result<(), PathFault>, k: u64) -> (r: bool)
    ensures
        r == (*sent is Ok || (*sent matches Err(PathFault::Submit { record, .. }) && record == k)),
{
    match sent {
        Ok(_) => true,
        Err(PathFault::Submit { record, .. }) => *record == k,
        Err(_) => false,
    }
}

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
    // ------------------------------------------------------------ The state before and after
    /// **The session can send `v`**: it is the session `old`, but that places are held for the
    /// outputs of `v`, and that the path lent its spare buffer. `w`: a run of `old`.
    #[verifier::opaque]
    pub(in crate::execution_state) open(in crate::execution_state) spec fn can_send(
        &self,
        old: Self,
        w: Served,
        v: ReadyInvocation<'_, '_>,
    ) -> bool {
        let (h, p, xs, j) = (old.handle, old.path.view(), v.x.requests@, v.judged@);
        let po = p.opened.0.spec_plans()[v.plan as int];
        &&& old.holds() && old.is_run(w) && old.fault is None && *self == (ExecutionState {
            path: self.path,
            delivery: self.delivery,
            ..old
        })
        &&& self.path.view() == p && self.path.table() == old.path.table() && self.path.startup()
            == old.path.startup() && self.path.inv()
        &&& self.places_held(old, w, emit_reqs(old.resumptions(), xs, v.ends@, xs.len() as int))
            && later_batched_requests(
            old.resumptions(),
            v.parts@,
            xs,
            v.ends@,
        )
        // The batched requests, by `resolve`: each may be linked, and feeds an output that was
        // delivered or one that is back.
        &&& v.parts@.len() > 0 && ready(h, v.parts@, *v.x) && j.taken == taken_by(h, v.parts@, *v.x)
            && table_order(v.parts@) && v.ends@.len() == v.parts@.len()
        &&& forall|i: int|
            0 <= i < v.parts@.len()
                ==> coral_runtime_execution::session::readouts::early::feed_checked(
                h,
                (#[trigger] v.parts@[i]).link,
                old.reads.ready(),
            )
        &&& forall|i: int|
            0 <= i < v.parts@.len() ==> stages_match_link(
                h.steps(),
                (#[trigger] v.parts@[i]).link,
                self.links(),
                v.ends@[i],
            )
        &&& forall|i: int|
            0 <= i < v.parts@.len() ==> super::checks::fed_marked(
                (#[trigger] v.parts@[i]).link,
            )
        // The block, by `build`.
        &&& v.plan < p.opened.0.spec_plans().len() && old.judged_right(
            v.plan,
            v.parts@,
            (xs, v.ends@),
            as_lent(v.one),
            v.c,
            j,
        )
        &&& old.env_ahead(w, links_of(v.parts@), j.g.leaves.env@) && leaves_right(
            v.left,
            po.spec_writes_kept_outputs(),
            j.kind,
        ) && old.feed_right(v.plan, v.parts@, xs, j)
        &&& v.one matches Some(s) ==> v.parts@.len() == 1 && old.buffer_part_right(
            v.parts@[0].link,
            xs[0].steps.req,
            s.entry.takes_input,
            s,
        )
        &&& po.spec_plan_invocation_kind() is Tokens ==> super::parts::stages_in_plan(
            p.opened.1.keys.plans@[v.plan as int].stages@,
            h.steps(),
            links_of(v.parts@),
        )
        &&& v.x.request_slots.without_state ==> keeps_none(old.own.keeps(v.plan as int))
        &&& po.spec_plan_host_reads().len() == 0 ==> forall|i: int|
            0 <= i < v.ends@.len() ==> (#[trigger] v.ends@[i]).gives.count
                == 0
            // There is room for one more submission in flight, and there are numbers left for its
            // records.
        &&& steps_in_flight(p.in_flight) < p.depth && p.next + all_runs(v.c.updates()).len() + 1
            < u64::MAX
    }

    /// Notes a submission that went out whole: `runs` records of the block table, which owe
    /// nothing, then the token record.
    fn note_sent(&mut self, runs: u64, plan: usize, ran: (u64, u64), notes: Vec<(StepNote, u32)>)
        requires
            readouts_holds(old(self).reads),
            old(self).reads.next_record() + runs < u64::MAX,
            forall|i: int|
                0 <= i < notes@.len() ==> !old(self).reads.notes().contains_key(
                    (#[trigger] notes@[i]).0.step as nat,
                ),
            forall|i: int, j: int|
                0 <= i < j < notes@.len() ==> (#[trigger] notes@[i]).0.step != (
                #[trigger] notes@[j]).0.step,
        ensures
            *final(self) == (ExecutionState { reads: final(self).reads, ..*old(self) }),
            readouts_holds(final(self).reads),
            reads_noted(
                old(self).reads,
                final(self).reads,
                runs as nat,
                plan,
                (ran.0 as nat, ran.1 as nat),
                notes@,
            ),
    {
        let mut i: u64 = 0;
        proof {
            lemma_none_noted(self.reads);
        }
        while i < runs
            invariant
                i <= runs,
                *self == (ExecutionState { reads: self.reads, ..*old(self) }),
                readouts_holds(self.reads),
                self.reads.next_record() == old(self).reads.next_record() + i,
                old(self).reads.next_record() + runs < u64::MAX,
                runs_noted(old(self).reads, self.reads, i as nat, ran.0 as nat),
            decreases runs - i,
        {
            let ghost b = self.reads;
            let none: Vec<(StepNote, u32)> = Vec::new();
            self.reads.note(None, ran.0, none);
            proof {
                lemma_run_noted(old(self).reads, b, self.reads, i as nat, ran.0);
            }
            i += 1;
        }
        let ghost b = self.reads;
        proof {
            let n = notes.len();
            assert(notes@.len() == n);
            assert(b.notes() == old(self).reads.notes()) by {
                reveal(runs_noted);
            }
        }
        self.reads.note(Some(plan), ran.1, notes);
        proof {
            lemma_token_noted(
                old(self).reads,
                b,
                self.reads,
                runs as nat,
                plan,
                (ran.0 as nat, ran.1),
                notes@,
            );
        }
    }

    /// The batch of the record `v` as the stores are told of it.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn asked_of(
        &self,
        v: ReadyInvocation<'_, '_>,
    ) -> Seq<BatchedRequest> {
        asked_ahead(self.handle.steps(), links_of(v.parts@), store_batch(v.judged@.kind))
    }

    /// **The stores take `own`, and it is what the record `v` does there**: the actions for the
    /// batch that it is noted with, with the words that its block was checked for.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn own_ready(
        &self,
        v: ReadyInvocation<'_, '_>,
        own: <DriverListOf<L> as StoreDrivers>::Actions,
    ) -> bool {
        &&& self.own_right_for(
            v.plan,
            v.parts@,
            v.x.request_slots,
            store_batch(v.judged@.kind),
            own,
        )
        &&& v.c.record().made().words == <DriverListOf<L> as RequestStores>::words_of(own)
    }

    /// **What the record `v` is noted with in the stores**: its actions (`own_ready`), or `None` if
    /// it leaves no state. Then it touches no store, and its plan has none.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn own_noted(
        &self,
        v: ReadyInvocation<'_, '_>,
        said: Option<<DriverListOf<L> as StoreDrivers>::Actions>,
    ) -> bool {
        &&& said is None == touches_no_store(self.handle, v.x.request_slots)
        &&& match said {
            Some(own) => self.own_ready(v, own),
            None => keeps_none(self.own.keeps(v.plan as int)),
        }
    }

    /// Whether the record that may go out touches no store (`touches_no_store`).
    fn skips_stores(
        &self,
        x: &ResolvedBatchedRequests,
        Ghost(was): Ghost<Self>,
        Ghost(w): Ghost<Served>,
        Ghost(v): Ghost<ReadyInvocation<'_, '_>>,
    ) -> (b: bool)
        requires
            self.can_send(was, w, v) && x == v.x,
        ensures
            b == touches_no_store(was.handle, v.x.request_slots),
    {
        proof {
            reveal(ExecutionState::can_send);
            was.lemma_engine_inv();
        }
        x.request_slots.without_state || !self.handle.pages_ref().keeps_states() && follows_rounds(
            &self.handle,
        )
    }

    /// What the stores are told of the record that may go out: its actions, or nothing if it
    /// touches no store (`own_noted`).
    fn told_to_stores(
        &self,
        x: &ResolvedBatchedRequests,
        own: <DriverListOf<L> as StoreDrivers>::Actions,
        Ghost(was): Ghost<Self>,
        Ghost(w): Ghost<Served>,
        Ghost(v): Ghost<ReadyInvocation<'_, '_>>,
    ) -> (told: Option<<DriverListOf<L> as StoreDrivers>::Actions>)
        requires
            self.can_send(was, w, v) && x == v.x && was.own_ready(v, own),
        ensures
            was.own_noted(v, told),
    {
        let ghost actions = own;
        let told = if self.skips_stores(x, Ghost(was), Ghost(w), Ghost(v)) {
            None
        } else {
            Some(own)
        };
        proof {
            was.lemma_own_right_lines(
                v.plan,
                v.parts@,
                v.x.request_slots,
                store_batch(v.judged@.kind),
                actions,
            );
        }
        told
    }

    // ------------------------------------------------------------ The ghosts
    /// **Sets the session's own ghosts for the records that are on the path's list after the
    /// launch** (`sent_ghosts`), after an `Ok` and after a failure alike. `was`: the session before
    /// the submission; `kind`: what the token record is; `updates`: how many records go before it.
    /// `step`: it has a batch, and is on the list.
    fn note_ghosts(
        &mut self,
        step: bool,
        Ghost(was): Ghost<Self>,
        Ghost(w): Ghost<Served>,
        Ghost(kind): Ghost<SubmittedAs>,
        Ghost(updates): Ghost<nat>,
    )
        requires
            step ==> kind is Tokens && old(self).path.view().lists.2.len() == was.kinds@.len()
                + updates + 1,
        ensures
            *final(self) == (ExecutionState {
                kinds: final(self).kinds,
                table: final(self).table,
                took: final(self).took,
                ..*old(self)
            }),
            ({
                let (n, steps, l) = (old(self).ran(), old(self).handle.steps(), was.links());
                &&& final(self).kinds@ == (was.kinds@ + Seq::new(
                    updates,
                    |i: int| SubmittedAs::Update,
                ).push(kind)).take(old(self).path.view().lists.2.len() as int)
                &&& final(self).table@ == table_next(
                    w.m,
                    record_below(steps.requests(), n),
                    StepGraph {
                        steps: steps.step_graph().steps.take(n as int),
                        ..steps.step_graph()
                    },
                    l,
                )
                &&& final(self).took@ == took_next(
                    steps,
                    w,
                    l,
                    leaf_value_rules::<L::Ops, R>(was.handle.rule()),
                    n,
                )
            }),
    {
        let ghost (n, steps, l) = (self.ran(), self.handle.steps(), was.links());
        let ghost kinds = (was.kinds@ + Seq::new(updates, |i: int| SubmittedAs::Update).push(
            kind,
        )).take(self.path.view().lists.2.len() as int);
        proof {
            if step {
                assert(kinds.last() == kind);
            }
        }
        self.kinds.note(
            Ghost(kinds),
            if step {
                Noted::Step
            } else {
                Noted::Other
            },
        );
        self.table = Ghost(
            table_next(
                w.m,
                record_below(steps.requests(), n),
                StepGraph { steps: steps.step_graph().steps.take(n as int), ..steps.step_graph() },
                l,
            ),
        );
        self.took = Ghost(
            took_next(steps, w, l, leaf_value_rules::<L::Ops, R>(was.handle.rule()), n),
        );
    }

    // ------------------------------------------------------------ The call
    /// **Sends the record and links its batched requests**: nothing is refused any more. The launch
    /// comes first, since the GPU waits for it and nothing of it reads the links. The batched
    /// requests are linked and noted before this returns, so no call finds a record without them. A
    /// failure stops the session, and is the answer. `was`: the session before the submission; `w`:
    /// a run of it.
    pub(in crate::execution_state) fn send(
        &mut self,
        v: ReadyInvocation<'_, '_>,
        own: <DriverListOf<L> as StoreDrivers>::Actions,
        Ghost(was): Ghost<Self>,
        Ghost(w): Ghost<Served>,
    ) -> (r: Result<SentInvocation, CallErr>)
        requires
            old(self).can_send(was, w, v),
            was.own_ready(v, own),
        ensures
            final(self).holds() && final(self).grew(&was) && final(self).same_clients(&was)
                && final(self).collected() == was.collected(),
            match r {
                Ok(x) => {
                    &&& final(self).running() && x.invocation.0 >= was.next_record()
                        && final(self).next_record() == x.invocation.0 + 1
                    &&& final(self).in_flight() == was.in_flight() + 1
                    &&& x.steps@.len() == v.parts@.len() && reads_in_turn(
                        x.steps@,
                        was.number(),
                        x.invocation.0,
                    )
                    &&& forall|i: int|
                        0 <= i < v.parts@.len() ==> (#[trigger] x.steps@[i]).reads@.len()
                            == v.ends@[i].gives.count
                    &&& batch_sent(final(self).kinds@, v.parts@, v.ends@)
                    &&& forall|i: int, j: int|
                        0 <= i < v.parts@.len() && 0 <= j < x.steps@[i].steps@.len()
                            ==> final(self).step(#[trigger] x.steps@[i].steps@[j]) is Some
                    &&& Self::new_names(&was, x.steps@)
                },
                Err(e) => !final(self).running() && was.running() && (e matches CallErr::Stopped(
                    why,
                ) && final(self).stopped_for() == Some(why)),
            },
    {
        let ghost (mid, v0) = (*self, v);
        proof {
            self.lemma_numbers(was, w, v);
        }
        let runs = match v.c.runs() {
            Some(n) => n,
            None => {
                // `submit_tokens` refused a record whose number would not fit.
                proof {
                    assert(false);
                }
                0
            },
        };
        // `resolve` numbered the batched requests from the end of the run on. So the first step of
        // the first one is how many steps ran before, and the last step of the last one how many
        // run with the record.
        let last = &v.x.requests[v.x.requests.len() - 1].steps;
        let ran = (v.x.requests[0].steps.first as u64, last.first as u64 + last.count as u64);
        // The token record goes out after the block table's runs. `submit_tokens` refused where the
        // numbers run out.
        let (k, plan) = (self.path.next_record() + runs, v.plan);
        let (parts, x, ends, left, one) = (v.parts, v.x, v.ends, v.left, v.one);
        let own = self.told_to_stores(x, own, Ghost(was), Ghost(w), Ghost(v0));
        let sent = self.launch(v.c, plan, Ghost(v0), Ghost(was), Ghost(w));
        // After a failure too: what went out may have run, and the session stops with its steps
        // known.
        let (o, notes) = self.link(
            SentBatchedRequests { parts, x, ends },
            k,
            Ghost(v0),
            Ghost((mid, was, w)),
        );
        proof {
            // The links leave the path as it is.
            assert(path_submission_applied(was, *self, v0, sent)) by {
                reveal(path_submission_applied);
            }
        }
        let s = self.post(
            (x, one, left),
            own,
            k,
            (&sent, &o),
            Ghost((v0, notes@)),
            Ghost((mid, was, w)),
        );
        let ghost g = *self;
        if let Err(ended) = sent {
            // The path's own fault, which the contract cannot name: a caller learns that the answer
            // is what the session keeps.
            let why = stopped_by(ended);
            self.stop(why);
            proof {
                Self::lemma_submitted_stopped(
                    mid,
                    g,
                    SessionTransition { old: was, new: *self, w, w2: w },
                    v0,
                    s@,
                );
                self.lemma_sent(was, w, s@);
                mid.lemma_may_send(was, w, v0);
            }
            return Err(CallErr::Stopped(why));
        }
        self.note_begun(notes.as_slice());
        proof {
            let n = notes.len();
            assert(notes@.len() == n);
            Self::lemma_may_note_sent(
                mid,
                g,
                SessionTransition { old: was, new: *self, w, w2: w },
                v0,
                s@,
            );
        }
        self.note_sent(runs, plan, ran, notes);
        proof {
            Self::lemma_submitted_noted(
                mid,
                g,
                SessionTransition { old: was, new: *self, w, w2: w },
                v0,
                s@,
            );
            self.lemma_sent(was, w, s@);
            // Each batched request has its end, and its links.
            mid.lemma_may_send(was, w, v0);
            self.lemma_last_batch(mid, was, w, v0, s@);
            self.lemma_links_shaped(was, w, s@);
        }
        Ok(self.names_of(k, ends, &o, Ghost(was), Ghost(s@.links)))
    }

    /// **The path sends the record.** `v`: the record as it was handed over; the path reads its
    /// block and its plan. The steps that the path is told are those that the record's keys
    /// foresee: the links are made after it, and give the same.
    fn launch(
        &mut self,
        c: CheckedStepInvocations,
        plan: usize,
        Ghost(v): Ghost<ReadyInvocation<'_, '_>>,
        Ghost(was): Ghost<Self>,
        Ghost(w): Ghost<Served>,
    ) -> (r: Result<(), PathFault>)
        requires
            old(self).can_send(was, w, v),
            c == v.c && plan == v.plan,
        ensures
            *final(self) == (ExecutionState { path: final(self).path, ..*old(self) }),
            path_submission_applied(was, *final(self), v, r),
    {
        proof {
            self.lemma_may_send(was, w, v);
        }
        let ghost g = v.judged@;
        let ghost steps = InvocationSteps {
            steps: g.g.keys.steps(),
            names: names_told(was, links_of(v.parts@), g.kind, *g.g.keys),
        };
        let sent = self.path.submit(c, TokenInvocationTarget { plan, steps: Ghost(steps) });
        proof {
            reveal(path_submission_applied);
        }
        sent
    }

    /// **Makes the links, and the notes of the outputs that the batched requests give**, once the
    /// path has answered. `k`: the record's number; `v0`: the record as it was handed over. `from`:
    /// the session before the launch, the one before the submission, and a run of that.
    // verus-lint: allow(spinoff-prover-cap): rlimit 1.2M -> 237k; the shared solver has what the module's earlier proofs left
    #[verifier::spinoff_prover]
    fn link(
        &mut self,
        v: SentBatchedRequests<'_, '_>,
        k: u64,
        Ghost(v0): Ghost<ReadyInvocation<'_, '_>>,
        Ghost(from): Ghost<(Self, Self, Served)>,
    ) -> (r: (Ragged<StepHandle>, Vec<(StepNote, u32)>))
        requires
            from.0.can_send(from.1, from.2, v0),
            *old(self) == (ExecutionState { path: old(self).path, ..from.0 }),
            v0.parts == v.parts && v0.x == v.x && v0.ends == v.ends,
            k == from.1.path.view().next + all_runs(v0.c.updates()).len(),
        ensures
            *final(self) == (ExecutionState {
                handle: final(self).handle,
                recurrent_states: final(self).recurrent_states,
                ..*old(self)
            }) && final(self).handle.inv(),
            states_linked(
                from.1.handle,
                from.1.recurrent_states,
                final(self).handle,
                final(self).recurrent_states,
                v0.x.request_slots,
                (k + 1) as u64,
            ),
            parts_linked_in_engine(from.1.handle, final(self).handle, v0, k as int, r.0),
            request_notes_valid(from.1, final(self).handle.steps(), v0, r.0, r.1@),
    {
        let ghost (mid, was, w) = from;
        proof {
            mid.lemma_may_send(was, w, v0);
            was.lemma_running();
        }
        proof {
            was.lemma_followed();
        }
        self.handle.states_agree(&self.recurrent_states);
        proof {
            // The batched requests are in request slots for which no copy is in flight.
            self.handle.lemma_ready_apart(v.parts@, *v.x);
        }
        let o = self.handle.record_ready(v.parts, v.x, k + 1, &mut self.recurrent_states);
        proof {
            let c = LinkedBatchedRequests {
                lineage_before: was.handle.steps(),
                lineage_after: self.handle.steps(),
                rule_links: was.links(),
                runs: was.resumptions(),
                parts: v.parts@,
                numbers: v.x.requests@,
                ends: v.ends@,
                added_steps: o,
                kind: v0.judged@.kind,
                first_output_steps: was.begun@,
            };
            self.lemma_may_note(mid, was, w, v0, c);
            assert(mid.handle == was.handle && self.handle.steps().schema()
                == was.handle.steps().schema()) by {
                reveal(ExecutionState::can_send);
            }
            mid.lemma_outputs_marked(was, w, v0);
            assert(parts_linked_in_engine(was.handle, self.handle, v0, k as int, o)) by {
                reveal(parts_linked_in_engine);
            }
        }
        // The batched requests were linked, so `notes_of` finds each last step: it has no reason to
        // answer `None`.
        #[allow(clippy::manual_unwrap_or_default, reason = "the match is the form Verus reads")]
        let notes = match self.notes_of(v, &o, Ghost(was), Ghost(v0.judged@.kind)) {
            Some(n) => n,
            None => Vec::new(),
        };
        proof {
            assert(request_notes_valid(was, self.handle.steps(), v0, o, notes@)) by {
                reveal(request_notes_valid);
            }
        }
        (o, notes)
    }

    /// **The library's own stores have the updates and the record**, also where the path failed:
    /// what went out may have run. `was`: the session before the submission; `own`: what the record
    /// `v` does in the stores, and `k`, its number.
    fn own_goes(
        &mut self,
        own: Option<<DriverListOf<L> as StoreDrivers>::Actions>,
        k: u64,
        Ghost(was): Ghost<Self>,
        Ghost(v): Ghost<ReadyInvocation<'_, '_>>,
    )
        requires
            was.holds() && was.fault is None && was.own_noted(v, own) && old(self).own == was.own,
            k == was.path.view().next + all_runs(v.c.updates()).len() && k < u64::MAX,
        ensures
            *final(self) == (ExecutionState { own: final(self).own, ..*old(self) }),
            library_stores_after_submission(
                was.own,
                final(self).own,
                all_runs(v.c.updates()).len(),
                (v.judged@.kind, v.plan as int, v.c.record().made().words),
                was.asked_of(v),
            ),
            final(self).own.recorded_actions().last() is Some ==> one_step_at_most(
                was.handle.steps(),
                store_batch(v.judged@.kind),
                was.own.keeps(v.plan as int),
            ),
            stores_went(was.own, final(self).own, own),
            store_words_extended(was.own, final(self).own, own, (k + 1) as u64),
    {
        let ghost c = v.c;
        proof {
            // The stores have an entry for each record that the path took so far.
            assert(was.own.right() && was.own.recorded_actions().len() == was.path.view().next) by {
                reveal(ExecutionState::state_holds);
            }
            if own is Some {
                was.lemma_own_right_lines(
                    v.plan,
                    v.parts@,
                    v.x.request_slots,
                    store_batch(v.judged@.kind),
                    own->Some_0,
                );
            }
        }
        self.own.skip(Ghost(all_runs(c.updates()).len()));
        let ghost (there, said) = (self.own.records(), self.own.recorded_actions());
        match &own {
            Some(own) => self.own.submit(own, k),
            None => {
                self.own.skip(Ghost(1nat));
                assert(self.own.recorded_actions() =~= said.push(None));
            },
        }
        proof {
            lemma_records_longer(was.own.records(), there, self.own.records());
        }
    }

    /// **The store has the states that the record brought into the request slots' units, and the
    /// units have its number.** The record names no unit that a copy in flight holds. `self`: the
    /// session once its stores have the record, number `k`.
    proof fn lemma_own_gone(
        &self,
        was: Self,
        v: ReadyInvocation<'_, '_>,
        own: Option<<DriverListOf<L> as StoreDrivers>::Actions>,
        k: u64,
    )
        requires
            was.holds() && was.own_noted(v, own) && k < u64::MAX,
            v.parts@.len() > 0 && ready(was.handle, v.parts@, *v.x),
            states_linked(
                was.handle,
                was.recurrent_states,
                self.handle,
                self.recurrent_states,
                v.x.request_slots,
                (k + 1) as u64,
            ),
            self.handle.steps().step_graph().steps.len()
                == was.handle.steps().step_graph().steps.len() + steps_before_request(
                v.x.requests@,
                was.handle.steps().step_graph().steps.len() as int,
                v.x.requests@.len() as int,
            ),
            stores_went(was.own, self.own, own),
            store_words_extended(was.own, self.own, own, (k + 1) as u64),
        ensures
            own_followed(
                self.own,
                self.recurrent_states,
                self.handle.states_name(),
                self.handle.steps().step_graph().steps.len(),
            ),
            self.own.recorded_actions().last() matches Some(x) ==> requests_conflict_free::<
                DriverListOf<L>,
            >(was.handle.pages(), x),
    {
        was.lemma_followed();
        was.lemma_engine_inv();
        if let Some(own) = own {
            was.lemma_own_right_lines(
                v.plan,
                v.parts@,
                v.x.request_slots,
                store_batch(v.judged@.kind),
                own,
            );
            lemma_ready_batched_requests_conflict_free(
                was.handle,
                v.parts@,
                *v.x,
                was.own,
                own,
                was.asked_of(v),
            );
        }
        lemma_states_sent(
            (was.handle, was.recurrent_states),
            (was.own, self.own),
            own,
            (self.handle, self.recurrent_states),
            (v.parts@, *v.x),
            was.asked_of(v),
            (k + 1) as u64,
        );
        assert(self.own.recorded_actions().last() == own);
    }

    /// What the record leaves on the GPU is what its plan keeps there, by the record's kind.
    proof fn lemma_left_right(&self, was: Self, w: Served, v: ReadyInvocation<'_, '_>)
        requires
            self.can_send(was, w, v),
        ensures
            leaves_right(
                v.left,
                was.path.view().opened.0.spec_plans()[v.plan as int].spec_writes_kept_outputs(),
                v.judged@.kind,
            ),
    {
        reveal(ExecutionState::can_send);
    }

    /// **The buffer part and the library's own stores have the record**, the first half of
    /// `note_answer`: the use of the buffer part, if the record is on the path's list, and what it
    /// does in the stores. The arguments are `note_answer`'s.
    #[allow(clippy::type_complexity, reason = "as note_answer, with its ghost witness")]
    fn note_uses<'t>(
        &mut self,
        buffer_part: (&Option<BufferPartEntry>, ReqId),
        at: (u64, bool),
        own: Option<<DriverListOf<L> as StoreDrivers>::Actions>,
        Ghost(from): Ghost<(Self, Self, Served, ReadyInvocation<'_, 't>)>,
        Ghost(s): Ghost<Sending<'t, L::Ops, R>>,
    )
        requires
            from.0.can_send(from.1, from.2, from.3) && from.1.own_noted(from.3, own),
            *old(self) == (ExecutionState {
                path: old(self).path,
                handle: s.linked,
                recurrent_states: old(self).recurrent_states,
                ..from.0
            }),
            states_linked(
                from.1.handle,
                from.1.recurrent_states,
                s.linked,
                old(self).recurrent_states,
                from.3.x.request_slots,
                (at.0 + 1) as u64,
            ),
            s.linked.steps().step_graph().steps.len()
                == from.1.handle.steps().step_graph().steps.len() + steps_before_request(
                from.3.x.requests@,
                from.1.handle.steps().step_graph().steps.len() as int,
                from.3.x.requests@.len() as int,
            ),
            *buffer_part.0 == from.3.one && buffer_part.1 == from.3.x.requests@[0].steps.req,
            s.c == from.3.c && s.kind == from.3.judged@.kind && s.at.plan == from.3.plan,
            at.0 == from.1.path.view().next + s.updates() && at.1 == (old(
                self,
            ).path.view().lists.2.len() == at.0 + 1),
        ensures
            *final(self) == (ExecutionState {
                request_buffers: final(self).request_buffers,
                own: final(self).own,
                ..*old(self)
            }),
            library_stores_after_submission(
                from.1.own,
                final(self).own,
                s.updates(),
                (s.kind, s.at.plan as int, s.c.record().made().words),
                from.1.asked_of(from.3),
            ),
            final(self).own.recorded_actions().last() is Some ==> one_step_at_most(
                from.1.handle.steps(),
                store_batch(s.kind),
                from.1.own.keeps(s.at.plan as int),
            ),
            own_followed(
                final(self).own,
                final(self).recurrent_states,
                s.linked.states_name(),
                s.linked.steps().step_graph().steps.len(),
            ),
            final(self).own.recorded_actions().last() matches Some(x) ==> requests_conflict_free::<
                DriverListOf<L>,
            >(from.1.handle.pages(), x),
            buffer_use_noted(
                SessionTransition { old: from.1, new: *final(self), w: from.2, w2: from.2 },
                from.3,
                s,
            ),
    {
        let ghost (mid, was, w, v0) = from;
        let (k, listed) = at;
        proof {
            mid.lemma_may_send(was, w, v0);
            assert(was.request_buffers.inv() && was.request_buffers.is_after_all_uses(k)) by {
                was.lemma_running();
            }
        }
        if let Some(e) = buffer_part.0 {
            if listed {
                self.note_buffer_use(e, buffer_part.1, k);
            }
        }
        // The library's own stores have the updates and the record, also where the path failed:
        // what went out may have run.

        self.own_goes(own, k, Ghost(was), Ghost(v0));
        proof {
            self.lemma_own_gone(was, v0, own, k);
            reveal(buffer_use_noted);
        }
    }

    /// **What the path answered is noted**: the use of the buffer part, what the record does in the
    /// library's own stores, the steps whose outputs stay on the GPU, and the session's ghosts.
    /// `buffer_part`: that of a record of one request, and whose it is; `left`: the outputs that
    /// the record leaves on the GPU; `at`: its number, and whether it is on the path's list, whole
    /// or in part. `from`: as `post` has it, with the record as it was handed over; `s`: what the
    /// submission has in hand.
    #[allow(clippy::type_complexity, reason = "as post, with its ghost witness")]
    fn note_answer<'t>(
        &mut self,
        buffer_part: (&Option<BufferPartEntry>, ReqId),
        left: Option<Vec<usize>>,
        at: (u64, bool),
        own: Option<<DriverListOf<L> as StoreDrivers>::Actions>,
        Ghost(from): Ghost<(Self, Self, Served, ReadyInvocation<'_, 't>)>,
        Ghost(s): Ghost<Sending<'t, L::Ops, R>>,
    )
        requires
            from.0.can_send(from.1, from.2, from.3) && from.1.own_noted(from.3, own),
            *old(self) == (ExecutionState {
                path: old(self).path,
                handle: s.linked,
                recurrent_states: old(self).recurrent_states,
                ..from.0
            }),
            states_linked(
                from.1.handle,
                from.1.recurrent_states,
                s.linked,
                old(self).recurrent_states,
                from.3.x.request_slots,
                (at.0 + 1) as u64,
            ),
            s.linked.steps().step_graph().steps.len()
                == from.1.handle.steps().step_graph().steps.len() + steps_before_request(
                from.3.x.requests@,
                from.1.handle.steps().step_graph().steps.len() as int,
                from.3.x.requests@.len() as int,
            ),
            *buffer_part.0 == from.3.one && buffer_part.1 == from.3.x.requests@[0].steps.req && left
                == from.3.left,
            s.links == links_of(from.3.parts@),
            s.c == from.3.c && s.kind == from.3.judged@.kind && s.at.plan == from.3.plan,
            at.0 == from.1.path.view().next + s.updates() && at.1 == (old(
                self,
            ).path.view().lists.2.len() == at.0 + 1),
            old(self).path.inv() && old(self).path.startup() == from.1.path.startup() && s.tables
                == (from.1.path.table(), old(self).path.table()),
            submit_gives((from.1.path.view(), old(self).path.view()), s.tables, s.c, s.at, s.r),
        ensures
            posted(
                from.0,
                SessionTransition { old: from.1, new: *final(self), w: from.2, w2: from.2 },
                from.3,
                s,
            ),
            *final(self) == (ExecutionState {
                request_buffers: final(self).request_buffers,
                last_picks: final(self).last_picks,
                kinds: final(self).kinds,
                table: final(self).table,
                took: final(self).took,
                own: final(self).own,
                ..*old(self)
            }),
    {
        let ghost (mid, was, w, v0) = from;
        let (k, listed) = at;
        // Without a buffer part it is a record with a batch.
        let step = listed && buffer_part.0.is_none();
        self.note_uses(buffer_part, at, own, Ghost(from), Ghost(s));
        // The outputs that it leaves on the GPU also count once it is on the list.
        let writes = listed;
        if writes {
            if let Some(left) = left {
                self.last_picks.wrote(left);
            }
        }
        proof {
            mid.lemma_may_send(was, w, v0);
            was.lemma_said_len();
        }
        self.note_ghosts(step, Ghost(was), Ghost(w), Ghost(s.kind), Ghost(s.updates()));
        proof {
            let t = SessionTransition { old: was, new: *self, w, w2: w };
            assert(buffer_use_noted(t, v0, s)) by {
                reveal(buffer_use_noted);
            }
            assert(self.last_picks.named() == picks_after(t, s)) by {
                mid.lemma_may_send(was, w, v0);
                mid.lemma_left_right(was, w, v0);
                reveal(leaves_right);
            }
            assert(posted(mid, t, v0, s)) by {
                reveal(posted);
            }
        }
    }

    /// **The launch and the links are one submission** ([`Sending`]), and `note_answer` notes it.
    /// `v`: the batched requests' numbers, the buffer part, and the steps whose outputs stay on the
    /// GPU. `own`: what the record does in the library's own stores, and the number up to which
    /// every record has ended. `by`: the path's answer, and the steps that the links added. `out`:
    /// the record as it was handed over, with its notes. `from`: the session before the launch, the
    /// one before the submission, and a run of that.
    fn post<'t>(
        &mut self,
        v: (&ResolvedBatchedRequests, Option<BufferPartEntry>, Option<Vec<usize>>),
        own: Option<<DriverListOf<L> as StoreDrivers>::Actions>,
        k: u64,
        by: (&Result<(), PathFault>, &Ragged<StepHandle>),
        Ghost(out): Ghost<(ReadyInvocation<'_, 't>, Seq<(StepNote, u32)>)>,
        Ghost(from): Ghost<(Self, Self, Served)>,
    ) -> (r: Ghost<Sending<'t, L::Ops, R>>)
        requires
            from.0.can_send(from.1, from.2, out.0),
            from.1.own_noted(out.0, own),
            *old(self) == (ExecutionState {
                handle: old(self).handle,
                recurrent_states: old(self).recurrent_states,
                path: old(self).path,
                ..from.0
            }),
            states_linked(
                from.1.handle,
                from.1.recurrent_states,
                old(self).handle,
                old(self).recurrent_states,
                out.0.x.request_slots,
                (k + 1) as u64,
            ),
            path_submission_applied(from.1, *old(self), out.0, *by.0),
            v.0 == out.0.x && v.1 == out.0.one && v.2 == out.0.left,
            k == from.1.path.view().next + all_runs(out.0.c.updates()).len(),
            parts_linked_in_engine(from.1.handle, old(self).handle, out.0, k as int, *by.1),
        ensures
            linked_as(from.1, out.0, r@) && posted(
                from.0,
                SessionTransition { old: from.1, new: *final(self), w: from.2, w2: from.2 },
                out.0,
                r@,
            ),
            r@.r == *by.0 && r@.linked == old(self).handle && r@.tokens == *by.1 && r@.notes
                == out.1 && r@.begins == first_output_steps_in(out.1),
            *final(self) == (ExecutionState {
                request_buffers: final(self).request_buffers,
                last_picks: final(self).last_picks,
                kinds: final(self).kinds,
                table: final(self).table,
                took: final(self).took,
                own: final(self).own,
                ..*old(self)
            }),
            *by.0 is Ok ==> final(self).in_flight() == from.1.in_flight() + 1,
    {
        let ghost (v0, notes) = out;
        let ghost (mid, was, w) = from;
        proof {
            mid.lemma_may_send(was, w, v0);
            was.lemma_running();
        }
        let ghost linked = self.handle;
        let ghost (g, c, t0) = (v0.judged@, v0.c, was.path.table());
        let ghost steps = InvocationSteps {
            steps: g.g.keys.steps(),
            names: names_told(was, links_of(v0.parts@), g.kind, *g.g.keys),
        };
        let (x, one, left) = v;
        let (sent, o) = by;
        proof {
            Self::lemma_went(was, *self, v0, *sent);
        }
        let listed = on_the_list(sent, k);
        let ghost s = Sending {
            links: links_of(v0.parts@),
            linked,
            taken: g.taken,
            tokens: *o,
            g: g.g,
            c,
            at: TokenInvocationTarget { plan: v0.plan, steps: Ghost(steps) },
            tables: (t0, self.path.table()),
            notes,
            begins: first_output_steps_in(notes),
            kind: g.kind,
            r: *sent,
        };
        proof {
            lemma_made_linked(was, v0, s);
            assert(s.linked.steps().step_graph().steps.len()
                == was.handle.steps().step_graph().steps.len() + steps_before_request(
                v0.x.requests@,
                was.handle.steps().step_graph().steps.len() as int,
                v0.x.requests@.len() as int,
            )) by {
                reveal(parts_linked_in_engine);
            }
            assert(submit_gives((was.path.view(), self.path.view()), s.tables, s.c, s.at, s.r)) by {
                reveal(path_submission_applied);
            }
        }
        self.note_answer(
            (&one, ReqId(x.requests[0].steps.req.0)),
            left,
            (k, listed),
            own,
            Ghost((mid, was, w, v0)),
            Ghost(s),
        );
        Ghost(s)
    }

    /// **The names of a record that went out**: `k`, its number, and the steps that its links `o`
    /// added, with the outputs that they give, by `ends`.
    fn names_of(
        &self,
        k: u64,
        ends: &[BatchedRequestEnds],
        o: &Ragged<StepHandle>,
        Ghost(was): Ghost<Self>,
        Ghost(links): Ghost<Seq<StepsToLink<'_>>>,
    ) -> (x: SentInvocation)
        requires
            linked_in_turn(was.handle.steps(), links, self.handle.steps(), *o),
            ends@.len() == o@.len() && outputs_given_below(ends@, o@.len() as int) <= u64::MAX,
            self.session_num == was.session_num && forall|i: int|
                0 <= i < links.len() ==> shape_ok(was.handle.steps().schema(), #[trigger] links[i]),
        ensures
            x.invocation.0 == k && x.steps@.len() == o@.len() && reads_in_turn(
                x.steps@,
                self.session_num,
                k,
            ),
            forall|i: int|
                0 <= i < o@.len() ==> (#[trigger] x.steps@[i]).reads@.len() == ends@[i].gives.count,
            forall|i: int, j: int|
                0 <= i < o@.len() && 0 <= j < x.steps@[i].steps@.len() ==> self.step(
                    #[trigger] x.steps@[i].steps@[j],
                ) is Some,
            Self::new_names(&was, x.steps@),
    {
        let steps = self.added(k, ends, o);
        proof {
            assert forall|i: int, j: int|
                0 <= i < o@.len() && 0 <= j < steps@[i].steps@.len() implies self.step(
                #[trigger] steps@[i].steps@[j],
            ) is Some by {
                assert(steps@[i].steps@.len() == o@[i].len());
                self.lemma_added_live(was, links, *o, i, j, steps@[i].steps@[j]);
            }
            self.lemma_added_new(was, links, *o, steps@);
        }
        SentInvocation { invocation: InvocationId(k), steps, made: BlockOrigin::Never }
    }

    /// **The numbers that `send` counts with**, and that nothing stopped the session.
    proof fn lemma_numbers(&self, was: Self, w: Served, v: ReadyInvocation<'_, '_>)
        requires
            self.can_send(was, w, v),
        ensures
            was.holds() && was.is_run(w) && self.fault is None && self.session_num
                == was.session_num,
            self.path.view().next == was.path.view().next && was.next_record()
                == was.path.view().next,
            was.path.view().next + all_runs(v.c.updates()).len() + 1 < u64::MAX,
            v.x.requests@.len() > 0 && v.x.requests@[0].steps.first
                == was.handle.steps().step_graph().steps.len(),
            v.x.requests@[v.x.requests@.len() - 1].steps.first + v.x.requests@[v.x.requests@.len()
                - 1].steps.count <= usize::MAX,
    {
        self.lemma_may_send(was, w, v);
        was.lemma_running();
    }

    /// What `note_sent` asks, once the path took the records: no older output has the step of a new
    /// one, and no two new ones have the same step.
    proof fn lemma_may_note_sent<'t>(
        mid: Self,
        g: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            posted(mid, SessionTransition { new: g, ..t }, v, s),
            request_notes_valid(t.old, s.linked.steps(), v, s.tokens, s.notes),
        ensures
            g.reads == t.old.reads && g.handle == s.linked && s.updates() == all_runs(
                v.c.updates(),
            ).len(),
            readouts_holds(g.reads) && g.reads.next_record() == t.old.path.view().next,
            forall|i: int|
                0 <= i < s.notes.len() ==> !g.reads.notes().contains_key(
                    (#[trigger] s.notes[i]).0.step as nat,
                ),
            forall|i: int, j: int|
                0 <= i < j < s.notes.len() ==> (#[trigger] s.notes[i]).0.step != (
                #[trigger] s.notes[j]).0.step,
            linked_in_turn(t.old.handle.steps(), s.links, s.linked.steps(), s.tokens)
                && s.tokens@.len() == v.parts@.len(),
            v.x.requests@[v.x.requests@.len() - 1].steps.first + v.x.requests@[v.x.requests@.len()
                - 1].steps.count == s.linked.steps().step_graph().steps.len(),
    {
        mid.lemma_may_send(t.old, t.w, v);
        t.old.lemma_running();
        lemma_in_hand(t.old, v, s);
        assert(g.reads == t.old.reads && g.handle == s.linked) by {
            reveal(posted);
        }
        reveal(request_notes_valid);
        assert forall|i: int| 0 <= i < s.notes.len() implies !g.reads.notes().contains_key(
            (#[trigger] s.notes[i]).0.step as nat,
        ) by {
            reveal(notes_new);
        }
        assert forall|i: int, j: int| 0 <= i < j < s.notes.len() implies (
        #[trigger] s.notes[i]).0.step != (#[trigger] s.notes[j]).0.step by {
            reveal(notes_as);
        }
    }

    /// **Each output's step has a token** (`outputs_marked`): a batched request that is fed several
    /// token IDs marks each of its steps, and any other one has one output at most.
    proof fn lemma_outputs_marked(&self, was: Self, w: Served, v: ReadyInvocation<'_, '_>)
        requires
            self.can_send(was, w, v),
        ensures
            forall|i: int|
                0 <= i < v.parts@.len() ==> outputs_marked(
                    was.handle.steps(),
                    (#[trigger] v.parts@[i]).link,
                    v.ends@[i].gives,
                ),
    {
        self.lemma_may_send(was, w, v);
        self.lemma_rows_found(was, w, v);
        let d = was.handle.steps();
        assert(forall|i: int|
            0 <= i < v.parts@.len() ==> super::checks::fed_marked((#[trigger] v.parts@[i]).link))
            by {
            reveal(ExecutionState::can_send);
        }
        assert forall|i: int| 0 <= i < v.parts@.len() implies outputs_marked(
            d,
            (#[trigger] v.parts@[i]).link,
            v.ends@[i].gives,
        ) by {
            assert(link_ready(d, v.parts@[i].link));
            lemma_batched_request_marked(d, v.parts@[i].link, self.links(), v.ends@[i]);
        }
    }

    /// **What `notes_of` asks**, once the batched requests are linked. `mid`: the session before
    /// the links.
    proof fn lemma_may_note(
        &self,
        mid: Self,
        was: Self,
        w: Served,
        v: ReadyInvocation<'_, '_>,
        c: LinkedBatchedRequests,
    )
        requires
            mid.can_send(was, w, v),
            self.begun == mid.begun && self.handle.inv() && self.resumptions() == mid.resumptions(),
            c.lineage_before == was.handle.steps() && c.lineage_after == self.handle.steps()
                && c.rule_links == was.links() && c.runs == was.resumptions() && c.parts == v.parts@
                && c.numbers == v.x.requests@ && c.ends == v.ends@,
            c.kind == v.judged@.kind && c.first_output_steps == was.begun@,
            linked_in_turn(c.lineage_before, links_of(c.parts), c.lineage_after, c.added_steps)
                && c.added_steps@.len() == c.parts.len(),
            forall|i: int|
                0 <= i < c.parts.len() ==> (#[trigger] c.added_steps@[i]).len() >= 1 && steps_are(
                    c.lineage_after,
                    c.added_steps@[i].last(),
                    c.numbers[i].steps,
                ),
        ensures
            self.begun == was.begun && self.resumptions() == was.resumptions(),
            c.linked(),
    {
        mid.lemma_may_send(was, w, v);
        was.lemma_running();
        mid.lemma_rows_found(was, w, v);
        was.lemma_none_begun(w, v.parts@, *v.x, v.ends@);
        was.lemma_rule_links();
        mid.lemma_kind_emits(was, w, v);
        mid.lemma_outputs_marked(was, w, v);
        lemma_batched_requests_linked(was.handle, self.handle, *v.x, c);
    }

    /// What was found of each batched request before the links, and that each request with an
    /// output is served.
    proof fn lemma_rows_found(&self, was: Self, w: Served, v: ReadyInvocation<'_, '_>)
        requires
            self.can_send(was, w, v),
        ensures
            forall|i: int|
                0 <= i < v.parts@.len() ==> stages_match_link(
                    was.handle.steps(),
                    (#[trigger] v.parts@[i]).link,
                    was.links(),
                    v.ends@[i],
                ),
            forall|q: ReqId| #[trigger]
                emit_reqs(
                    was.resumptions(),
                    v.x.requests@,
                    v.ends@,
                    v.x.requests@.len() as int,
                ).count(q) > 0 ==> was.delivery.emitter().request_is_served(q),
            later_batched_requests(was.resumptions(), v.parts@, v.x.requests@, v.ends@)
                && self.resumptions() == was.resumptions(),
    {
        reveal(ExecutionState::can_send);
        assert(self.links() == was.links());
    }

    /// The record names the outputs of its batched requests.
    proof fn lemma_kind_emits(&self, was: Self, w: Served, v: ReadyInvocation<'_, '_>)
        requires
            self.can_send(was, w, v),
        ensures
            kind_emits(was.handle.steps(), v.parts@, v.x.requests@, v.ends@, v.judged@.kind),
    {
        self.lemma_may_send(was, w, v);
        self.lemma_rows_found(was, w, v);
        reveal(kind_emits);
        if v.one is Some {
            assert(stages_match_link(
                was.handle.steps(),
                v.parts@[0].link,
                was.links(),
                v.ends@[0],
            ));
            let (d, l) = (was.handle.steps(), v.parts@[0].link);
            assert(gives_as(d, l, v.ends@[0].gives)) by {
                reveal(stages_match_link);
            }
            Lineage::lemma_shape(d.schema(), l);
            let s = v.one->0;
            assert(was.buffer_part_right(l, v.x.requests@[0].steps.req, s.entry.takes_input, s)
                && v.judged@.kind == (SubmittedAs::OneRequest {
                last_step: s.entry.den(),
                buffer_part: s.buffer_part,
            })) by {
                reveal(ExecutionState::can_send);
                reveal(ExecutionState::judged_right);
            }
            lemma_one_rows(d, l);
            d.lemma_one_output(l);
            assert((v.ends@[0].gives.count > 0) == d.ends_in_output(l));
        } else {
            assert(was.judged_right(
                v.plan,
                v.parts@,
                (v.x.requests@, v.ends@),
                as_lent(v.one),
                v.c,
                v.judged@,
            )) by {
                reveal(ExecutionState::can_send);
            }
            reveal(ExecutionState::judged_right);
        }
    }

    /// The last record is the one that was handed over, so its batch has the outputs of its batched
    /// requests.
    proof fn lemma_last_batch<'t>(
        &self,
        mid: Self,
        was: Self,
        w: Served,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(was, w, v),
            linked_as(was, v, s),
            submitted(SessionTransition { old: was, new: *self, w, w2: w }, s),
            self.holds() && self.running(),
            self.next_record() == was.path.view().next + s.updates() + 1,
        ensures
            batch_sent(self.kinds@, v.parts@, v.ends@),
    {
        mid.lemma_may_send(was, w, v);
        mid.lemma_kind_emits(was, w, v);
        was.lemma_running();
        self.lemma_running();
        reveal(sent_ghosts);
        reveal(linked_as);
        reveal(kind_emits);
        reveal(batch_as);
        reveal(batch_sent);
        let all = was.kinds@ + Seq::new(s.updates(), |i: int| SubmittedAs::Update).push(s.kind);
        assert(self.kinds@ == all.take(self.path.view().lists.2.len() as int));
        assert(self.kinds@.last() == all.last() && all.last() == s.kind);
    }

    /// The links that went out have the shape that the step graph asks, and the session has the
    /// number that it had.
    proof fn lemma_links_shaped<'t>(&self, was: Self, w: Served, s: Sending<'t, L::Ops, R>)
        requires
            submitted(SessionTransition { old: was, new: *self, w, w2: w }, s),
        ensures
            self.session_num == was.session_num && forall|i: int|
                0 <= i < s.links.len() ==> shape_ok(
                    was.handle.steps().schema(),
                    #[trigger] s.links[i],
                ),
    {
        reveal(sent_links);
        reveal(sent_ghosts);
        assert forall|i: int| 0 <= i < s.links.len() implies shape_ok(
            was.handle.steps().schema(),
            #[trigger] s.links[i],
        ) by {
            assert(was.handle.available(s.links[i]));
        }
    }

    // ------------------------------------------------------------ The join
    /// **After either answer of the path the session holds.** Each part of `submitted` is one
    /// assertion: a lemma of its own if it costs much.
    proof fn lemma_sent<'t>(&self, old: Self, w: Served, s: Sending<'t, L::Ops, R>)
        requires
            old.holds() && old.is_run(w),
            submitted(SessionTransition { old, new: *self, w, w2: w }, s),
        ensures
            self.holds() && self.grew(&old),
            self.same_clients(&old) && self.collected() == old.collected(),
    {
        let t = SessionTransition { old, new: *self, w, w2: w };
        lemma_submit_holds::<P, L, R, F, B, K, W>(t, s);
        let (e0, e1) = (old.delivery.emitter(), self.delivery.emitter());
        assert(self.delivery.history() == old.delivery.history() && e1.admitted() == e0.admitted()
            && (forall|q: ReqId| #[trigger] e1.request_is_served(q) == e0.request_is_served(q))
            && self.reads.collected() == old.reads.collected()) by {
            reveal(sent_notes);
        }
        coral_runtime_output_streams::emit::Emitter::<R::ReqState, W>::lemma_submitted_same(
            &e0,
            &e1,
        );
    }
}

/// The outputs of one batched request have step tokens: if it is fed several tokens, each of its
/// steps is marked, and otherwise it has one output at most, at its last step.
proof fn lemma_batched_request_marked(d: Lineage, l: StepsToLink, lk: LinksV, r: BatchedRequestEnds)
    requires
        link_ready(d, l),
        stages_match_link(d, l, lk, r),
        super::checks::fed_marked(l),
    ensures
        outputs_marked(d, l, r.gives),
{
    assert(gives_as(d, l, r.gives)) by {
        reveal(stages_match_link);
    }
    Lineage::lemma_shape(d.schema(), l);
    if l.take is Fed && new_steps(d.schema(), l) > 1 {
        lemma_each_marked(d, l, r.gives);
    } else {
        d.lemma_one_output(l);
        lemma_one_marked(d, l, r.gives);
    }
}

} // verus!
